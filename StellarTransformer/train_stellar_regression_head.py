"""Train a nonlinear regression head with a frozen or fine-tuned spectrum encoder.

Example: python train_stellar_regression_head.py --epochs 100
Frozen features are computed once per split; the encoder never receives gradients.
Use --fine-tune to jointly train the encoder and head directly on spectra.
"""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import matplotlib

# Save prediction plots during command-line runs without opening a GUI window.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

# Sharing Stage 1 utilities preserves the encoder, split handling, and target order.
from train_spectrum_autoencoder import (
    ROOT, RUNS, SEED, TARGETS, UNITS, SpectrumDataset, SpectrumEncoder,
    add_data_arguments, add_lr_arguments, autocast_context, choose_device,
    extract_latents, file_sha256, learning_rates, load_autoencoder, load_prepared_data,
    lr_run_prefix, make_lr_scheduler, make_spectrum_loader, prepare_output,
    record_best_learning_rates, regression_rows, save_csv, save_json, seed_everything, seed_run_prefix,
    step_lr_scheduler, target_values, validate_lr_arguments,
)


# Spectrum encoding uses --batch-size; this small head can use larger batches.
HEAD_BATCH_SIZE = 256

# Rounded reference results supplied for comparisons; updated predictions are unavailable.
MLP_BASELINE = {
    'Teff': {'MAE': 52.485, 'R2': 0.987},
    'FeH': {'MAE': 0.085, 'R2': 0.945},
    'logg': {'MAE': 0.126, 'R2': 0.860},
}
MLP_PREDICTION_LABEL = 'MLP saved predictions (older run)'



def make_regression_head(latent_dim=128):
    """Map encoder representations to standardized targets."""
    return nn.Sequential(
        nn.Linear(latent_dim, 64),
        nn.GELU(),
        nn.Linear(64, 32),
        nn.GELU(),
        nn.Linear(32, 3),
    )


def encoder_digest(encoder):
    # Fingerprint parameter names and values before and after head training.
    # This checks the in-memory encoder in addition to the source checkpoint file.
    digest = hashlib.sha256()
    for name, value in encoder.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_initial_head(path, device, data, checkpoint_hash, encoder_hash):
    """Require a compatible frozen-head checkpoint before joint fine-tuning."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    if (checkpoint.get('format_version') != 1
            or checkpoint.get('training_mode', config.get('training_mode', 'frozen')) != 'frozen'
            or 'encoder_state' in checkpoint):
        raise ValueError('Head initialization requires a frozen regression-head checkpoint.')
    if (config.get('head_dimensions') != [config['model_config']['d_model'], 64, 32, 3]
            or config.get('head_activation') != 'GELU'
            or config.get('head_type') != 'nonlinear_mlp'):
        raise ValueError('Head checkpoint must use the encoder width -> 64 -> 32 -> 3 GELU MLP.')
    if (checkpoint['autoencoder_sha256'] != checkpoint_hash
            or config['encoder_state_sha256'] != encoder_hash):
        raise ValueError('Head checkpoint was trained with a different encoder.')
    if config['data_provenance'] != data['provenance']:
        raise ValueError('Head checkpoint dataset provenance differs from the current data.')
    if checkpoint['target_names'] != TARGETS:
        raise ValueError('Head checkpoint target order differs from the current targets.')
    for key, values in [('y_mean', data['mean']), ('y_scale', data['scale'])]:
        if not np.array_equal(checkpoint[key].cpu().numpy(), values):
            raise ValueError(f'Head checkpoint {key} differs from the current target scaling.')
    if set(checkpoint['split_ids']) != set(data['splits']):
        raise ValueError('Head checkpoint split names differ from the current data.')
    for name, ids in data['splits'].items():
        if not np.array_equal(checkpoint['split_ids'][name].cpu().numpy(), ids):
            raise ValueError(f'Head checkpoint {name} row IDs differ from the current data.')
    head = make_regression_head(config['model_config']['d_model'])
    head.load_state_dict(checkpoint['head_state'], strict=True)
    print('Initial regression head:', path.resolve(), flush=True)
    return head.to(device), {
        'head_checkpoint': str(path.resolve()),
        'head_checkpoint_sha256': file_sha256(path),
        'head_checkpoint_best_epoch': checkpoint['epoch'],
    }


def find_mlp_run(data, requested_run):
    """Select the newest timestamped baseline, then require matching splits."""

    # Timestamped names determine recency; never fall back to an older run.
    if requested_run is None:
        candidates = sorted(run for run in (ROOT.parent / 'runs').glob('mlp_*')
                            if run.is_dir())
        if not candidates:
            raise FileNotFoundError(f'No MLP run directories in {ROOT.parent / "runs"}.')
        run = candidates[-1]
    else:
        run = requested_run

    # Inspect split IDs only; test predictions remain unopened until final evaluation.
    for name in ['split_ids.npz', 'test_predictions.npz']:
        if not (run / name).is_file():
            raise FileNotFoundError(f'Selected MLP run is missing {name}: {run}')

    digest = hashlib.sha256()
    with np.load(run / 'split_ids.npz', allow_pickle=False) as saved:
        if not {'train', 'validation', 'test'}.issubset(saved.files):
            raise ValueError(f'MLP split IDs need train, validation, and test: {run}')
        for name in ['train', 'validation', 'test']:
            digest.update(name.encode())
            digest.update(saved[name].astype('<i8').tobytes())
    if digest.hexdigest() != data['provenance']['split_sha256']:
        raise ValueError(f'Selected MLP run has different dataset splits: {run}')
    print('MLP saved predictions:', run.resolve(), flush=True)
    print('MLP comparison metrics: supplied rounded MAE/R2 reference; RMSE unavailable. '
          'Saved prediction/residual plots use the older run.', flush=True)
    return run.resolve()


def mlp_baseline_rows(run, row_ids, actual, return_predictions=False):
    """Return supplied reference metrics and optionally aligned older predictions."""

    # Compare existing predictions without retraining the MLP or changing its files.
    with np.load(run / 'test_predictions.npz', allow_pickle=False) as saved:
        required = {'row_ids', 'actual', 'predicted'}
        if not required.issubset(saved.files):
            raise ValueError(f'MLP predictions need keys {sorted(required)}.')
        saved_ids = saved['row_ids']
        if len(np.unique(saved_ids)) != len(saved_ids):
            raise ValueError('MLP prediction row IDs are duplicated.')

        # Align by original row ID so differences in saved ordering cannot
        # accidentally pair one star's prediction with another star's targets.
        positions = {int(row_id): index for index, row_id in enumerate(saved_ids)}
        if any(int(row_id) not in positions for row_id in row_ids):
            raise ValueError('MLP predictions do not cover the requested test rows.')
        indices = np.array([positions[int(row_id)] for row_id in row_ids])
        baseline_actual = saved['actual'][indices].astype(np.float64)
        predicted = saved['predicted'][indices].astype(np.float64)

    # Identical IDs are insufficient if the prepared labels have since changed.
    if not np.allclose(actual, baseline_actual, rtol=1e-7, atol=1e-6):
        raise ValueError('MLP saved test targets do not match the current prepared labels.')
    # Keep historical predictions for plotting only. Do not attribute their RMSE
    # to the improved reference, or recompute its rounded metrics on smoke subsets.
    rows = [
        {'method': 'MLP_baseline', 'split': 'test', 'target': target, 'unit': unit,
         **MLP_BASELINE[target], 'RMSE': float('nan')}
        for target, unit in zip(TARGETS, UNITS)
    ]
    return (rows, predicted) if return_predictions else rows



def log_validation_mae(writer, data, standardized_predictions, epoch):
    """Log per-target validation MAE in physical units, matching Frozen LLM tags."""
    predicted = standardized_predictions.astype(np.float64) * data['scale'] + data['mean']
    actual = target_values(data, 'validation')
    rows = regression_rows(actual, predicted, 'transformer', split='validation')
    for row in rows:
        writer.add_scalar(f'epoch/val_MAE_{row["target"]}', row['MAE'], epoch)


def head_loader(features, targets, batch_size, seed, shuffle):
    # Keep frozen embeddings paired with standardized targets. Shuffling changes
    # their training order, not their alignment; no spectra are encoded in this loader.
    dataset = TensorDataset(torch.from_numpy(features), torch.from_numpy(targets))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


def evaluate_head(head, features, targets, device):
    # Validation/test predictions require no gradients. Cached features are small
    # enough to evaluate together; the loss remains in standardized target units.
    head.eval()
    with torch.inference_mode():
        predicted = head(torch.from_numpy(features).to(device)).cpu().numpy()
    if not np.isfinite(predicted).all():
        raise ValueError('The MLP head produced nonfinite predictions.')
    loss = float(np.mean((predicted.astype(np.float64) - targets) ** 2))
    if not np.isfinite(loss):
        raise ValueError('Nonfinite regression-head evaluation loss; check target scaling.')
    return loss, predicted


def train_head_epoch(head, loader, optimizer, device):
    # Backpropagation passes only through the MLP head; its inputs are cached
    # NumPy features with no connection to the encoder's computation graph.
    head.train()
    loss_sum, n_rows = 0.0, 0
    for features, targets in loader:
        features, targets = features.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)

        # Standardized MSE prevents temperature's larger physical scale from
        # dominating the shared loss for the three stellar characteristics.
        loss = nn.functional.mse_loss(head(features), targets)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite regression-head training loss.')

        # Reject invalid gradients before applying an update to the head weights.
        loss.backward()
        if any(not torch.isfinite(parameter.grad).all() for parameter in head.parameters()):
            raise ValueError('Nonfinite regression-head gradients.')
        optimizer.step()

        # Weight by rows so the last, possibly shorter batch contributes correctly.
        loss_sum += loss.item() * len(features)
        n_rows += len(features)
    return loss_sum / n_rows


class RegressionSpectrumDataset(SpectrumDataset):
    """Pair each saved spectrum row with its aligned standardized targets."""

    def __init__(self, spectra, row_ids, targets):
        super().__init__(spectra, row_ids)
        if targets.shape != (len(row_ids), 3):
            raise ValueError('Targets must align with spectrum row IDs.')
        self.targets = torch.from_numpy(targets)

    def __getitem__(self, index):
        return super().__getitem__(index), self.targets[index]


def regression_spectrum_loader(data, split, batch_size, device, seed, shuffle=False):
    actual = target_values(data, split)
    targets = ((actual - data['mean']) / data['scale']).astype(np.float32)
    if not np.isfinite(targets).all():
        raise ValueError(f'Nonfinite standardized targets in {split}.')
    dataset = RegressionSpectrumDataset(data['X'], data['splits'][split], targets)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
        pin_memory=device.type == 'cuda', generator=torch.Generator().manual_seed(seed),
    )


def train_finetune_epoch(encoder, head, loader, optimizer, scaler, device, max_grad_norm):
    encoder.train()
    head.train()
    parameters = list(encoder.parameters()) + list(head.parameters())
    loss_sum, n_rows, successful_steps = 0.0, 0, 0
    for spectra, targets in loader:
        spectra = spectra.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device):
            predictions = head(encoder(spectra))
            loss = nn.functional.mse_loss(predictions.float(), targets)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite fine-tuning loss.')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=device.type != 'cuda')
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        successful_steps += int(scaler.get_scale() >= previous_scale)
        loss_sum += loss.item() * len(spectra)
        n_rows += len(spectra)
    if successful_steps == 0:
        raise RuntimeError('All fine-tuning optimizer steps were skipped.')
    return loss_sum / n_rows, successful_steps


def evaluate_finetuned(encoder, head, loader, device):
    encoder.eval()
    head.eval()
    predictions = []
    squared_error, n_values = 0.0, 0
    with torch.inference_mode():
        for spectra, targets in loader:
            with autocast_context(device):
                predicted = head(encoder(spectra.to(device, non_blocking=True)))
            values = predicted.float().cpu()
            if not torch.isfinite(values).all():
                raise ValueError('Nonfinite fine-tuned predictions.')
            squared_error += (values.double() - targets.double()).square().sum().item()
            n_values += targets.numel()
            predictions.append(values.numpy())
    return squared_error / n_values, np.concatenate(predictions)


def load_finetuned_model(path, device):
    """Restore both components for inference without the source autoencoder file."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format_version') != 1 or checkpoint.get('training_mode') != 'fine_tune':
        raise ValueError('Unsupported fine-tuned checkpoint.')
    if checkpoint['head_dimensions'] != [checkpoint['model_config']['d_model'], 64, 32, 3] or checkpoint['head_activation'] != 'GELU':
        raise ValueError('Unsupported regression-head architecture.')
    encoder = SpectrumEncoder(checkpoint['model_config'])
    head = make_regression_head(checkpoint['model_config']['d_model'])
    encoder.load_state_dict(checkpoint['encoder_state'], strict=True)
    head.load_state_dict(checkpoint['head_state'], strict=True)
    return encoder.to(device).eval(), head.to(device).eval(), checkpoint


def plot_predictions(actual, predicted, rows, path):
    # Plot each target in its physical units. Perfect predictions lie on the
    # diagonal; the displayed metrics correspond to the selected Transformer model.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for j, (ax, target, unit) in enumerate(zip(axes, TARGETS, UNITS)):
        ax.scatter(actual[:, j], predicted[:, j], s=4, alpha=0.3)
        limits = [min(actual[:, j].min(), predicted[:, j].min()),
                  max(actual[:, j].max(), predicted[:, j].max())]
        ax.plot(limits, limits, 'k--', lw=1)
        ax.set(xlabel=f'Actual {target} ({unit})', ylabel=f'Predicted {target} ({unit})',
               title=f'MAE={rows[j]["MAE"]:.3f}, R²={rows[j]["R2"]:.3f}')
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_error_comparison(actual, predicted, baseline, row_ids, rows, output,
                          writer=None, step=0, fine_tune=False):
    """Save aligned test predictions, residuals, and physical-unit errors."""
    predictions = [predicted, baseline]
    transformer_label = 'Fine-tuned Transformer' if fine_tune else 'Frozen Transformer'
    methods = [f'{transformer_label} + MLP head', MLP_PREDICTION_LABEL]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    for j, (target, unit) in enumerate(zip(TARGETS, UNITS)):
        lower = min(actual[:, j].min(), predicted[:, j].min(), baseline[:, j].min())
        upper = max(actual[:, j].max(), predicted[:, j].max(), baseline[:, j].max())
        for i, values in enumerate(predictions):
            ax = axes[i, j]
            metrics = rows[i * 3 + j]
            ax.scatter(actual[:, j], values[:, j], s=4, alpha=0.25)
            ax.plot([lower, upper], [lower, upper], 'k--', lw=1)
            ax.set(xlim=(lower, upper), ylim=(lower, upper),
                   xlabel=f'Actual {target} ({unit})', ylabel=f'Predicted {target} ({unit})',
                   title=f'{methods[i]}{"; reference metrics" if i == 1 else ""}\nMAE={metrics["MAE"]:.3f} {unit}, R²={metrics["R2"]:.3f}')
    fig.savefig(output / 'prediction_comparison.png', dpi=160)
    if writer is not None:
        writer.add_figure('comparison/predictions', fig, global_step=step, close=False)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    error_rows = []
    for j, (target, unit) in enumerate(zip(TARGETS, UNITS)):
        errors = [values[:, j] - actual[:, j] for values in predictions]
        bins = np.histogram_bin_edges(np.concatenate(errors), bins=60)
        for method, error in zip(methods, errors):
            axes[0, j].scatter(actual[:, j], error, s=4, alpha=0.2, label=method)
            axes[1, j].hist(error, bins=bins, histtype='step', label=method)
        axes[0, j].axhline(0, color='black', ls='--', lw=1)
        axes[0, j].set(xlabel=f'Actual {target} ({unit})',
                       ylabel=f'Predicted − actual ({unit})', title=target)
        axes[1, j].set(xlabel=f'Predicted − actual ({unit})', ylabel='Test spectra')
        axes[0, j].legend()
        axes[1, j].legend()
        for method, values, error in zip(methods, predictions, errors):
            for index, row_id in enumerate(row_ids):
                error_rows.append({
                    'row_id': int(row_id), 'method': method, 'target': target, 'unit': unit,
                    'actual': float(actual[index, j]), 'predicted': float(values[index, j]),
                    'error': float(error[index]), 'absolute_error': float(abs(error[index])),
                })
    fig.savefig(output / 'residual_comparison.png', dpi=160)
    if writer is not None:
        writer.add_figure('comparison/residuals', fig, global_step=step, close=False)
    plt.close(fig)
    save_csv(output / 'test_errors.csv', error_rows)

    comparison = []
    for transformer_row, mlp_row in zip(rows[:3], rows[3:]):
        comparison.append({
            'target': transformer_row['target'], 'unit': transformer_row['unit'],
            'transformer_MAE': transformer_row['MAE'], 'MLP_MAE': mlp_row['MAE'],
            'transformer_RMSE': transformer_row['RMSE'], 'MLP_RMSE': mlp_row['RMSE'],
            'transformer_R2': transformer_row['R2'], 'MLP_R2': mlp_row['R2'],
            'MAE_improvement_percent': (
                100 * (mlp_row['MAE'] - transformer_row['MAE']) / mlp_row['MAE']
                if mlp_row['MAE'] > 0 else float('nan')
            ),
        })
    save_csv(output / 'test_comparison.csv', comparison)
    if writer is not None:
        table = ['| Target | Transformer MAE | MLP MAE | Transformer R² | MLP R² |',
                 '| --- | ---: | ---: | ---: | ---: |']
        for row in comparison:
            table.append(
                f'| {row["target"]} ({row["unit"]}) | {row["transformer_MAE"]:.4f} | '
                f'{row["MLP_MAE"]:.4f} | {row["transformer_R2"]:.4f} | {row["MLP_R2"]:.4f} |'
            )
            for metric in ['MAE', 'RMSE', 'R2']:
                writer.add_scalar(f'comparison/{row["target"]}/{metric}/Transformer',
                                  row[f'transformer_{metric}'], step)
                writer.add_scalar(f'comparison/{row["target"]}/{metric}/MLP',
                                  row[f'MLP_{metric}'], step)
        writer.add_text('comparison/test_metrics', '\n'.join(table), step)
        writer.flush()


def train(args):
    run_started = perf_counter()
    # 1. Restore the pretrained encoder; the decoder is not used for regression.
    seed_everything(args.seed)
    device = choose_device(args.device)
    data = load_prepared_data(args, include_targets=True)
    autoencoder, source_checkpoint = load_autoencoder(args.checkpoint, device, data, args.smoke_test)
    encoder = autoencoder.encoder
    del autoencoder
    encoder.eval()
    encoder.requires_grad_(args.fine_tune)

    # Save identities for the final integrity checks and find a baseline using
    # original split IDs, without consulting test errors during training.
    initial_encoder_hash = encoder_digest(encoder)
    checkpoint_hash = file_sha256(args.checkpoint)
    head_metadata = {}
    if args.fine_tune:
        if args.head_checkpoint is None:
            raise ValueError('--fine-tune requires --head-checkpoint.')
        head, head_metadata = load_initial_head(
            args.head_checkpoint, device, data, checkpoint_hash, initial_encoder_hash,
        )
    mlp_run = find_mlp_run(data, args.mlp_run)
    output = prepare_output(args.output)

    # The head is useful only with the encoder and target scaler it was trained
    # with, so record all three together in the run configuration and checkpoint.
    config = {
        **head_metadata,
        'training_mode': 'fine_tune' if args.fine_tune else 'frozen',
        'autoencoder_checkpoint': str(args.checkpoint.resolve()),
        'autoencoder_sha256': checkpoint_hash, 'autoencoder_best_epoch': source_checkpoint['epoch'],
        'model_config': source_checkpoint['model_config'],
        'encoder_state_sha256': initial_encoder_hash, 'head_dimensions': [encoder.latent_dim, 64, 32, 3],
        'head_activation': 'GELU', 'head_type': 'nonlinear_mlp',
        'seed': args.seed, 'epochs': args.epochs, 'patience': args.patience,
        'encoding_batch_size': args.batch_size, 'head_batch_size': args.head_batch_size,
        'learning_rate': args.learning_rate, 'weight_decay': args.weight_decay,
        'encoder_learning_rate': args.encoder_learning_rate,
        'max_grad_norm': args.max_grad_norm,
        'device': str(device), 'torch_version': str(torch.__version__),
        'smoke_test': args.smoke_test, 'target_names': TARGETS,
        'y_mean': data['mean'].tolist(), 'y_scale': data['scale'].tolist(),
        'data_paths': data['paths'], 'data_provenance': data['provenance'],
        'mlp_run': str(mlp_run), 'latent_precision': 'FP32 storage; CUDA FP16 encoding',
        'split_counts': {name: len(ids) for name, ids in data['splits'].items()},
    }
    save_json(output / 'regression_config.json', config)

    # 2. Cache features only in frozen mode; fine-tuning reads spectra each epoch.
    features, scaled_targets = {}, {}
    feature_started = perf_counter()
    for split in ([] if args.fine_tune else ['train', 'validation']):
        loader = make_spectrum_loader(data, split, args.batch_size, device, args.seed)
        features[split] = extract_latents(encoder, loader, device)

        # Apply saved training-only label statistics; never refit target scaling.
        actual = target_values(data, split)
        scaled_targets[split] = ((actual - data['mean']) / data['scale']).astype(np.float32)
        if not np.isfinite(scaled_targets[split]).all():
            raise ValueError(f'Nonfinite standardized targets in {split}; check saved scaling.')
        print(f'Frozen {split} embeddings: {features[split].shape}', flush=True)
    config['timing'] = {
        'train_validation_feature_seconds': 0.0 if args.fine_tune else perf_counter() - feature_started,
    }

    # 3. Optimize the head alone or jointly with the encoder. The output is linear.
    if args.fine_tune:
        optimizer = torch.optim.AdamW([
            {'params': encoder.parameters(), 'lr': args.encoder_learning_rate},
            {'params': head.parameters(), 'lr': args.learning_rate},
        ], weight_decay=args.weight_decay)
        if not all(p.requires_grad for p in list(encoder.parameters()) + list(head.parameters())):
            raise RuntimeError('Fine-tuning requires trainable encoder and head parameters.')
        expected_groups = [list(encoder.parameters()), list(head.parameters())]
        for group, expected in zip(optimizer.param_groups, expected_groups):
            if {id(p) for p in group['params']} != {id(p) for p in expected}:
                raise RuntimeError('Fine-tuning optimizer parameter groups do not match.')
        scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
        train_loader = regression_spectrum_loader(
            data, 'train', args.batch_size, device, args.seed, shuffle=True,
        )
        validation_loader = regression_spectrum_loader(
            data, 'validation', args.batch_size, device, args.seed,
        )
        config['latent_precision'] = 'online CUDA FP16 AMP; CPU FP32'
    else:
        head = make_regression_head(encoder.latent_dim).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate,
                                     weight_decay=args.weight_decay)
        train_loader = head_loader(features['train'], scaled_targets['train'],
                                   args.head_batch_size, args.seed, True)
    group_names = ['encoder', 'head'] if args.fine_tune else ['head']
    scheduler = make_lr_scheduler(
        optimizer, args, config, group_names, monitor='validation_standardized_MSE',
    )
    if scheduler is not None and args.fine_tune:
        del expected_groups, group, expected
    best_loss, waiting, history = float('inf'), 0, []
    head_path = output / ('best_finetuned_model.pt' if args.fine_tune else 'best_regression_head.pt')
    config['final_checkpoint'] = str(head_path.resolve())
    save_json(output / 'regression_config.json', config)
    print(f'TensorBoard: tensorboard --logdir "{RUNS}"', flush=True)
    fit_started = perf_counter()

    # 4. Update on training rows and select the checkpoint using validation only.
    with SummaryWriter(str(output / 'tensorboard')) as writer:
        writer.add_text('configuration', json.dumps(config, indent=2))
        for epoch in range(1, args.epochs + 1):
            epoch_rates = learning_rates(optimizer) if scheduler is not None else None
            train_started = perf_counter()
            if args.fine_tune:
                train_loss, successful_steps = train_finetune_epoch(
                    encoder, head, train_loader, optimizer, scaler, device, args.max_grad_norm,
                )
                if encoder_digest(encoder) == initial_encoder_hash:
                    raise RuntimeError('Encoder weights did not change after fine-tuning updates.')
            else:
                train_loss = train_head_epoch(head, train_loader, optimizer, device)
            train_seconds = perf_counter() - train_started
            validation_started = perf_counter()
            if args.fine_tune:
                validation_loss, validation_predicted = evaluate_finetuned(
                    encoder, head, validation_loader, device,
                )
            else:
                validation_loss, validation_predicted = evaluate_head(
                    head, features['validation'], scaled_targets['validation'], device,
                )
            validation_seconds = perf_counter() - validation_started
            if scheduler is not None and not np.isfinite(validation_loss):
                raise ValueError('Nonfinite validation loss cannot control learning-rate scheduling.')
            log_validation_mae(writer, data, validation_predicted, epoch)

            # Persist each completed epoch and expose the same losses in TensorBoard.
            history.append({
                'epoch': epoch, 'train_MSE': train_loss, 'validation_MSE': validation_loss,
                'train_seconds': train_seconds, 'validation_seconds': validation_seconds,
            })
            if scheduler is None:
                save_csv(output / 'training_history.csv', history)
            writer.add_scalar('loss/train_standardized_MSE', train_loss, epoch)
            writer.add_scalar('loss/validation_standardized_MSE', validation_loss, epoch)
            writer.add_scalar('progress/epoch', epoch, epoch)
            writer.add_scalar('timing/train_seconds', train_seconds, epoch)
            writer.add_scalar('timing/validation_seconds', validation_seconds, epoch)
            if args.fine_tune:
                writer.add_scalar('learning_rate/encoder', optimizer.param_groups[0]['lr'], epoch)
                writer.add_scalar('learning_rate/head', optimizer.param_groups[1]['lr'], epoch)
            print(f'Epoch {epoch:3}: train MSE={train_loss:.6g}, '
                  f'validation MSE={validation_loss:.6g}', flush=True)

            # Frozen runs reference source weights; fine-tuned runs save both components.
            if validation_loss < best_loss:
                best_loss, waiting = validation_loss, 0
                if scheduler is not None:
                    record_best_learning_rates(config, epoch_rates)
                saved_checkpoint = {
                    'format_version': 1, 'head_state': head.state_dict(),
                    'config': config, 'epoch': epoch, 'validation_MSE': validation_loss,
                    'autoencoder_checkpoint': str(args.checkpoint.resolve()),
                    'autoencoder_sha256': checkpoint_hash,
                    'y_mean': torch.from_numpy(data['mean'].copy()),
                    'y_scale': torch.from_numpy(data['scale'].copy()),
                    'target_names': TARGETS,
                    'split_ids': {name: torch.from_numpy(ids.copy())
                                  for name, ids in data['splits'].items()},
                }
                if args.fine_tune:
                    saved_checkpoint.update({
                        'training_mode': 'fine_tune', 'encoder_state': encoder.state_dict(),
                        'model_config': source_checkpoint['model_config'],
                        'head_dimensions': [encoder.latent_dim, 64, 32, 3], 'head_activation': 'GELU',
                        'source_autoencoder_checkpoint': str(args.checkpoint.resolve()),
                        'source_autoencoder_sha256': checkpoint_hash,
                        'validation_predictions': torch.from_numpy(validation_predicted.copy()),
                    })
                torch.save(saved_checkpoint, head_path)
            else:
                waiting += 1
            if scheduler is not None:
                step_lr_scheduler(
                    scheduler, validation_loss, epoch_rates, config, history[-1], writer,
                    epoch, log_current=not args.fine_tune,
                )
                save_csv(output / 'training_history.csv', history)
                save_json(output / 'regression_config.json', config)
            writer.flush()

            # Stop after consecutive non-improving epochs, not from test performance.
            if waiting >= args.patience:
                print('Early stopping: validation loss has stopped improving.', flush=True)
                break

        config['timing']['fit_wall_seconds'] = perf_counter() - fit_started
        config['timing']['train_seconds'] = sum(row['train_seconds'] for row in history)
        config['timing']['validation_seconds'] = sum(row['validation_seconds'] for row in history)
        config['timing']['epochs_completed'] = len(history)

        # 5. Restore the validation-selected head before the first test encoding.
        # Test labels and errors have not influenced training or early stopping.
        if scheduler is not None:
            del saved_checkpoint
        del scheduler, optimizer
        if args.fine_tune:
            # Release final-epoch GPU weights before rebuilding the selected model.
            del encoder, head
            encoder, head, best = load_finetuned_model(head_path, device)
            _, restored_validation = evaluate_finetuned(encoder, head, validation_loader, device)
            np.testing.assert_allclose(
                restored_validation, best['validation_predictions'].numpy(), rtol=1e-4, atol=1e-5,
            )
            config['validation_reload_verified'] = True
        else:
            best = torch.load(head_path, map_location=device, weights_only=True)
            head.load_state_dict(best['head_state'], strict=True)
        test_started = perf_counter()
        if args.fine_tune:
            test_loader = regression_spectrum_loader(data, 'test', args.batch_size, device, args.seed)
            test_loss, standardized_predicted = evaluate_finetuned(encoder, head, test_loader, device)
            config['timing']['test_feature_seconds'] = 0.0
            actual = target_values(data, 'test')
        else:
            test_loader = make_spectrum_loader(data, 'test', args.batch_size, device, args.seed)
            feature_started = perf_counter()
            test_features = extract_latents(encoder, test_loader, device)
            config['timing']['test_feature_seconds'] = perf_counter() - feature_started
            actual = target_values(data, 'test')
            standardized_actual = (actual - data['mean']) / data['scale']
            test_loss, standardized_predicted = evaluate_head(head, test_features, standardized_actual, device)

        # Undo target scaling before MAE/RMSE/R2 and compare against MLP predictions
        # on exactly the same rows.
        predicted = standardized_predicted.astype(np.float64) * data['scale'] + data['mean']
        method = 'finetuned_transformer_mlp_head' if args.fine_tune else 'frozen_transformer_mlp_head'
        rows = regression_rows(actual, predicted, method)
        baseline_rows, baseline_predicted = mlp_baseline_rows(
            mlp_run, data['splits']['test'], actual, return_predictions=True,
        )
        rows += baseline_rows

        # Save paired values and IDs for later analysis without rerunning inference.
        save_csv(output / 'test_metrics.csv', rows)
        np.savez(output / 'test_predictions.npz', row_ids=data['splits']['test'],
                 actual=actual, predicted=predicted, standardized_predicted=standardized_predicted,
                 mlp_predicted=baseline_predicted)
        plot_predictions(actual, predicted, rows, output / 'prediction_scatter.png')
        save_error_comparison(actual, predicted, baseline_predicted,
                              data['splits']['test'], rows, output,
                              writer=writer if args.fine_tune else None,
                              step=best['epoch'], fine_tune=args.fine_tune)
        config['timing']['test_evaluation_and_report_seconds'] = perf_counter() - test_started

        print('\nTarget  Transformer MAE  MLP MAE  Transformer R2  MLP R2', flush=True)
        for transformer_row, mlp_row in zip(rows[:3], rows[3:]):
            print(f'{transformer_row["target"]:<6}  {transformer_row["MAE"]:>15.4f}  '
                  f'{mlp_row["MAE"]:>7.4f}  {transformer_row["R2"]:>14.4f}  '
                  f'{mlp_row["R2"]:>6.4f}', flush=True)

        # Final test metrics are logged once, attached to the selected epoch.
        writer.add_scalar('loss/test_standardized_MSE', test_loss, best['epoch'])
        for row in rows:
            print(f'{row["method"]} {row["target"]}: MAE={row["MAE"]:.4f} {row["unit"]}, '
                  f'RMSE={row["RMSE"]:.4f}, R2={row["R2"]:.4f}', flush=True)
            for metric in ['MAE', 'RMSE', 'R2']:
                writer.add_scalar(f'test/{row["method"]}/{row["target"]}/{metric}',
                                  row[metric], best['epoch'])

    # 6. Verify encoder changes match the mode and the source file is unchanged.
    encoder_unchanged = encoder_digest(encoder) == initial_encoder_hash
    if not args.fine_tune:
        if encoder.training or any(parameter.requires_grad or parameter.grad is not None
                                   for parameter in encoder.parameters()):
            raise RuntimeError('Encoder did not remain frozen in evaluation mode.')
        if not encoder_unchanged:
            raise RuntimeError('Frozen encoder weights changed.')
    elif encoder_unchanged:
        raise RuntimeError('Fine-tuned encoder weights did not change.')
    if file_sha256(args.checkpoint) != checkpoint_hash:
        raise RuntimeError('Source autoencoder checkpoint changed.')
    if args.fine_tune and file_sha256(args.head_checkpoint) != head_metadata['head_checkpoint_sha256']:
        raise RuntimeError('Source regression-head checkpoint changed.')

    # Complete the report with selection results and the exact baseline artifact.
    config['best_epoch'] = best['epoch']
    config['best_validation_standardized_MSE'] = best['validation_MSE']
    config['test_standardized_MSE'] = test_loss
    config['encoder_unchanged'] = encoder_unchanged
    config['mlp_predictions_sha256'] = file_sha256(mlp_run / 'test_predictions.npz')
    config['timing']['feature_extraction_seconds'] = (
        config['timing']['train_validation_feature_seconds'] + config['timing']['test_feature_seconds']
    )
    config['timing']['run_wall_seconds'] = perf_counter() - run_started
    save_json(output / 'regression_config.json', config)
    print('Regression results saved to:', output, flush=True)


def main():
    # Expose separate batch sizes for expensive spectrum encoding and the small
    # cached-feature head, alongside checkpoint, baseline, and training settings.
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser, include_smoke_test=False)
    parser.set_defaults(seed=None)
    parser.add_argument('--checkpoint', type=Path,
                        default=RUNS / 'tfr_aenc_20261017_183814_062427' / 'best_autoencoder.pt')
    parser.add_argument('--output', type=Path,
                        help='Output directory; default: transformer_runs/PREFIX_TIMESTAMP. '
                             'Add a numbered suffix if it contains results.')
    parser.add_argument('--prefix',
                        help='Run folder prefix; defaults to tfr_ftune with --fine-tune, '
                             'otherwise tfr_rhead. Ignored when --output is specified.')
    parser.add_argument('--mlp-run', type=Path,
                        help='Override the latest timestamped runs/mlp_* directory; splits must match.')
    parser.add_argument('--head-batch-size', type=int, default=HEAD_BATCH_SIZE)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--fine-tune', action='store_true',
                        help='Fine-tune the pretrained Transformer encoder and regression head together.')
    parser.add_argument('--head-checkpoint', type=Path,
                        help='Previously trained frozen MLP head; required with --fine-tune.')
    parser.add_argument('--encoder-learning-rate', type=float, default=1e-5,
                        help='Learning rate for pretrained encoder during fine-tuning.')
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    add_lr_arguments(parser)
    args = parser.parse_args()
    specified_seed = args.seed
    if args.seed is None:
        args.seed = SEED
    if args.prefix is not None and (not args.prefix or any(
            not (character.isalnum() or character in '_-') for character in args.prefix)):
        parser.error('Prefix must contain only letters, numbers, underscores, or hyphens.')
    if args.fine_tune and args.head_checkpoint is None:
        parser.error('--fine-tune requires --head-checkpoint.')
    if args.head_checkpoint is not None and not args.fine_tune:
        parser.error('--head-checkpoint is only supported with --fine-tune.')
    if args.head_checkpoint is not None and not args.head_checkpoint.is_file():
        parser.error(f'Head checkpoint does not exist: {args.head_checkpoint}')

    # Validate settings before encoding spectra or creating any output artifacts.
    if min(args.batch_size, args.head_batch_size, args.epochs, args.patience) < 1:
        parser.error('Batch sizes, epochs, and patience must be positive.')
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('Learning rate must be finite and positive.')
    if not np.isfinite(args.encoder_learning_rate) or args.encoder_learning_rate <= 0:
        parser.error('Encoder learning rate must be finite and positive.')
    if not np.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0:
        parser.error('Maximum gradient norm must be finite and positive.')
    if not np.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error('Weight decay must be finite and nonnegative.')
    validate_lr_arguments(parser, args)

    if args.output is None:
        prefix = args.prefix or ('tfr_ftune' if args.fine_tune else 'tfr_rhead')
        prefix = seed_run_prefix(prefix, specified_seed)
        prefix = lr_run_prefix(prefix, args)
        args.output = RUNS / f'{prefix}_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'

    # If encoding runs out of GPU memory, reduce its batch size while preserving
    # the pretrained architecture and the head being evaluated.
    try:
        train(args)
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError('GPU memory exhausted. Choose a smaller --batch-size '
                           'and a new --output.') from error


if __name__ == '__main__':
    # Allow helper imports without starting feature extraction or head training.
    main()
