"""Train a supervised spectrum Transformer from random initialization.

No autoencoder, reconstruction decoder, or pretrained weights are used.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from train_spectrum_autoencoder import (
    LR_ARGUMENTS, MODEL_CONFIG, RUNS, SEED, TARGETS, UNITS, SpectrumEncoder, add_data_arguments,
    add_lr_arguments, choose_device, file_sha256, layer_run_prefix, learning_rates, load_prepared_data,
    lr_run_prefix, make_lr_scheduler, prepare_output, record_best_learning_rates,
    regression_rows, save_csv, save_json, seed_everything, seed_run_prefix, step_lr_scheduler,
    target_values, validate_lr_arguments,
)
from train_stellar_regression_head import (
    MLP_PREDICTION_LABEL, encoder_digest, evaluate_finetuned, find_mlp_run, make_regression_head,
    log_validation_mae, mlp_baseline_rows, plot_predictions, regression_spectrum_loader,
    train_finetune_epoch,
)


METHOD = 'supervised_transformer_regressor'
THREE_HEAD_METHOD = 'supervised_transformer_3heads'
THREE_CLS_METHOD = 'supervised_transformer_3cls_3heads'


class StellarRegressionHeads(nn.Module):
    """Independent MLPs returning standardized Teff, FeH, logg in that order."""

    def __init__(self, d_model, three_clss=False):
        super().__init__()
        self.d_model = d_model
        self.three_clss = three_clss

        def make_head():
            return nn.Sequential(
                nn.Linear(d_model, 64), nn.GELU(),
                nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1),
            )

        self.teff = make_head()
        self.feh = make_head()
        self.logg = make_head()

    def forward(self, z):
        expected = (3, self.d_model) if self.three_clss else (self.d_model,)
        if z.ndim != len(expected) + 1 or tuple(z.shape[1:]) != expected:
            raise ValueError(f'Expected regression-head input shaped (B, {expected}).')
        if self.three_clss:
            return torch.cat([self.teff(z[:, 0, :]), self.feh(z[:, 1, :]),
                              self.logg(z[:, 2, :])], dim=1)
        return torch.cat([self.teff(z), self.feh(z), self.logg(z)], dim=1)


class SupervisedTransformer(nn.Module):
    """Jointly train a fresh encoder with shared or target-specific MLPs."""

    def __init__(self, model_config, three_mlps=False, three_clss=False):
        super().__init__()
        if three_clss and not three_mlps:
            raise ValueError('three_clss=True requires three_mlps=True.')
        num_cls_tokens = 3 if three_clss else 1
        if model_config.get('num_cls_tokens', num_cls_tokens) != num_cls_tokens:
            raise ValueError('num_cls_tokens is inconsistent with three_clss.')
        model_config = {**model_config, 'num_cls_tokens': num_cls_tokens}
        self.encoder = SpectrumEncoder(model_config)
        self.head = (StellarRegressionHeads(model_config['d_model'], three_clss=three_clss) if three_mlps
                     else make_regression_head(model_config['d_model']))

    def forward(self, spectra):
        return self.head(self.encoder(spectra))


def load_supervised_model(path, device):
    """Restore a complete inference model without an autoencoder checkpoint.

    Outputs are standardized; invert with checkpoint y_scale and y_mean.
    """
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format_version') != 1 or checkpoint.get('method') not in (METHOD, THREE_HEAD_METHOD, THREE_CLS_METHOD):
        raise ValueError('Unsupported supervised Transformer checkpoint.')
    if checkpoint['target_names'] != TARGETS:
        raise ValueError('Checkpoint target order differs from Teff, FeH, logg.')
    model = SupervisedTransformer(
        checkpoint['model_config'],
        three_mlps=checkpoint['method'] in (THREE_HEAD_METHOD, THREE_CLS_METHOD),
        three_clss=checkpoint['method'] == THREE_CLS_METHOD,
    )
    model.encoder.load_state_dict(checkpoint['encoder_state'], strict=True)
    model.head.load_state_dict(checkpoint['head_state'], strict=True)
    return model.to(device).eval(), checkpoint


def checked_evaluation(model, loader, device):
    loss, predictions = evaluate_finetuned(model.encoder, model.head, loader, device)
    if predictions.shape != (len(loader.dataset), 3) or not np.isfinite(loss):
        raise ValueError('Expected finite evaluation loss and predictions shaped (N, 3).')
    return loss, predictions


def logged_batches(loader, log_every):
    """Report batch progress while keeping the shared optimizer loop unchanged."""
    for index, batch in enumerate(loader, start=1):
        yield batch
        if index % log_every == 0:
            print(f'  Training batch {index}/{len(loader)} completed', flush=True)


# Adapted from save_error_comparison: retain reports with an accurate scratch-training label.
def save_supervised_comparison(actual, predicted, baseline, row_ids, rows, output,
                          writer=None, step=0, three_mlps=False, three_clss=False):
    """Save aligned test predictions, residuals, and physical-unit errors."""
    predictions = [predicted, baseline]
    transformer_label = 'Supervised Transformer'
    if three_clss:
        transformer_label += ' + 3 CLS'
    head_label = '3 MLP heads' if three_mlps else 'MLP head'
    methods = [f'{transformer_label} + {head_label}', MLP_PREDICTION_LABEL]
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
    started = perf_counter()
    if args.three_clss:
        args.three_mlps = True
    method = (THREE_CLS_METHOD if args.three_clss
              else THREE_HEAD_METHOD if args.three_mlps else METHOD)
    seed_everything(args.seed)
    device = choose_device(args.device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    data = load_prepared_data(args, include_targets=True)
    with np.load(data['paths']['splits'], allow_pickle=False) as saved:
        original_split_ids = {name: torch.from_numpy(saved[name].copy())
                              for name in ['train', 'validation', 'test']}
    # Split fingerprints are checked before training; test predictions stay unopened.
    mlp_run = find_mlp_run(data, args.mlp_run)
    model_config = {
        **MODEL_CONFIG, 'd_model': args.d_model, 'latent_dim': args.d_model,
        'n_heads': args.n_heads, 'n_layers': getattr(args, 'n_layers', 4),
        'dim_feedforward': 4 * args.d_model,
        'dropout': args.dropout, 'use_fixed_positioning': args.use_fixed_positioning,
        'patch_size': args.patch_size, 'num_cls_tokens': 3 if args.three_clss else 1,
    }
    model = SupervisedTransformer(model_config, three_mlps=args.three_mlps,
                                  three_clss=args.three_clss).to(device)
    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError('All encoder and head parameters must be trainable.')
    components = {'encoder': model.encoder}
    if args.three_mlps:
        components.update(dict(model.head.named_children()))
    else:
        components['head'] = model.head
    initial_digests = {name: encoder_digest(component) for name, component in components.items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    train_loader = regression_spectrum_loader(
        data, 'train', args.batch_size, device, args.seed, shuffle=True,
    )
    validation_loader = regression_spectrum_loader(
        data, 'validation', args.batch_size, device, args.seed,
    )
    output = prepare_output(args.output)
    checkpoint_name = ('best_supervised_transformer_3cls.pt' if args.three_clss
                       else 'best_supervised_transformer_3heads.pt' if args.three_mlps
                       else 'best_supervised_transformer.pt')
    checkpoint_path = output / checkpoint_name
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
                if args.lr_scheduler == 'plateau' or key not in LR_ARGUMENTS}
    config = {
        'method': method, 'initialization': 'random; joint supervised training',
        'model_config': model_config, 'training_config': settings,
        'patch_size': args.patch_size, 'num_patches': model.encoder.num_patches,
        'sequence_length': model.encoder.sequence_length,
        'num_cls_tokens': model.encoder.num_cls_tokens,
        'd_model': args.d_model, 'n_heads': args.n_heads, 'n_layers': model_config['n_layers'],
        'learning_rate': args.learning_rate, 'batch_size': args.batch_size,
        'head_dimensions': [args.d_model, 64, 32, 1 if args.three_mlps else 3],
        'head_count': 3 if args.three_mlps else 1, 'head_activation': 'GELU',
        'seed': args.seed, 'target_names': TARGETS, 'units': UNITS,
        'y_mean': data['mean'].tolist(), 'y_scale': data['scale'].tolist(),
        'data_paths': data['paths'], 'data_provenance': data['provenance'],
        'split_counts': {name: len(ids) for name, ids in data['splits'].items()},
        'device': str(device), 'torch_version': str(torch.__version__),
        'smoke_test': args.smoke_test, 'mlp_run': str(mlp_run),
        'final_checkpoint': str(checkpoint_path.resolve()),
    }
    if args.three_clss:
        config['cls_target_mapping'] = {str(i): target for i, target in enumerate(TARGETS)}
    scheduler = make_lr_scheduler(
        optimizer, args, config, ['model'], 'validation_standardized_MSE',
    )
    save_json(output / 'regression_config.json', config)
    history, best_loss, waiting = [], float('inf'), 0
    print(f'TensorBoard: tensorboard --logdir "{RUNS}"', flush=True)
    with SummaryWriter(str(output / 'tensorboard')) as writer:
        writer.add_text('configuration', json.dumps(config, indent=2))
        for epoch in range(1, args.epochs + 1):
            epoch_rates = learning_rates(optimizer) if scheduler is not None else None
            epoch_started = perf_counter()
            # Reuse the joint AMP/clipping loop; neither component is pretrained.
            train_loss, successful_steps = train_finetune_epoch(
                model.encoder, model.head, logged_batches(train_loader, args.log_every), optimizer, scaler,
                device, args.max_grad_norm,
            )
            train_seconds = perf_counter() - epoch_started
            if not np.isfinite(train_loss):
                raise ValueError('Nonfinite training loss.')
            if epoch == 1:
                for name, component in components.items():
                    if any(p.grad is None for p in component.parameters()):
                        raise RuntimeError(f'{name} parameters did not all receive gradients.')
                    if encoder_digest(component) == initial_digests[name]:
                        raise RuntimeError(f'{name} weights did not update.')
                config['joint_gradients_and_updates_verified'] = True
            validation_started = perf_counter()
            validation_loss, validation_predictions = checked_evaluation(model, validation_loader, device)
            validation_seconds = perf_counter() - validation_started
            log_validation_mae(writer, data, validation_predictions, epoch)
            steps = len(train_loader)
            row = {
                'epoch': epoch, 'train_MSE': train_loss, 'validation_MSE': validation_loss,
                'train_seconds': train_seconds, 'validation_seconds': validation_seconds,
                'successful_steps': successful_steps, 'skipped_steps': steps - successful_steps,
            }
            history.append(row)
            if scheduler is None:
                save_csv(output / 'training_history.csv', history)
            for tag, value in {
                'loss/train_standardized_MSE': train_loss,
                'loss/validation_standardized_MSE': validation_loss,
                'learning_rate': optimizer.param_groups[0]['lr'], 'progress/epoch': epoch,
                'timing/train_seconds': train_seconds,
                'timing/validation_seconds': validation_seconds,
                'optimizer/skipped_steps': steps - successful_steps,
            }.items():
                writer.add_scalar(tag, value, epoch)
            print(f'Epoch {epoch:3}: train MSE={train_loss:.6g}, '
                  f'validation MSE={validation_loss:.6g}, skipped steps={steps - successful_steps}', flush=True)
            if validation_loss < best_loss:
                best_loss, waiting = validation_loss, 0
                if scheduler is not None:
                    record_best_learning_rates(config, epoch_rates)
                torch.save({
                    'format_version': 1, 'method': method,
                    'encoder_state': model.encoder.state_dict(),
                    'head_state': model.head.state_dict(), 'model_config': model_config,
                    'config': config, 'training_config': settings, 'seed': args.seed,
                    'epoch': epoch, 'best_epoch': epoch, 'validation_MSE': validation_loss,
                    'target_names': TARGETS, 'units': UNITS,
                    'y_mean': torch.from_numpy(data['mean'].copy()),
                    'y_scale': torch.from_numpy(data['scale'].copy()),
                    'data_provenance': data['provenance'],
                    'split_ids': {name: torch.from_numpy(ids.copy()) for name, ids in data['splits'].items()},
                    'original_split_ids': original_split_ids,
                    'validation_predictions': torch.from_numpy(validation_predictions.copy()),
                }, checkpoint_path)
            else:
                waiting += 1
            if scheduler is not None:
                step_lr_scheduler(scheduler, validation_loss, epoch_rates, config, row,
                                  writer, epoch, log_current=False)
                save_csv(output / 'training_history.csv', history)
                save_json(output / 'regression_config.json', config)
            writer.flush()
            if waiting >= args.patience:
                print('Early stopping: validation loss has stopped improving.', flush=True)
                break

        # Test rows enter evaluation only after validation-based model selection.
        del scheduler, optimizer, components, model
        model, best = load_supervised_model(checkpoint_path, device)
        _, restored = checked_evaluation(model, validation_loader, device)
        np.testing.assert_allclose(restored, best['validation_predictions'].numpy(), rtol=1e-4, atol=1e-5)
        config['validation_reload_verified'] = True
        test_loader = regression_spectrum_loader(data, 'test', args.batch_size, device, args.seed)
        test_loss, standardized_predicted = checked_evaluation(model, test_loader, device)
        actual = target_values(data, 'test')
        predicted = standardized_predicted.astype(np.float64) * data['scale'] + data['mean']
        rows = regression_rows(actual, predicted, method)
        baseline_rows, baseline_predicted = mlp_baseline_rows(
            mlp_run, data['splits']['test'], actual, return_predictions=True,
        )
        rows += baseline_rows
        save_csv(output / 'test_metrics.csv', rows)
        np.savez(output / 'test_predictions.npz', row_ids=data['splits']['test'],
                 actual=actual, predicted=predicted, standardized_predicted=standardized_predicted,
                 mlp_predicted=baseline_predicted)
        plot_predictions(actual, predicted, rows, output / 'prediction_scatter.png')
        save_supervised_comparison(actual, predicted, baseline_predicted,
                                   data['splits']['test'], rows, output, writer, best['epoch'],
                                   three_mlps=args.three_mlps, three_clss=args.three_clss)
        print('\nTarget  Transformer MAE  MLP MAE  Transformer R2  MLP R2', flush=True)
        for transformer_row, mlp_row in zip(rows[:3], rows[3:]):
            print(f'{transformer_row["target"]:<6}  {transformer_row["MAE"]:>15.4f}  '
                  f'{mlp_row["MAE"]:>7.4f}  {transformer_row["R2"]:>14.4f}  '
                  f'{mlp_row["R2"]:>6.4f}', flush=True)
        writer.add_scalar('loss/test_standardized_MSE', test_loss, best['epoch'])
        for row in rows:
            print(f'{row["method"]} {row["target"]}: MAE={row["MAE"]:.4f} {row["unit"]}, '
                  f'RMSE={row["RMSE"]:.4f}, R2={row["R2"]:.4f}', flush=True)
            for metric in ['MAE', 'RMSE', 'R2']:
                writer.add_scalar(f'test/{row["method"]}/{row["target"]}/{metric}', row[metric], best['epoch'])
        if device.type == 'cuda':
            for name, value in {
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                'peak_reserved_bytes': torch.cuda.max_memory_reserved(device),
            }.items():
                config[f'cuda_{name}'] = value
                writer.add_scalar(f'memory/cuda_{name}', value, best['epoch'])
    config.update({
        'best_epoch': best['epoch'], 'best_validation_standardized_MSE': best_loss,
        'test_standardized_MSE': test_loss, 'epochs_completed': len(history),
        'run_wall_seconds': perf_counter() - started,
        'mlp_predictions_sha256': file_sha256(mlp_run / 'test_predictions.npz'),
    })
    save_json(output / 'regression_config.json', config)
    print('Supervised regression results saved to:', output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.set_defaults(seed=None)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--prefix', help='Run prefix; defaults to tfr_streg, tfr_streg_3heads, or tfr_streg_3cls_3heads.')
    parser.add_argument('--3MLPs', '--three-mlps', dest='three_mlps', action='store_true',
                        help='Use independent Teff, FeH, logg MLPs instead of one shared MLP.')
    parser.add_argument('--3CLSs', dest='three_clss', action='store_true',
                        help='Use three target-specific CLS tokens, automatically enabling three independent regression MLPs.')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    add_lr_arguments(parser)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--patch-size', type=int, default=1,
                        help='Number of consecutive spectral bins per Transformer token (default: 1).')
    parser.add_argument('--d-model', type=int, default=128)
    parser.add_argument('--n-heads', type=int,
                        help='Number of attention heads (default: 4); adds _AH<count> when specified.')
    parser.add_argument('--n-layers', type=int, default=argparse.SUPPRESS,
                        help='Number of Transformer layers (default: 4); adds _L<count> to the prefix when specified.')
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--use-fixed-positioning', action='store_true')
    parser.add_argument('--log-every', type=int, default=250,
                        help='Print training progress every this many batches.')
    parser.add_argument('--mlp-run', type=Path)
    args = parser.parse_args()
    specified_seed = args.seed
    if args.seed is None:
        args.seed = SEED
    n_heads_specified = args.n_heads is not None
    if not n_heads_specified:
        args.n_heads = 4
    if args.three_clss:
        args.three_mlps = True
    if args.prefix is None:
        args.prefix = ('tfr_streg_3cls_3heads' if args.three_clss
                       else 'tfr_streg_3heads' if args.three_mlps else 'tfr_streg')
        if args.patch_size > 1:
            args.prefix += f'_p{args.patch_size}'
    if args.patch_size < 1 or MODEL_CONFIG['input_dim'] % args.patch_size != 0:
        parser.error(f'Patch size must be positive and divide the spectrum length '
                     f'({MODEL_CONFIG["input_dim"]}) exactly.')
    if args.d_model <= 0 or args.n_heads <= 0 or args.d_model % args.n_heads != 0:
        parser.error('d_model and n_heads must be positive, and d_model % n_heads must equal 0.')
    if getattr(args, 'n_layers', 4) < 1:
        parser.error('--n-layers must be a positive integer.')
    if min(args.epochs, args.patience, args.batch_size, args.log_every) < 1:
        parser.error('Epochs, patience, batch size, and log frequency must be positive.')
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('Learning rate must be finite and positive.')
    if not np.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0:
        parser.error('Maximum gradient norm must be finite and positive.')
    if not np.isfinite(args.weight_decay) or args.weight_decay < 0 or not 0 <= args.dropout < 1:
        parser.error('Weight decay must be finite and nonnegative; dropout must be in [0, 1).')
    if not args.prefix or any(not (c.isalnum() or c in '_-') for c in args.prefix):
        parser.error('Prefix must contain only letters, numbers, underscores, or hyphens.')
    validate_lr_arguments(parser, args)
    args.prefix = layer_run_prefix(args.prefix, args, args.n_heads if n_heads_specified else None)
    args.prefix = seed_run_prefix(args.prefix, specified_seed)
    args.prefix = lr_run_prefix(args.prefix, args)
    if args.smoke_test:
        args.epochs = min(args.epochs, 2)
    if args.output is None:
        run_root = RUNS / 'smoke' if args.smoke_test else RUNS
        args.output = run_root / f'{args.prefix}_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
    try:
        train(args)
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError('GPU memory exhausted. Reduce --batch-size and use a new output directory.') from error


if __name__ == '__main__':
    main()
