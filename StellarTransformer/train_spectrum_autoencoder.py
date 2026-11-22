"""Train a label-free spectrum autoencoder. Run this stage before the other two.

Example: python train_spectrum_autoencoder.py --epochs 100
Quick pipeline check: add --smoke-test --epochs 1 --output runs/smoke/autoencoder
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import matplotlib

# Save figures to files during training, including runs without a display.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter


# Re-export shared helpers for existing evaluation and inference callers.
from train_stellar_base import (
    ROOT, DATA, RUNS, TARGETS, UNITS, SEED, BATCH_SIZE, MODEL_CONFIG, EncoderBlock,
    SpectrumEncoder, SpectrumDataset, seed_everything, choose_device, autocast_context,
    LR_ARGUMENTS, add_lr_arguments, validate_lr_arguments, layer_run_prefix, seed_run_prefix,
    lr_run_prefix, learning_rates, make_lr_scheduler, record_best_learning_rates,
    step_lr_scheduler, add_data_arguments, load_prepared_data, make_spectrum_loader, target_values,
    prepare_output, save_json, save_csv, file_sha256, extract_latents, regression_rows,
)


# Autoencoder: shared Transformer encoder -> MLP reconstruction decoder.
class SpectrumAutoencoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = SpectrumEncoder(config)

        # Hidden activations allow nonlinear reconstruction. The output stays
        # linear because median-normalized flux is not restricted to [0, 1].
        self.decoder = nn.Sequential(
            nn.Linear(config['d_model'], 512), nn.GELU(),
            nn.Linear(512, 1024), nn.GELU(),
            nn.Linear(1024, config['input_dim']),
        )

    def forward(self, spectra):
        # The training target is the input spectrum itself; no stellar labels enter here.
        return self.decoder(self.encoder(spectra))


def load_autoencoder(path, device, data, smoke_test):
    # Load onto CPU first and validate experiment identity before allocating GPU weights.
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format_version') != 1:
        raise ValueError('Unsupported autoencoder checkpoint format.')
    if checkpoint['data_provenance'] != data['provenance']:
        raise ValueError('Checkpoint spectra metadata or original split indices do not match.')
    if checkpoint['run_config']['smoke_test'] != smoke_test:
        raise ValueError('Use --smoke-test consistently; smoke checkpoints are not full experiments.')
    for name, ids in data['splits'].items():
        if not np.array_equal(checkpoint['split_ids'][name].numpy(), ids):
            raise ValueError(f'Checkpoint {name} row IDs differ from the requested experiment.')

    # Rebuild from saved architecture settings, then require every weight to match.
    # eval() disables dropout; callers separately decide whether to freeze gradients.
    checkpoint['model_config'].setdefault('use_fixed_positioning', False)
    model = SpectrumAutoencoder(checkpoint['model_config'])
    model.load_state_dict(checkpoint['model_state'], strict=True)
    model.to(device).eval()
    return model, checkpoint


# Autoencoder reconstruction evaluation.
def reconstruction_metrics(model, loader, device):
    # Evaluation does not build gradient graphs or update the model.
    model.eval()
    squared_error, absolute_error = 0.0, 0.0
    baseline_squared, baseline_absolute, n_values = 0.0, 0.0, 0
    with torch.inference_mode():
        for inputs in loader:
            inputs = inputs.to(device, non_blocking=True)
            with autocast_context(device):
                predicted = model(inputs)
            error = predicted.float() - inputs
            if not torch.isfinite(error).all():
                raise ValueError('Nonfinite reconstructed flux.')

            # FP64 accumulation prevents large batches from overflowing FP16 sums.
            squared_error += error.double().square().sum().item()
            absolute_error += error.double().abs().sum().item()

            # Flux 1 is a natural trivial prediction for median-normalized spectra.
            baseline_error = inputs.double() - 1.0
            baseline_squared += baseline_error.square().sum().item()
            baseline_absolute += baseline_error.abs().sum().item()
            n_values += inputs.numel()

    # Divide by the total number of flux values, so a short final batch has the
    # correct weight rather than counting as much as a full batch.
    return {
        'MSE': squared_error / n_values, 'MAE': absolute_error / n_values,
        'constant_MSE': baseline_squared / n_values,
        'constant_MAE': baseline_absolute / n_values,
    }


def plot_reconstructions(model, data, split, device, path):
    # Use fixed saved row IDs so the illustrated spectra can be found again.
    row_ids = data['splits'][split][:3]
    inputs = torch.from_numpy(np.array(data['X'][row_ids], dtype=np.float32))
    model.eval()
    with torch.inference_mode(), autocast_context(device):
        predicted = model(inputs.to(device)).float().cpu().numpy()

    # Overlay the input, reconstruction, and constant reference on the same bin axis.
    fig, axes = plt.subplots(len(row_ids), 1, figsize=(12, 3 * len(row_ids)),
                             squeeze=False, constrained_layout=True)
    for index, (ax, row_id) in enumerate(zip(axes[:, 0], row_ids)):
        ax.plot(inputs[index].numpy(), label='Original', lw=0.8)
        ax.plot(predicted[index], label='Reconstructed', lw=0.8, alpha=0.85)
        ax.axhline(1, color='gray', ls=':', label='Constant flux 1')
        ax.set(xlabel='Wavelength bin', ylabel='Median-normalized flux',
               title=f'{split.capitalize()} row {row_id}')
        ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return row_ids.tolist()


# Stage 1: train on flux only and select the best validation checkpoint.
def train_epoch(model, loader, optimizer, scaler, device, log_every=250,
                writer=None, epoch=1):
    model.train()
    loss_sum, n_rows, successful_steps = 0.0, 0, 0
    started = perf_counter()
    for batch_index, inputs in enumerate(loader, start=1):
        inputs = inputs.to(device, non_blocking=True)

        # Clear the previous batch's gradients. Reconstruct all bins under AMP,
        # but calculate the MSE from FP32 predictions to avoid FP16 overflow.
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device):
            predicted = model(inputs)
            loss = F.mse_loss(predicted.float(), inputs)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite reconstruction loss. Check input ranges and learning rate.')

        # Scaling protects small FP16 gradients. The scaler skips an optimizer
        # update if gradients overflow and lowers the scale before the next batch.
        scaler.scale(loss).backward()
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()

        # A lowered scale identifies a skipped update; detect a completely failed epoch.
        successful_steps += int(scaler.get_scale() >= previous_scale)
        loss_sum += loss.item() * len(inputs)
        n_rows += len(inputs)

        # Report progress within long epochs; timing includes data loading,
        # transfers, forward/backward computation, and optimizer updates.
        if batch_index % log_every == 0 or batch_index == len(loader):
            elapsed = perf_counter() - started
            remaining = elapsed * (len(loader) - batch_index) / batch_index
            if writer is not None:
                global_step = (epoch - 1) * len(loader) + batch_index
                writer.add_scalar('reconstruction/batch_MSE', loss.item(), global_step)
                writer.add_scalar('reconstruction/running_train_MSE', loss_sum / n_rows,
                                  global_step)
                writer.add_scalar('progress/epoch', epoch - 1 + batch_index / len(loader),
                                  global_step)
                writer.flush()
            print(f'  Training batch {batch_index}/{len(loader)}: '
                  f'running MSE={loss_sum / n_rows:.6g}, '
                  f'elapsed={elapsed / 60:.2f} min, remaining~{remaining / 60:.2f} min', flush=True)

    if successful_steps == 0:
        raise RuntimeError('All optimizer steps were skipped due to nonfinite gradients.')
    return loss_sum / n_rows, successful_steps


def train(args):
    run_started = perf_counter()

    # 1. Establish reproducible settings and load only the prepared flux inputs.
    seed_everything(args.seed)
    device = choose_device(args.device)
    data = load_prepared_data(args)
    output = prepare_output(args.output)

    # Test data is deferred until checkpoint selection is complete.
    train_loader = make_spectrum_loader(data, 'train', args.batch_size, device, args.seed, True)
    validation_loader = make_spectrum_loader(data, 'validation', args.batch_size, device, args.seed)

    # 2. Initialize the agreed architecture and optimizer. Model weights stay
    # FP32; GradScaler is active only for CUDA mixed-precision training.
    model_config = {
        **MODEL_CONFIG, 'd_model': args.d_model, 'latent_dim': args.d_model,
        'n_heads': args.n_heads, 'n_layers': getattr(args, 'n_layers', MODEL_CONFIG['n_layers']),
        'dropout': args.dropout,
        'use_fixed_positioning': args.use_fixed_positioning,
    }
    positioning = ('fixed normalized coordinates with trainable projection'
                   if args.use_fixed_positioning else 'learned absolute embeddings')
    print('Positioning:', positioning, flush=True)
    model = SpectrumAutoencoder(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                 weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')

    # Save the choices needed to interpret and reproduce this particular run.
    config = {
        'model': model_config, 'seed': args.seed, 'epochs': args.epochs,
        'positioning': positioning,
        'batch_size': args.batch_size, 'learning_rate': args.learning_rate,
        'log_every': args.log_every,
        'weight_decay': args.weight_decay, 'patience': args.patience,
        'device': str(device), 'precision': 'cuda_fp16_amp' if device.type == 'cuda' else 'fp32',
        'torch_version': str(torch.__version__), 'smoke_test': args.smoke_test,
        'data_paths': data['paths'], 'data_provenance': data['provenance'],
        'split_counts': {name: len(ids) for name, ids in data['splits'].items()},
        'normalization': 'prepared per-spectrum median; no additional normalization',
        'attention': 'noncausal scaled_dot_product_attention; automatic backend selection',
        'normalization_order': 'pre-norm blocks, final CLS LayerNorm',
        'activation': 'GELU', 'decoder_dimensions': [model_config['d_model'], 512, 1024, 4000],
    }
    scheduler = make_lr_scheduler(
        optimizer, args, config, ['model'], 'validation_reconstruction_MSE',
    )
    save_json(output / 'config.json', config)
    best_loss, waiting, history = float('inf'), 0, []
    checkpoint_path = output / 'best_autoencoder.pt'
    print(f'TensorBoard: tensorboard --logdir "{RUNS}"', flush=True)
    print('TensorBoard events:', output / 'tensorboard', flush=True)

    # Time the complete fit separately from final evaluation and plotting.
    # Each loss.item() synchronizes its batch, so pending CUDA work is included.
    fit_started = perf_counter()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)


    # 3. Alternate training updates with gradient-free validation each epoch.
    with SummaryWriter(str(output / 'tensorboard')) as writer:
        writer.add_text('configuration', json.dumps(config, indent=2))
        for epoch in range(1, args.epochs + 1):
            if scheduler is not None:
                epoch_rates = learning_rates(optimizer)
            print(f'Starting epoch {epoch}/{args.epochs}', flush=True)
            epoch_started = perf_counter()
            train_loss, steps = train_epoch(model, train_loader, optimizer, scaler,
                                           device, args.log_every, writer=writer, epoch=epoch)
            train_seconds = perf_counter() - epoch_started
            validation_started = perf_counter()
            validation = reconstruction_metrics(model, validation_loader, device)
            validation_seconds = perf_counter() - validation_started
            validation_loss = validation['MSE']
            if scheduler is not None and not np.isfinite(validation_loss):
                raise ValueError('Scheduler requires finite validation loss.')

            # Persist history each epoch so completed progress remains inspectable
            # if the run stops; TensorBoard provides the corresponding live curves.
            history.append({
                'epoch': epoch, 'train_MSE': train_loss, 'validation_MSE': validation_loss,
                'validation_constant_MSE': validation['constant_MSE'], 'optimizer_steps': steps,
                'train_seconds': train_seconds, 'validation_seconds': validation_seconds,
                'train_validation_seconds': train_seconds + validation_seconds,
            })
            if scheduler is None:
                save_csv(output / 'history.csv', history)
            writer.add_scalar('reconstruction/train_MSE', train_loss, epoch)
            writer.add_scalar('reconstruction/validation_MSE', validation_loss, epoch)
            writer.add_scalar('reconstruction/validation_constant_MSE', validation['constant_MSE'], epoch)
            writer.add_scalar('timing/train_seconds', train_seconds, epoch)
            writer.add_scalar('timing/validation_seconds', validation_seconds, epoch)
            print(f'Epoch {epoch:3}: train MSE={train_loss:.6g}, validation MSE={validation_loss:.6g}, '
                  f'constant MSE={validation["constant_MSE"]:.6g}, '
                  f'train={train_seconds / 60:.2f} min, '
                  f'validation={validation_seconds / 60:.2f} min', flush=True)

            # Save improvements only. state_dict includes the encoder, CLS token,
            # positional embeddings, and decoder; split IDs preserve row provenance.
            if validation_loss < best_loss:
                best_loss, waiting = validation_loss, 0
                if scheduler is not None:
                    record_best_learning_rates(config, epoch_rates)
                torch.save({
                    'format_version': 1, 'model_config': model_config,
                    'model_state': model.state_dict(), 'run_config': config,
                    'epoch': epoch, 'validation_MSE': best_loss,
                    'data_provenance': data['provenance'],
                    'split_ids': {name: torch.from_numpy(ids.copy())
                                  for name, ids in data['splits'].items()},
                }, checkpoint_path)
            else:
                waiting += 1
            if scheduler is not None:
                step_lr_scheduler(
                    scheduler, validation_loss, epoch_rates, config, history[-1], writer, epoch,
                )
                save_csv(output / 'history.csv', history)
                save_json(output / 'config.json', config)
            writer.flush()

            # Patience counts consecutive epochs without a new validation minimum.
            if waiting >= args.patience:
                print('Early stopping: validation loss has stopped improving.', flush=True)
                break

    fit_seconds = perf_counter() - fit_started

    # Reload from disk and verify both required output shapes without test data.
    if scheduler is not None:
        del scheduler, optimizer, model
    restored, checkpoint = load_autoencoder(checkpoint_path, device, data, args.smoke_test)
    example = next(iter(validation_loader)).to(device)
    with torch.inference_mode(), autocast_context(device):
        latent = restored.encoder(example)
        reconstructed = restored(example)
    if latent.shape != (len(example), model_config['d_model']) or reconstructed.shape != example.shape:
        raise RuntimeError('Reloaded checkpoint failed the architecture shape checks.')

    # 4. Report the restored model, including its trivial-baseline comparison,
    # and save example spectra and their row IDs for visual inspection.
    final_validation = reconstruction_metrics(restored, validation_loader, device)
    plot_ids = plot_reconstructions(restored, data, 'validation', device,
                                   output / 'reconstruction_examples.png')
    config['best_epoch'] = checkpoint['epoch']
    config['best_validation'] = final_validation
    config['reconstruction_plot_row_ids'] = plot_ids
    config['checkpoint_sha256'] = file_sha256(checkpoint_path)

    # 5. Evaluate the selected model on the saved test split, with no updates.
    # Reconstruction targets are still flux values; stellar labels remain unused.
    test_started = perf_counter()
    test_loader = make_spectrum_loader(data, 'test', args.batch_size, device, args.seed)
    test_metrics = reconstruction_metrics(restored, test_loader, device)
    config['test_reconstruction_plot_row_ids'] = plot_reconstructions(
        restored, data, 'test', device, output / 'test_reconstruction_examples.png',
    )
    test_seconds = perf_counter() - test_started
    reconstruction_rows = []
    for split, metrics in [('validation', final_validation), ('test', test_metrics)]:
        reconstruction_rows.append({
            'split': split, 'method': 'autoencoder',
            'MSE': metrics['MSE'], 'MAE': metrics['MAE'],
        })
        reconstruction_rows.append({
            'split': split, 'method': 'constant_flux_1',
            'MSE': metrics['constant_MSE'], 'MAE': metrics['constant_MAE'],
        })
    save_csv(output / 'reconstruction_metrics.csv', reconstruction_rows)

    # Record measured wall-clock times, not estimates from a small smoke run.
    # Fit wall time includes validation, checkpoint writes, and epoch logging;
    # training-only time sums just the training phase of each completed epoch.
    config['test_reconstruction'] = test_metrics
    config['verified_latent_shape'] = list(latent.shape)
    config['timing'] = {
        'epochs_completed': len(history),
        'train_seconds': sum(row['train_seconds'] for row in history),
        'validation_seconds': sum(row['validation_seconds'] for row in history),
        'fit_wall_seconds': fit_seconds,
        'final_test_and_plot_seconds': test_seconds,
        'run_wall_seconds': perf_counter() - run_started,
    }
    if device.type == 'cuda':
        config['peak_cuda_allocated_GiB'] = torch.cuda.max_memory_allocated(device) / 1024**3
        config['peak_cuda_reserved_GiB'] = torch.cuda.max_memory_reserved(device) / 1024**3

    save_json(output / 'config.json', config)
    print(f'Reloaded best epoch {checkpoint["epoch"]}: latent {tuple(latent.shape)}, '
          f'reconstruction {tuple(reconstructed.shape)}', flush=True)
    print(f'Validation MSE={final_validation["MSE"]:.6g}; '
          f'constant-spectrum MSE={final_validation["constant_MSE"]:.6g}', flush=True)
    print(f'Test MSE={test_metrics["MSE"]:.6g}, MAE={test_metrics["MAE"]:.6g}; '
          f'constant-spectrum MSE={test_metrics["constant_MSE"]:.6g}, '
          f'MAE={test_metrics["constant_MAE"]:.6g}', flush=True)
    print(f'Training-only time={config["timing"]["train_seconds"] / 60:.2f} min; '
          f'fit wall time={fit_seconds / 60:.2f} min; '
          f'full run time={config["timing"]["run_wall_seconds"] / 60:.2f} min', flush=True)


def main():
    # Expose embedding and latent width alongside training settings.
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.set_defaults(seed=None)
    add_lr_arguments(parser)
    parser.add_argument('--output', type=Path,
                        help='Output directory; default: transformer_runs/PREFIX_YYYYMMDD_HHMMSS_microseconds. '
                             'Add a numbered suffix if the directory contains results.')
    parser.add_argument('--prefix', default='tfr_aenc',
                        help='Run folder prefix (default: tfr_aenc). Ignored when --output is specified.')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--d-model', type=int, default=MODEL_CONFIG['d_model'],
                        help='Embedding and latent width; must be positive and divisible by n-heads.')
    parser.add_argument('--n-heads', type=int,
                        help='Number of attention heads; must divide d-model (default: 4); adds _AH<count> when specified.')
    parser.add_argument('--n-layers', type=int, default=argparse.SUPPRESS,
                        help='Number of Transformer layers (default: 4); adds _L<count> to the prefix when specified.')
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--use-fixed-positioning', action='store_true',
                        help='Use fixed normalized coordinates with a trainable linear projection '
                             'instead of learned positional embeddings.')
    parser.add_argument('--log-every', type=int, default=250,
                        help='Report training progress every this many batches.')
    args = parser.parse_args()
    specified_seed = args.seed
    if args.seed is None:
        args.seed = SEED
    n_heads_specified = args.n_heads is not None
    if not n_heads_specified:
        args.n_heads = MODEL_CONFIG['n_heads']

    # Reject invalid settings before opening data files or creating run outputs.
    if not args.prefix or any(
            not (character.isalnum() or character in '_-') for character in args.prefix):
        parser.error('Prefix must contain only letters, numbers, underscores, or hyphens.')
    if args.d_model <= 0 or args.n_heads <= 0:
        parser.error('--d-model and --n-heads must both be positive integers.')
    if args.d_model % args.n_heads != 0:
        parser.error(f'--d-model ({args.d_model}) must be divisible by --n-heads '
                     f'({args.n_heads}): d_model % n_heads must equal 0.')
    if getattr(args, 'n_layers', MODEL_CONFIG['n_layers']) < 1:
        parser.error('--n-layers must be a positive integer.')
    if min(args.epochs, args.patience, args.batch_size, args.log_every) < 1:
        parser.error('Epochs, patience, batch size, and log frequency must be positive.')
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('Learning rate must be finite and positive.')
    if not np.isfinite(args.weight_decay) or args.weight_decay < 0 or not 0 <= args.dropout < 1:
        parser.error('Weight decay must be finite and nonnegative; dropout must be in [0, 1).')
    validate_lr_arguments(parser, args)
    args.prefix = layer_run_prefix(args.prefix, args, args.n_heads if n_heads_specified else None)
    args.prefix = seed_run_prefix(args.prefix, specified_seed)
    args.prefix = lr_run_prefix(args.prefix, args)

    # Keep functional checks short and place default smoke artifacts separately.
    if args.smoke_test:
        args.epochs = min(args.epochs, 2)
    if args.output is None:
        run_root = RUNS / 'smoke' if args.smoke_test else RUNS
        args.output = run_root / f'{args.prefix}_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'

    # Reduce the encoding batch size on memory failure rather than changing the model.
    try:
        train(args)
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError('GPU memory exhausted. Rerun in a new output directory with '
                           'a smaller --batch-size (4 -> 2 -> 1); keep the architecture.') from error


if __name__ == '__main__':
    # Other stages import this file's helpers without starting autoencoder training.
    main()
