"""Train the selected single MLP (Optuna depth trial 45) and evaluate its best checkpoint."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parent
LOCALROOT = ROOT.parent
DATA = LOCALROOT / 'Data' / 'stellar_data'
SELECTED_RUN = LOCALROOT / 'runs' / 'mlp_depth_selected_20261028'
SELECTED_CHECKPOINT = SELECTED_RUN / 'best_model.pt'
TARGETS = ['Teff', 'FeH', 'logg']
UNITS = ['K', 'dex', 'dex']

# Exact settings of the single model with recorded test logg R² 0.862104776.
EPOCHS = 200
SEED = 42
BATCH_SIZE = 128
LEARNING_RATE = 0.0018969716240691847
WEIGHT_DECAY = 7.254659432618137e-05
PATIENCE = 20
DROPOUT_RATE = 0.15886831078700622
SHARED_HIDDEN_SIZES = (768, 1024, 384)
BRANCH_HIDDEN_SIZES = (256, 256)
MIN_VALIDATION_R2 = {'Teff': 0.9827686796760813, 'FeH': 0.9429638441854021}
CPU_THREADS = 4
SCHEDULER = dict(mode='min', factor=0.5, patience=8, threshold=0.0, min_lr=1e-6)


def hidden_block(input_size, output_size):
    return [nn.Linear(input_size, output_size), nn.BatchNorm1d(output_size),
            nn.GELU(), nn.Dropout(DROPOUT_RATE)]


class BranchedMLP(nn.Module):
    """One network with shared features and a regression head for each target."""

    def __init__(self):
        super().__init__()
        def layers(start, sizes):
            blocks = []
            for size in sizes:
                blocks.extend(hidden_block(start, size))
                start = size
            return blocks
        self.shared = nn.Sequential(*layers(4000, SHARED_HIDDEN_SIZES))
        self.heads = nn.ModuleDict({name: nn.Sequential(
            *layers(SHARED_HIDDEN_SIZES[-1], BRANCH_HIDDEN_SIZES),
            nn.Linear(BRANCH_HIDDEN_SIZES[-1], 1)) for name in TARGETS})

    def forward(self, inputs):
        features = self.shared(inputs)
        return torch.cat([self.heads[name](features) for name in TARGETS], dim=1)


def make_model():
    return BranchedMLP()


def build_config(epochs=EPOCHS, device='cpu'):
    return {
        'epochs': epochs, 'batch_size': BATCH_SIZE, 'seed': SEED,
        'learning_rate': LEARNING_RATE, 'weight_decay': WEIGHT_DECAY, 'patience': PATIENCE,
        'architecture_name': 'branched', 'shared_hidden_sizes': list(SHARED_HIDDEN_SIZES),
        'branch_hidden_sizes': list(BRANCH_HIDDEN_SIZES),
        'activation': 'gelu', 'normalization_layer': 'batch', 'dropout_rate': DROPOUT_RATE,
        'loss_weights': dict.fromkeys(TARGETS, 1.0),
        'loss_weight_normalization': 'divide by sum of weights',
        'checkpoint_metric': 'validation_logg_standardized_MSE',
        'checkpoint_selection': 'minimize (sum positive R2 floor violations, logg MSE)',
        'min_validation_r2': MIN_VALIDATION_R2.copy(),
        'scheduler': {'name': 'ReduceLROnPlateau', **SCHEDULER},
        'architecture': {'type': 'branched_mlp', 'shared': [4000, *SHARED_HIDDEN_SIZES],
                         'heads': {name: [SHARED_HIDDEN_SIZES[-1], *BRANCH_HIDDEN_SIZES, 1] for name in TARGETS},
                         'hidden_block': ['Linear', 'BatchNorm1d', 'GELU', 'Dropout'],
                         'output_activation': 'linear', 'output_order': TARGETS},
        'device': str(device), 'cpu_threads': CPU_THREADS, 'torch_version': str(torch.__version__),
        'normalization': 'per-spectrum median only',
        'input_standardization': {'enabled': False, 'fit_split': 'train', 'ddof': 0,
                                 'min_std': 1e-6, 'near_constant_scale': 1.0},
    }


def load_data():
    """Use the existing median-normalized spectra, saved split, and target scalers."""
    X = np.load(DATA / 'X_mlp.npy', mmap_mode='r')
    y = np.load(DATA / 'y_mlp.npy')
    with np.load(DATA / 'mlp_splits.npz') as saved:
        splits = {name: saved[name] for name in ['train', 'validation', 'test']}
    with np.load(DATA / 'mlp_scalers.npz') as saved:
        mean, scale = saved['y_mean'], saved['y_scale']
        if saved['target_names'].tolist() != TARGETS:
            raise ValueError('Unexpected target order')
    if X.shape != (len(y), 4000) or y.shape != (len(y), 3):
        raise ValueError('Unexpected prepared array shapes')
    np.testing.assert_array_equal(np.sort(np.concatenate(list(splits.values()))), np.arange(len(y)))
    if not np.isfinite(y).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('Invalid targets or target scales')
    loaders = {}
    for name, ids in splits.items():
        inputs = np.asarray(X[ids], dtype=np.float32)
        if not np.isfinite(inputs).all():
            raise ValueError('Nonfinite prepared spectra')
        targets = ((y[ids] - mean) / scale).astype(np.float32)
        loaders[name] = DataLoader(
            TensorDataset(torch.from_numpy(inputs), torch.from_numpy(targets)),
            batch_size=BATCH_SIZE, shuffle=name == 'train',
            drop_last=name == 'train' and len(ids) % BATCH_SIZE == 1,
            num_workers=0, pin_memory=torch.cuda.is_available())
    return loaders, y, splits, mean, scale


def evaluate(model, loader, device):
    model.eval()
    predictions, targets = [], []
    with torch.inference_mode():
        for X_batch, y_batch in loader:
            predictions.append(model(X_batch.to(device)).cpu().numpy())
            targets.append(y_batch.numpy())
    predictions, targets = np.concatenate(predictions), np.concatenate(targets)
    return float(np.mean((predictions - targets) ** 2)), predictions


def quality_rows(actual, predicted):
    rows = []
    for index, (name, unit) in enumerate(zip(TARGETS, UNITS)):
        error = predicted[:, index] - actual[:, index]
        total = np.sum((actual[:, index] - actual[:, index].mean()) ** 2)
        rows.append(dict(method='MLP', target=name, unit=unit,
                         MAE=float(np.mean(np.abs(error))), RMSE=float(np.sqrt(np.mean(error ** 2))),
                         R2=float(1 - np.sum(error ** 2) / total) if total else float('nan'),
                         bias=float(np.mean(error))))
    return rows


def save_test_results(model, loader, device, targets, row_ids, mean, scale, output, writer=None, epoch=0):
    _, predictions = evaluate(model, loader, device)
    predictions = predictions * scale + mean
    actual = targets[row_ids].astype(np.float64)
    rows = quality_rows(actual, predictions)
    with (output / 'test_metrics.csv').open('w', newline='') as handle:
        table = csv.DictWriter(handle, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    np.savez(output / 'test_predictions.npz', row_ids=row_ids, actual=actual, predicted=predictions)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for index, (axis, row) in enumerate(zip(axes, rows)):
        print(f'{row["target"]}: MAE={row["MAE"]:.4f}, RMSE={row["RMSE"]:.4f}, R2={row["R2"]:.6f}', flush=True)
        if writer is not None:
            for metric in ['MAE', 'RMSE', 'R2']:
                writer.add_scalar(f'test_{metric}/{row["target"]}', row[metric], epoch)
        axis.scatter(actual[:, index], predictions[:, index], s=3, alpha=0.2)
        limits = [min(actual[:, index].min(), predictions[:, index].min()),
                  max(actual[:, index].max(), predictions[:, index].max())]
        axis.plot(limits, limits, 'k--', lw=1)
        axis.set(xlabel=f'Actual {row["target"]} ({row["unit"]})', ylabel='Predicted',
                 title=f'MAE={row["MAE"]:.3f}, R²={row["R2"]:.3f}')
    fig.savefig(output / 'test_predictions.png', dpi=160)
    plt.close(fig)
    return rows


def train(epochs=EPOCHS, requested_device='cpu', run_dir=None):
    """Train once with the selected settings, then test the validation-selected checkpoint."""
    if epochs < 1:
        raise ValueError('epochs must be positive')
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(CPU_THREADS)
    if requested_device == 'auto':
        requested_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested_device not in ['cpu', 'cuda']:
        raise ValueError('Device must be cpu, cuda, or auto')
    if requested_device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use --device cpu')
    device = torch.device(requested_device)
    loaders, y, splits, mean, scale = load_data()
    run = (Path(run_dir) if run_dir is not None else
           LOCALROOT / 'runs' / datetime.now().strftime('mlp_%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True, exist_ok=False)
    print('Device:', device, '\nRun directory:', run, flush=True)
    model = make_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **SCHEDULER)
    config = build_config(epochs, device)
    (run / 'config.json').write_text(json.dumps(config, indent=2))
    np.savez(run / 'split_ids.npz', **splits)
    x_mean, x_scale = np.zeros(4000), np.ones(4000)
    history, best_key, best_epoch, waiting = [], (float('inf'), float('inf')), 0, 0
    stop_reason = 'max_epochs'
    with SummaryWriter(str(run / 'tensorboard'), flush_secs=5) as writer:
        writer.add_text('configuration', json.dumps(config, indent=2))
        for epoch in range(1, epochs + 1):
            model.train()
            epoch_lr = optimizer.param_groups[0]['lr']
            loss_sum, samples_seen = 0., 0
            for inputs, targets in loaders['train']:
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = ((model(inputs) - targets).square() * (1 / 3)).sum(dim=1).mean()
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(inputs)
                samples_seen += len(inputs)
            train_loss = loss_sum / samples_seen
            validation_loss, predictions = evaluate(model, loaders['validation'], device)
            if not np.isfinite(validation_loss):
                raise ValueError('Nonfinite validation loss')
            rows = quality_rows(y[splits['validation']].astype(np.float64), predictions * scale + mean)
            # Match the search's physical-target precision and logg-only scheduler.
            standardized_actual = (y[splits['validation']].astype(np.float64) - mean) / scale
            logg_mse = float(np.mean((predictions - standardized_actual) ** 2, axis=0)[2])
            metrics = {row['target']: row for row in rows}
            violation = sum(max(0., floor - metrics[target]['R2'])
                            for target, floor in MIN_VALIDATION_R2.items())
            selection_key = (violation, logg_mse)
            scheduler.step(logg_mse)
            history.append(dict(epoch=epoch, train_weighted_MSE=train_loss,
                validation_MSE=validation_loss, validation_logg_MSE=logg_mse,
                constraint_violation=violation, learning_rate=epoch_lr,
                next_learning_rate=optimizer.param_groups[0]['lr'],
                **{f'validation_{metric}_{row["target"]}': row[metric]
                   for row in rows for metric in ['MAE', 'RMSE', 'R2']}))
            with (run / 'history.csv').open('a', newline='') as handle:
                table = csv.DictWriter(handle, fieldnames=list(history[-1]))
                if epoch == 1:
                    table.writeheader()
                table.writerow(history[-1])
            writer.add_scalar('loss/train_weighted_standardized_MSE', train_loss, epoch)
            writer.add_scalar('loss/validation_standardized_MSE', validation_loss, epoch)
            writer.add_scalar('learning_rate', epoch_lr, epoch)
            for row in rows:
                for metric in ['MAE', 'RMSE', 'R2']:
                    writer.add_scalar(f'validation_{metric}/{row["target"]}', row[metric], epoch)
            print(f'Epoch {epoch:3}: train={train_loss:.5f}, validation={validation_loss:.5f}, lr={epoch_lr:.6g}', flush=True)
            if selection_key < best_key:
                best_key, best_epoch, waiting = selection_key, epoch, 0
                torch.save(dict(model_state=model.state_dict(), epoch=epoch,
                    x_mean=torch.tensor(x_mean), x_scale=torch.tensor(x_scale),
                    y_mean=torch.tensor(mean), y_scale=torch.tensor(scale),
                    target_names=TARGETS, config=config), run / 'best_model.pt')
            else:
                waiting += 1
            writer.flush()
            if waiting >= PATIENCE:
                stop_reason = 'early_stopping'
                break
        checkpoint = torch.load(run / 'best_model.pt', map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state'])
        save_test_results(model, loaders['test'], device, y, splits['test'], mean, scale, run, writer, best_epoch)
    fig, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    axis.plot([r['epoch'] for r in history], [r['train_weighted_MSE'] for r in history], label='Train')
    axis.plot([r['epoch'] for r in history], [r['validation_MSE'] for r in history], label='Validation')
    axis.set(xlabel='Epoch', ylabel='Standardized MSE', title=f'Best validation epoch: {best_epoch}')
    axis.legend()
    fig.savefig(run / 'learning_curve.png', dpi=160)
    plt.close(fig)
    result = dict(run_dir=str(run.resolve()), best_validation_logg_MSE=best_key[1], constraint_violation=best_key[0], best_epoch=best_epoch,
                  epochs_completed=len(history), stop_reason=stop_reason, validation_metrics=history[best_epoch - 1])
    (run / 'result.json').write_text(json.dumps(result, indent=2))
    return result


def test_checkpoint(checkpoint_path, output, requested_device='cpu'):
    """Evaluate a checkpoint from this selected model without retraining."""
    torch.set_num_threads(CPU_THREADS)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    # Reject other model configurations rather than silently changing the model.
    expected = build_config()
    for key in ['architecture_name', 'shared_hidden_sizes', 'branch_hidden_sizes', 'activation', 'normalization_layer', 'dropout_rate',
                'input_standardization', 'loss_weights']:
        if checkpoint['config'][key] != expected[key]:
            raise ValueError(f'Checkpoint does not match the selected model: {key}')
    device = torch.device('cuda' if requested_device == 'auto' and torch.cuda.is_available()
                          else 'cpu' if requested_device == 'auto' else requested_device)
    model = make_model().to(device)
    model.load_state_dict(checkpoint['model_state'])
    with np.load(Path(checkpoint_path).parent / 'split_ids.npz') as saved:
        row_ids = saved['test']
    inputs = np.load(DATA / 'X_mlp.npy', mmap_mode='r')[row_ids].astype(np.float32)
    targets = np.load(DATA / 'y_mlp.npy')
    mean, scale = checkpoint['y_mean'].numpy(), checkpoint['y_scale'].numpy()
    loader = DataLoader(TensorDataset(torch.from_numpy(inputs),
        torch.from_numpy(((targets[row_ids] - mean) / scale).astype(np.float32))),
        batch_size=BATCH_SIZE, shuffle=False)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    return save_test_results(model, loader, device, targets, row_ids, mean, scale, output)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='cpu')
    parser.add_argument('--output', help='new directory for training results')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    train(args.epochs, args.device, args.output)


if __name__ == '__main__':
    main()
