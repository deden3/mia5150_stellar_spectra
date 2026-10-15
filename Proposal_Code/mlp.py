"""Train the spectral regression MLP and evaluate its best validation checkpoint."""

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


# Training settings. Data preparation is performed separately in dataset_mlp.py.
ROOT = Path(__file__).resolve().parent
# Resolve from this file so launching from another working directory also works.
LOCALROOT = ROOT.parent
DATA = LOCALROOT / 'Data' / 'stellar_data'
TARGETS = ['Teff', 'FeH', 'logg']
UNITS = ['K', 'dex', 'dex']
SEED = 42
BATCH_SIZE = 128
LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.0001
PATIENCE = 15
DROPOUT_RATE = 0.1


class BranchedMLP(nn.Module):
    """Shared spectral features with one nonlinear branch per target."""

    def __init__(self, dropout_rate=DROPOUT_RATE):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(4000, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout_rate),
        )
        self.heads = nn.ModuleDict({name: nn.Sequential(
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(128, 1),
        ) for name in TARGETS})

    def forward(self, inputs):
        features = self.shared(inputs)
        return torch.cat([self.heads[name](features) for name in TARGETS], dim=1)


def make_model(architecture='shared', dropout_rate=DROPOUT_RATE):
    if architecture == 'shared':
        return nn.Sequential(
            nn.Linear(4000, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(128, 3),
        )
    if architecture != 'branched':
        raise ValueError('Unknown architecture')
    return BranchedMLP(dropout_rate)


def fit_input_scaler(X, train_ids, min_std=1e-6):
    """Fit population statistics using training rows only, in bounded chunks."""
    count = 0
    mean = np.zeros(X.shape[1], dtype=np.float64)
    m2 = np.zeros_like(mean)
    for start in range(0, len(train_ids), 1024):
        batch = np.asarray(X[train_ids[start:start + 1024]], dtype=np.float64)
        if not np.isfinite(batch).all():
            raise ValueError('Nonfinite training spectra')
        batch_mean = batch.mean(axis=0)
        delta = batch_mean - mean
        total = count + len(batch)
        m2 += ((batch - batch_mean) ** 2).sum(axis=0) + delta ** 2 * count * len(batch) / total
        mean += delta * len(batch) / total
        count = total
    if count == 0:
        raise ValueError('Empty training split')
    std = np.sqrt(m2 / count)
    # Near-constant bins are centered only, avoiding noise amplification.
    scale = np.where(std < min_std, 1.0, std)
    return mean, scale


def load_data(standardize_inputs=False):
    # Prepared X already has per-spectrum median normalization.
    # y is still in physical units; saved split IDs keep spectra and labels paired.
    X = np.load(DATA / 'X_mlp.npy', mmap_mode='r')
    y = np.load(DATA / 'y_mlp.npy')
    with np.load(DATA / 'mlp_splits.npz') as saved:
        splits = {name: saved[name] for name in ['train', 'validation', 'test']}
    with np.load(DATA / 'mlp_scalers.npz') as saved:
        mean, scale = saved['y_mean'], saved['y_scale']
        if saved['target_names'].tolist() != TARGETS:
            raise ValueError('Unexpected target order')
    if X.shape != (len(y), 4000) or y.shape[1] != 3:
        raise ValueError('Unexpected prepared array shapes')
    np.testing.assert_array_equal(np.sort(np.concatenate(list(splits.values()))), np.arange(len(y)))
    if not np.isfinite(y).all() or np.any(scale <= 0):
        raise ValueError('Invalid targets or target scales')

    x_mean, x_scale = (fit_input_scaler(X, splits['train']) if standardize_inputs
                       else (np.zeros(X.shape[1]), np.ones(X.shape[1])))
    loaders = {}
    # Keep the datasets in CPU memory and send only each mini-batch to the GPU.
    # Standardized targets balance the three numerical scales in the MSE loss.
    for name, ids in splits.items():
        inputs = np.asarray(X[ids], dtype=np.float32)
        if not np.isfinite(inputs).all():
            raise ValueError('Nonfinite prepared spectra')
        if standardize_inputs:
            inputs = ((inputs - x_mean) / x_scale).astype(np.float32)
            if not np.isfinite(inputs).all():
                raise ValueError('Nonfinite standardized spectra')
        targets = ((y[ids] - mean) / scale).astype(np.float32)
        dataset = TensorDataset(torch.from_numpy(inputs), torch.from_numpy(targets))
        loaders[name] = DataLoader(
            dataset, batch_size=BATCH_SIZE, shuffle=name == 'train',
            num_workers=0, pin_memory=torch.cuda.is_available(),
        )
        # Training shuffles each epoch; validation/test retain their saved order.
        # num_workers=0 avoids Windows worker-process overhead. Pinned memory
        # supports transfers to CUDA; it does not place the full dataset on GPU.
    return loaders, y, splits, mean, scale, x_mean, x_scale


def evaluate(model, loader, device):
    # eval() switches layers to evaluation behavior. inference_mode() disables
    # gradient tracking, reducing memory use because no learning happens here.
    # Validation/test never update weights; predictions retain loader row order.
    model.eval()
    predictions, targets = [], []
    with torch.inference_mode():
        for X_batch, y_batch in loader:
            predictions.append(model(X_batch.to(device)).cpu().numpy())
            targets.append(y_batch.numpy())
    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)
    return float(np.mean((predictions - targets) ** 2)), predictions


def quality_rows(actual, predicted, method):
    # Metrics are computed separately in physical units, not standardized units.
    # MAE is average absolute error; RMSE emphasizes large errors; bias shows
    # systematic over/under-prediction. R2 compares error against target variance.
    rows = []
    for j, (name, unit) in enumerate(zip(TARGETS, UNITS)):
        error = predicted[:, j] - actual[:, j]
        total = np.sum((actual[:, j] - actual[:, j].mean()) ** 2)
        rows.append({
            'method': method, 'target': name, 'unit': unit,
            'MAE': float(np.mean(np.abs(error))),
            'RMSE': float(np.sqrt(np.mean(error ** 2))),
            'R2': float(1 - np.sum(error ** 2) / total) if total else float('nan'),
            'bias': float(np.mean(error)),
        })
    return rows


def train(epochs, requested_device, loss_weights=(1.0, 1.0, 1.0), standardize_inputs=False, architecture='shared', dropout_rate=DROPOUT_RATE):
    if not np.isfinite(dropout_rate) or not 0 <= dropout_rate < 1:
        raise ValueError('dropout_rate must be finite and in [0, 1)')
    if len(loss_weights) != len(TARGETS) or not all(np.isfinite(w) and w > 0 for w in loss_weights):
        raise ValueError("loss_weights must contain three finite positive numbers")
    # 1. Seed random initialization/shuffling and select the execution device.
    # A seed improves repeatability; CUDA is not forced into deterministic mode.
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)
    if requested_device == 'auto':
        requested_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested_device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Install CUDA-enabled PyTorch or explicitly use --device cpu.')
    device = torch.device(requested_device)
    print('Device:', torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU', flush=True)
    loaders, y, splits, mean, scale, x_mean, x_scale = load_data(standardize_inputs)
    # Give every run its own directory so weights and plots are not overwritten.
    run = LOCALROOT / 'runs' / datetime.now().strftime('mlp_%Y%m%d_%H%M%S_%f')
    run.mkdir(parents=True)
    print('Run directory:', run, flush=True)
    model = make_model(architecture, dropout_rate).to(device)
    # 2. AdamW adjusts weights from gradients; weight decay discourages large
    # weights. MSE averages squared errors across samples and all three targets.
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    # Reduce the next epoch's rate when validation MSE stops improving.
    scheduler_config = {'mode': 'min', 'factor': 0.5, 'patience': 5,
                        'threshold': 0.0, 'min_lr': 0.00001}
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **scheduler_config)
    # Normalize by the weight sum so equal weights reproduce ordinary MSE.
    target_weights = torch.tensor(loss_weights, dtype=torch.float32, device=device)
    target_weights = target_weights / target_weights.sum()
    config = {'epochs': epochs, 'batch_size': BATCH_SIZE, 'seed': SEED,
              'learning_rate': LEARNING_RATE, 'weight_decay': WEIGHT_DECAY, 'patience': PATIENCE,
              'dropout_rate': dropout_rate,
              'loss_weights': dict(zip(TARGETS, map(float, loss_weights))),
              'loss_weight_normalization': 'divide by sum of weights',
              'checkpoint_metric': 'validation_unweighted_standardized_MSE',
              'scheduler': {'name': 'ReduceLROnPlateau', **scheduler_config},
              'architecture': [4000, 512, 256, 128, 3] if architecture == 'shared' else {'type': 'branched_mlp', 'shared': [4000, 512, 256],
                               'heads': {name: [256, 128, 1] for name in TARGETS},
                               'hidden_block': ['Linear', 'BatchNorm1d', 'ReLU', 'Dropout'],
                               'output_activation': 'linear', 'output_order': TARGETS}, 'device': str(device),
              'torch_version': str(torch.__version__), 'normalization': ('per-spectrum median + training wavelength standardization'
                                if standardize_inputs else 'per-spectrum median only'),
              'input_standardization': {'enabled': standardize_inputs, 'fit_split': 'train',
                                        'ddof': 0, 'min_std': 1e-6,
                                        'near_constant_scale': 1.0}}
    (run / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    np.savez(run / 'split_ids.npz', **splits)
    np.savez(run / 'input_scaler.npz', mean=x_mean, scale=x_scale)
    history = []
    best_loss, waiting, best_epoch = float('inf'), 0, 0

    with SummaryWriter(str(run / 'tensorboard'), flush_secs=5) as writer:
        # TensorBoard reads these event files while training is running.
        # Launch from the project root: python3 -m tensorboard.main --logdir runs
        writer.add_text('configuration', json.dumps(config, indent=2))
        # Only validation is consulted during training; test is evaluated at the end.
        for epoch in range(1, epochs + 1):
            # 3. One epoch visits every training row once in shuffled batches.
            model.train()
            epoch_lr = optimizer.param_groups[0]['lr']
            loss_sum = 0.0
            for X_batch, y_batch in loaders['train']:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                # Clear old gradients, predict targets, then calculate batch loss.
                optimizer.zero_grad(set_to_none=True)
                squared_errors = (model(X_batch) - y_batch).square()
                loss = (squared_errors * target_weights).sum(dim=1).mean()
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward()
                # backward() computes gradients; step() updates the model weights.
                optimizer.step()
                loss_sum += loss.item() * len(X_batch)
            train_loss = loss_sum / len(splits['train'])
            # Weight losses by batch size because the last batch may be smaller.
            # 4. Check generalization on validation without changing the weights.
            validation_loss, validation_pred = evaluate(model, loaders['validation'], device)
            if not np.isfinite(validation_loss):
                raise ValueError('Nonfinite validation loss')
            writer.add_scalar('loss/train_weighted_standardized_MSE', train_loss, epoch)
            writer.add_scalar('loss/validation_standardized_MSE', validation_loss, epoch)
            actual_validation = y[splits['validation']].astype(np.float64)
            # Undo target scaling for interpretable validation MAE in K/dex/dex.
            rows = quality_rows(actual_validation, validation_pred * scale + mean, 'MLP')
            for row in rows:
                writer.add_scalar(f'validation_MAE/{row["target"]}', row['MAE'], epoch)
                writer.add_scalar(f'validation_R2/{row["target"]}', row['R2'], epoch)
                writer.add_scalar(f'validation_RMSE/{row["target"]}', row['RMSE'], epoch)
            writer.add_scalar('learning_rate', epoch_lr, epoch)
            scheduler.step(validation_loss)
            next_lr = optimizer.param_groups[0]['lr']
            history.append({'epoch': epoch, 'train_weighted_MSE': train_loss,
                            'validation_MSE': validation_loss, 'learning_rate': epoch_lr,
                            'next_learning_rate': next_lr,
                            **{f'validation_{metric}_{row["target"]}': row[metric]
                               for row in rows for metric in ['MAE', 'RMSE', 'R2']}})
            print(f'Epoch {epoch:3}: train={train_loss:.5f}, validation={validation_loss:.5f}, '
                  f'lr={epoch_lr:.6g}', flush=True)
            if next_lr < epoch_lr:
                print(f'Learning rate reduced to {next_lr:.6g} for the next epoch.', flush=True)

            if validation_loss < best_loss:
                # 5. Save only validation improvements, including the target
                # scaler needed to turn future network outputs into actual values.
                best_loss, waiting, best_epoch = validation_loss, 0, epoch
                torch.save({
                    'model_state': model.state_dict(), 'epoch': epoch,
                    'x_mean': torch.tensor(x_mean), 'x_scale': torch.tensor(x_scale),
                    'y_mean': torch.tensor(mean), 'y_scale': torch.tensor(scale),
                    'target_names': TARGETS, 'config': config,
                }, run / 'best_model.pt')
            else:
                waiting += 1
            writer.flush()
            if waiting >= PATIENCE:
                # Stop after PATIENCE consecutive epochs without improvement.
                print('Early stopping: validation has stopped improving.', flush=True)
                break

        # Restore the best validation model, then evaluate the test subset once.
        checkpoint = torch.load(run / 'best_model.pt', map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state'])
        _, standardized_pred = evaluate(model, loaders['test'], device)
        predicted = standardized_pred * scale + mean
        # 6. Final test predictions are in physical units. The test set was not
        # used for choosing the checkpoint or deciding when to stop training.
        actual = y[splits['test']].astype(np.float64)
        rows = quality_rows(actual, predicted, 'MLP')
        rows += quality_rows(actual, np.broadcast_to(mean, actual.shape), 'training_mean_baseline')
        # The baseline predicts the training mean for every star. Save it beside
        # the network metrics so the learned model has a simple reference.
        with (run / 'test_metrics.csv').open('w', newline='') as handle:
            table = csv.DictWriter(handle, fieldnames=list(rows[0]))
            table.writeheader()
            table.writerows(rows)
        np.savez(run / 'test_predictions.npz', row_ids=splits['test'], actual=actual, predicted=predicted)
        for row in rows[:3]:
            print(f'{row["target"]}: MAE={row["MAE"]:.4f} {row["unit"]}, '
                  f'RMSE={row["RMSE"]:.4f}, R2={row["R2"]:.4f}', flush=True)
            for metric in ['MAE', 'RMSE', 'R2']:
                writer.add_scalar(f'test_{metric}/{row["target"]}', row[metric], best_epoch)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
        # 7. Prediction plots: points on the dashed diagonal are exact matches.
        for j, ax in enumerate(axes):
            ax.scatter(actual[:, j], predicted[:, j], s=3, alpha=0.2)
            limits = [min(actual[:, j].min(), predicted[:, j].min()),
                      max(actual[:, j].max(), predicted[:, j].max())]
            ax.plot(limits, limits, 'k--', lw=1)
            ax.set(xlabel=f'Actual {TARGETS[j]} ({UNITS[j]})', ylabel='Predicted',
                   title=f'MAE={rows[j]["MAE"]:.3f}, R²={rows[j]["R2"]:.3f}')
        fig.savefig(run / 'test_predictions.png', dpi=160)
        writer.add_figure('test/predictions', fig, best_epoch)
        plt.close(fig)

    with (run / 'history.csv').open('w', newline='') as handle:
        # Save numerical history and a static curve as alternatives to TensorBoard.
        table = csv.DictWriter(handle, fieldnames=list(history[0]))
        table.writeheader()
        table.writerows(history)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot([r['epoch'] for r in history], [r['train_weighted_MSE'] for r in history], label='Train (weighted)')
    ax.plot([r['epoch'] for r in history], [r['validation_MSE'] for r in history], label='Validation (unweighted)')
    ax.set(xlabel='Epoch', ylabel='Standardized MSE', title=f'Best validation epoch: {best_epoch}')
    ax.legend()
    fig.savefig(run / 'learning_curve.png', dpi=160)
    plt.close(fig)
    print('Results saved to:', run, flush=True)


if __name__ == '__main__':
    # Run: python3 Proposal_Code/mlp.py. Optional: --epochs 50 or --device cpu.
    # The guard prevents training from starting when another script imports this.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--standardize-inputs', action='store_true',
                        help='standardize wavelength bins using training statistics only')
    parser.add_argument('--architecture', choices=['shared', 'branched'], default='shared')
    parser.add_argument('--dropout', type=float, default=DROPOUT_RATE)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--loss-weights', type=float, nargs=3, default=[1.0, 1.0, 1.0],
                        metavar=('TEFF', 'FEH', 'LOGG'),
                        help='positive target loss weights in Teff FeH logg order (default: 1 1 1)')
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto',
                        help='auto selects CUDA when available, otherwise CPU (default: auto)')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    if not all(np.isfinite(w) and w > 0 for w in args.loss_weights):
        parser.error('--loss-weights must be finite and positive')
    if not np.isfinite(args.dropout) or not 0 <= args.dropout < 1:
        parser.error('--dropout must be finite and in [0, 1)')
    train(args.epochs, args.device, args.loss_weights, args.standardize_inputs,
          args.architecture, args.dropout)
