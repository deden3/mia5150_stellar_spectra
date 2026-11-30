"""Evaluate frozen models on common clean and cumulatively contaminated stellar test sets.

Example:
    python StellarStability/mae_stability.py --checkpoint-dir runs/mlp_20261017_155835_434951
    python StellarStability/mae_stability.py --checkpoint-file path/to/best_model.pt
"""

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import webbrowser
try:
    import tkinter as tk
except ImportError:
    tk = None
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Proposal_Code.mlp import TARGETS, SELECTED_RUN, quality_rows as mlp_quality_rows

sys.path.insert(0, str(ROOT / 'StellarTransformer'))


REFERENCE_RUN = SELECTED_RUN
DATA = ROOT / 'Data' / 'stellar_data'
OUT = ROOT / 'StellarStability'
TRANSFORMER_RUN = ROOT / 'transformer_runs' / 'tfr_streg_3cls_3heads_p50_alr_20261024_131603_371438'
LLM_RUN = ROOT / 'Frozen LLM' / 'runs_llm' / 'qwen15b_frozen_p80_plateau_local'
SEED = 42


def load_test_set(data_dir, split_file):
    """Load raw prepared spectra and physical targets in one fixed row order.

    Model adapters reuse these arrays and row IDs. Contamination is applied
    to a copy before model-specific preprocessing, preserving target alignment.
    """
    X = np.load(data_dir / 'X_mlp.npy', mmap_mode='r')
    y = np.load(data_dir / 'y_mlp.npy', mmap_mode='r')
    with np.load(split_file) as saved:
        ids = saved['test'].copy()
        splits = [saved[name] for name in ['train', 'validation', 'test']]
    if X.shape != (len(y), 4000) or y.shape != (len(X), 3):
        raise ValueError('Expected aligned spectra (N, 4000) and targets (N, 3).')
    if any(rows.ndim != 1 or rows.dtype.kind not in 'iu' for rows in splits):
        raise ValueError('Split IDs must be one-dimensional integer arrays.')
    np.testing.assert_array_equal(
        np.sort(np.concatenate(splits)), np.arange(len(y)),
        err_msg='Saved splits must partition the dataset without overlap.',
    )
    if len(ids) < 2:
        raise ValueError('At least two test rows are required for R2.')
    X_test = np.array(X[ids], dtype=np.float32, copy=True)
    actual = np.array(y[ids], dtype=np.float64, copy=True)
    if not np.isfinite(X_test).all() or not np.isfinite(actual).all():
        raise ValueError('Nonfinite test values; no rows have been excluded.')
    print(f'Test spectra: {X_test.shape}, {X_test.dtype}; targets: {actual.shape}')
    print(f'Retained {len(ids)} test rows; excluded 0; contamination: none')
    return X_test, actual, ids


def quality_rows(actual, predicted, method):
    return [dict(row, method=method) for row in mlp_quality_rows(actual, predicted)]


def checkpoint_mlp(config):
    """Reconstruct saved MLP layouts for comparison, including historical models."""
    if 'parameters' in config or 'shared_hidden_sizes' in config:
        parameters = config.get('parameters') or dict(
            shared_sizes=config['shared_hidden_sizes'], branch_sizes=config['branch_hidden_sizes'],
            dropout=config['dropout_rate'])
        def layers(start, sizes):
            blocks = []
            for size in sizes:
                blocks.extend([torch.nn.Linear(start, size), torch.nn.BatchNorm1d(size),
                               torch.nn.GELU(), torch.nn.Dropout(parameters['dropout'])])
                start = size
            return blocks
        shared, branch = parameters['shared_sizes'], parameters['branch_sizes']
        class DepthCheckpoint(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.shared = torch.nn.Sequential(*layers(4000, shared))
                self.heads = torch.nn.ModuleDict({name: torch.nn.Sequential(
                    *layers(shared[-1], branch),
                    torch.nn.Linear(branch[-1] if branch else shared[-1], 1)) for name in TARGETS})

            def forward(self, inputs):
                features = self.shared(inputs)
                return torch.cat([self.heads[name](features) for name in TARGETS], dim=1)
        return DepthCheckpoint()
    layout = config.get('architecture')
    architecture = config.get('architecture_name',
                              'branched' if isinstance(layout, dict) else 'shared')
    if isinstance(layout, str):
        architecture = layout
    sizes = config.get('hidden_sizes')
    if sizes is None:
        sizes = (layout[1:-1] if isinstance(layout, list) else
                 [*layout['shared'][1:], layout['heads'][TARGETS[0]][-2]]
                 if isinstance(layout, dict) else [512, 256, 128])
    activation = {'relu': torch.nn.ReLU, 'gelu': torch.nn.GELU, 'silu': torch.nn.SiLU}[
        config.get('activation', 'relu')]
    normalization = {'batch': torch.nn.BatchNorm1d, 'layer': torch.nn.LayerNorm}[
        config.get('normalization_layer', 'batch')]
    def block(inputs, outputs):
        return [torch.nn.Linear(inputs, outputs), normalization(outputs), activation(),
                torch.nn.Dropout(config.get('dropout_rate', 0.1))]
    first, second, third = sizes
    if architecture == 'shared':
        return torch.nn.Sequential(*block(4000, first), *block(first, second),
                                   *block(second, third), torch.nn.Linear(third, 3))
    if architecture != 'branched':
        raise ValueError(f'Unsupported saved MLP architecture: {architecture}')
    class BranchedCheckpoint(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = torch.nn.Sequential(*block(4000, first), *block(first, second))
            self.heads = torch.nn.ModuleDict({name: torch.nn.Sequential(
                *block(second, third), torch.nn.Linear(third, 1)) for name in TARGETS})

        def forward(self, inputs):
            features = self.shared(inputs)
            return torch.cat([self.heads[name](features) for name in TARGETS], dim=1)
    return BranchedCheckpoint()


def load_frozen_mlp(checkpoint_file, device):
    """Restore the training architecture and saved scalers without fitting."""
    checkpoint = torch.load(checkpoint_file, map_location='cpu', weights_only=True)
    if checkpoint.get('target_names', checkpoint['config'].get('target_names')) != TARGETS:
        raise ValueError('Checkpoint target order must be Teff, FeH, logg.')
    config = checkpoint['config']
    model = checkpoint_mlp(config)
    model.load_state_dict(checkpoint['model_state'], strict=True)
    model.requires_grad_(False)
    model.to(device).eval()
    scalers = {}
    for name, shape in [('x_mean', (4000,)), ('x_scale', (4000,)),
                        ('y_mean', (3,)), ('y_scale', (3,))]:
        if name not in checkpoint and name.startswith('x_') and 'parameters' in config:
            # Depth search consumes the prepared median-normalized flux directly.
            values = np.zeros(shape, dtype=np.float32) if name == 'x_mean' else np.ones(shape, dtype=np.float32)
        else:
            values = checkpoint[name].cpu().numpy()
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f'Invalid checkpoint scaler: {name}')
        if name.endswith('scale') and np.any(values <= 0):
            raise ValueError(f'Nonpositive checkpoint scaler: {name}')
        scalers[name] = values
    return model, scalers, config


def predict_mlp(model, scalers, config, X_test, batch_size, device):
    """Return physical-unit predictions without modifying shared test inputs."""
    inputs = X_test.copy()
    if config.get('input_standardization', {}).get('enabled', False):
        inputs = ((X_test - scalers['x_mean']) / scalers['x_scale']).astype(np.float32)
    if not np.isfinite(inputs).all():
        raise ValueError('Nonfinite model inputs after saved preprocessing.')
    loader = DataLoader(
        TensorDataset(torch.from_numpy(inputs)), batch_size=batch_size,
        shuffle=False, num_workers=0,
    )
    predictions = []
    with torch.inference_mode():
        for (batch,) in loader:
            predictions.append(model(batch.to(device)).cpu().numpy())
    standardized = np.concatenate(predictions)
    predicted = standardized * scalers['y_scale'] + scalers['y_mean']
    if predicted.shape != (len(X_test), 3) or not np.isfinite(predicted).all():
        raise ValueError('Expected finite predictions shaped (N_test, 3).')
    return predicted



def load_frozen_transformer(checkpoint_file, device, row_ids):
    """Require the STR checkpoint to use exactly the common ordered test split."""
    from train_stellar_streg import load_supervised_model
    model, checkpoint = load_supervised_model(checkpoint_file, device)
    np.testing.assert_array_equal(
        checkpoint['split_ids']['test'].cpu().numpy(), row_ids,
        err_msg='Transformer test split differs from the common evaluation split.',
    )
    model.requires_grad_(False)
    model.eval()
    mean = checkpoint['y_mean'].cpu().numpy()
    scale = checkpoint['y_scale'].cpu().numpy()
    if (mean.shape != (3,) or scale.shape != (3,)
            or not np.isfinite(mean).all() or not np.isfinite(scale).all()
            or np.any(scale <= 0)):
        raise ValueError('Invalid Transformer target scaler.')
    return model, mean, scale


def predict_transformer(model, mean, scale, X_test, batch_size, device):
    """Use STR training-time evaluation precision and saved target scaling."""
    from train_spectrum_autoencoder import autocast_context
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(X_test), batch_size):
            inputs = torch.from_numpy(X_test[start:start + batch_size].copy()).to(device)
            with autocast_context(device):
                standardized = model(inputs)
            predictions.append(standardized.float().cpu().numpy())
    predicted = np.concatenate(predictions) * scale + mean
    if predicted.shape != (len(X_test), 3) or not np.isfinite(predicted).all():
        raise ValueError('Invalid Transformer predictions.')
    return predicted


def load_frozen_llm(checkpoint_file, backbone_path, device, row_ids, actual):
    """Restore local trained adapters and the cached pretrained backbone only."""
    sys.path.insert(0, str(ROOT / 'Frozen LLM'))
    from huggingface_hub import snapshot_download
    # The adaptive-LR config also accepts older cosine checkpoints. Scheduler
    # fields describe training only; model construction and weights are unchanged.
    from llm.train_alr import Config, build_model

    # Local project checkpoints contain NumPy scaler arrays serialized with pickle.
    checkpoint = torch.load(checkpoint_file, map_location='cpu', weights_only=False)
    config = Config(**checkpoint['config'])
    data_dir = ROOT / 'Frozen LLM'
    if (data_dir / 'mlp_splits.npz').exists() and (data_dir / 'y_mlp.npy').exists():
        with np.load(data_dir / 'mlp_splits.npz') as saved:
            np.testing.assert_array_equal(saved['test'], row_ids)
        llm_actual = np.load(data_dir / 'y_mlp.npy', mmap_mode='r')[row_ids]
        np.testing.assert_array_equal(llm_actual.astype(np.float64), actual)
    saved_predictions = checkpoint_file.parent / 'test_predictions.npz'
    if saved_predictions.exists():
        with np.load(saved_predictions) as saved:
            np.testing.assert_array_equal(saved['ids'], row_ids)
            np.testing.assert_array_equal(saved['y_true'].astype(np.float64), actual)
    elif not (data_dir / 'mlp_splits.npz').exists() or not (data_dir / 'y_mlp.npy').exists():
        raise ValueError('LLM alignment requires saved predictions or its original split and targets.')
    config.model_name = str(backbone_path) if backbone_path else snapshot_download(
        config.model_name, local_files_only=True,
    )
    config.gradient_checkpointing = False
    model = build_model(config, device)
    expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if set(checkpoint['trainable']) != expected:
        raise ValueError('LLM checkpoint does not contain exactly the expected trained parameters.')
    restored = model.load_state_dict(checkpoint['trainable'], strict=False)
    if restored.unexpected_keys or any(not key.startswith('backbone.') for key in restored.missing_keys):
        raise ValueError('Missing LLM spectrum adapter weights.')
    model.requires_grad_(False)
    model.eval()
    mean = np.asarray(checkpoint['y_mean'], dtype=np.float32)
    scale = np.asarray(checkpoint['y_scale'], dtype=np.float32)
    if (mean.shape != (3,) or scale.shape != (3,) or np.any(scale <= 0)
            or not np.isfinite(mean).all() or not np.isfinite(scale).all()):
        raise ValueError('Invalid LLM target scaling.')
    return model, mean, scale


def predict_llm(model, mean, scale, X_test, batch_size, device):
    """Match llm.train.predict: fp16 inputs and autocast on CUDA, no masking."""
    predictions = []
    dtype = torch.float16 if device.type == 'cuda' else torch.float32
    with torch.inference_mode():
        for start in range(0, len(X_test), batch_size):
            inputs = torch.from_numpy(X_test[start:start + batch_size].copy()).to(device, dtype)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                standardized = model(inputs)
            predictions.append(standardized.float().cpu().numpy())
    predicted = np.concatenate(predictions) * scale + mean
    if predicted.shape != (len(X_test), 3) or not np.isfinite(predicted).all():
        raise ValueError('Invalid frozen LLM predictions.')
    return predicted


def timed_prediction(predict, inputs, device):
    """Synchronize CUDA so timings include completed GPU work and transfers."""
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    start = perf_counter()
    predicted = predict(inputs)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    return predicted, elapsed


def make_block_steps(n_flux, c_block_size, rng):
    """Assign cumulative block masks shared by every spectrum.

    Pick random valid block starts, remove occupied indices and invalidate
    starts up to block_size - 1 positions before them to prevent overlap.
    When no full block fits, use the largest remaining clean run that fits.
    """
    if c_block_size < 1 or c_block_size > n_flux:
        raise ValueError('Block size must be between 1 and the spectrum length.')
    clean = np.ones(n_flux, dtype=bool)
    step_for_bin = np.zeros(n_flux, dtype=np.int16)
    for step in range(1, 101):
        needed = round(step * n_flux / 100) - np.count_nonzero(~clean)
        while needed:
            width = min(c_block_size, needed)
            while width > 1:
                valid = np.flatnonzero(np.convolve(clean.astype(int), np.ones(width, int), 'valid') == width)
                if len(valid):
                    break
                width -= 1
            if width == 1:
                valid = np.flatnonzero(clean)
            start = int(rng.choice(valid))
            clean[start:start + width] = False
            step_for_bin[start:start + width] = step
            needed -= width
    return step_for_bin


def make_contamination_plan(X_test, c_block_size=5, seed=SEED):
    """Dmitri's shared blocks and per-wavelength mean +/- 3–10 sigma outliers."""
    rng = np.random.default_rng(seed)
    step_for_bin = make_block_steps(X_test.shape[1], c_block_size, rng)
    mean = X_test.mean(axis=0, dtype=np.float64)
    sigma = X_test.std(axis=0, dtype=np.float64)
    if np.any(sigma == 0):
        raise ValueError('Zero-variance wavelength bins cannot have sigma-based outliers.')
    # Float64 values keep the sampled offset strictly above 3 and below 10 sigma.
    magnitudes = rng.uniform(3.00001, 9.99999, size=X_test.shape)
    signs = rng.choice(np.array([-1.0, 1.0]), size=X_test.shape)
    outliers = (mean + signs * magnitudes * sigma).astype(np.float32)
    offsets = np.abs((outliers.astype(np.float64) - mean) / sigma)
    if np.any(offsets <= 3) or np.any(offsets > 10):
        raise ValueError('Outlier precision does not preserve the requested sigma bounds.')
    return step_for_bin, outliers, mean, sigma


def contaminate_test_set(contaminated, step, step_for_bin, outliers):
    """Add only this step's new outliers in place; retain all earlier changes."""
    c_idx = np.flatnonzero(step_for_bin == step)
    contaminated[:, c_idx] = outliers[:, c_idx]
    return c_idx


def run_contamination(X_test, actual, row_ids, predictors, output,
                      c_block_size=5, seed=SEED, device=torch.device('cpu')):
    """Evaluate all named physical-unit predictors on identical inputs per step.

    predictors maps model names to callables accepting the prepared spectra.
    Add the other two model adapters to this mapping to produce their plots.
    Ratios are per target, each relative to that model's clean baseline.
    """
    step_for_bin, outliers, mean, sigma = make_contamination_plan(
        X_test, c_block_size, seed,
    )
    np.savez_compressed(
        output / 'contamination_plan.npz', row_ids=row_ids,
        step_for_bin=step_for_bin, outliers=outliers, mean=mean, sigma=sigma,
        seed=seed, c_block_size=c_block_size,
    )
    contaminated = X_test.copy()
    baseline = {}
    results = []
    average_results = []
    timings = []
    for step in range(101):
        if step:
            contaminate_test_set(contaminated, step, step_for_bin, outliers)
        # Prevent adapters from changing the common data seen by later models.
        contaminated.setflags(write=False)
        for name, predict in predictors.items():
            predictions, seconds = timed_prediction(predict, contaminated, device)
            timings.append({'model': name, 'contamination_percent': step,
                            'seconds': seconds, 'spectra': len(actual),
                            'seconds_per_spectrum': seconds / len(actual)})
            print(f'{name} {step}%: {seconds:.2f} s; '
                  f'{1000 * seconds / len(actual):.4f} ms/spectrum', flush=True)
            if predictions.shape != actual.shape or not np.isfinite(predictions).all():
                raise ValueError(f'Invalid predictions from {name}.')
            rows = quality_rows(actual, predictions, name)
            for row in rows:
                key = (name, row['target'])
                if step == 0:
                    baseline[key] = row.copy()
                row['contamination_percent'] = step
                row['contaminated_bins'] = int(np.count_nonzero(step_for_bin <= step)) if step else 0
                for metric in ['MAE', 'RMSE', 'R2']:
                    denominator = baseline[key][metric]
                    row[f'{metric}_ratio'] = row[metric] / denominator if denominator else float('nan')
                results.append(row)
            # Average dimensionless ratios, giving each stellar target equal weight.
            average_row = {'method': name, 'contamination_percent': step}
            for metric in ['MAE', 'RMSE', 'R2']:
                average_row[f'{metric}_ratio'] = float(np.mean([
                    row[f'{metric}_ratio'] for row in rows
                ]))
            average_results.append(average_row)
        contaminated.setflags(write=True)
        if step % 10 == 0:
            print(f'Contamination: {step}% ({round(step * X_test.shape[1] / 100)} bins per spectrum)', flush=True)
        # Save partial results so a long LLM sweep remains inspectable.
        save_rows(output / 'contamination_metrics.csv', results)
        save_rows(output / 'contamination_average_ratios.csv', average_results)
        save_rows(output / 'inference_timings.csv', timings)
    for name in predictors:
        selected = [r for r in timings if r['model'] == name]
        average = sum(r['seconds'] for r in selected) / sum(r['spectra'] for r in selected)
        print(f'{name} average across all test passes: {1000 * average:.4f} ms/spectrum')
    scores = contamination_sweep_scores(results)
    save_rows(output / 'contamination_sweep_scores.csv', scores)
    for row in scores:
        print(f'{row["method"]} {row["metric"]} final sweep score: '
              f'{row["sweep_score"]:.6g}', flush=True)
    return results


def contamination_sweep_scores(rows, end_percent=100, include_targets=False, score_percent=None):
    """Integrate ratios over 0–score_percent, interpolating an unmeasured endpoint."""
    score_end = end_percent if score_percent is None else score_percent
    if not np.isfinite(score_end) or not 0 < score_end <= end_percent:
        raise ValueError('Sweep score endpoint must be positive and within the measured range.')
    scores = []
    for name in dict.fromkeys(row['method'] for row in rows):
        selected = [row for row in rows if row['method'] == name]
        steps = np.array(sorted({float(row['contamination_percent']) for row in selected}))
        if len(steps) < 2 or steps[0] != 0 or steps[-1] != end_percent:
            raise ValueError(f'Sweep scores require the complete 0–{end_percent}% range.')
        targets = [None, *TARGETS] if include_targets else [None]
        for target in targets:
            target_rows = selected if target is None else [
                row for row in selected if row['target'] == target
            ]
            target_steps = {float(row['contamination_percent']) for row in target_rows}
            if target_steps != set(steps):
                raise ValueError(f'Missing sweep levels for {name}, {target}.')
            for metric in ['MAE', 'RMSE', 'R2']:
                averages = np.array([
                    np.mean([float(row[f'{metric}_ratio']) for row in target_rows
                             if float(row['contamination_percent']) == step])
                    for step in steps
                ])
                # Explicit trapezoidal integration also supports older NumPy versions.
                score_steps = np.append(steps[steps < score_end], score_end)
                score_ratios = np.interp(score_steps, steps, averages)
                area = np.sum(np.diff(score_steps) * (score_ratios[:-1] + score_ratios[1:]) / 2)
                score = {'method': name, 'metric': metric,
                         'sweep_score': float(area / score_end)}
                if include_targets:
                    score['target'] = target if target is not None else 'mean'
                scores.append(score)
    return scores


def run_noise_reference(X_test, actual, row_ids, predictors, clean_predictions,
                        output, seed, device):
    """Evaluate independent Gaussian flux as an exploratory noise reference."""
    mean = X_test.mean(axis=0, dtype=np.float64)
    std = X_test.std(axis=0, dtype=np.float64)
    rng = np.random.default_rng(seed)
    noise = rng.normal(mean, std, size=X_test.shape).astype(np.float32)
    if not np.isfinite(noise).all():
        raise ValueError('Nonfinite noise inputs.')
    noise.setflags(write=False)
    np.savez_compressed(output / 'noise_inputs.npz', mean=mean, std=std,
                        inputs=noise, row_ids=row_ids, seed=seed)
    print(f'Noise reference: {noise.shape}; mean flux={X_test.mean():.6g}, '
          f'global flux std={X_test.std():.6g}', flush=True)
    metrics, responses, averages = [], [], []
    saved = {'row_ids': row_ids, 'actual': actual}
    for name, predict in predictors.items():
        predicted, seconds = timed_prediction(predict, noise, device)
        clean = clean_predictions[name]
        clean_rows = quality_rows(actual, clean, name)
        noise_rows = quality_rows(actual, predicted, name)
        saved[name] = predicted
        for j, (row, baseline) in enumerate(zip(noise_rows, clean_rows)):
            for metric in ['MAE', 'RMSE', 'R2']:
                denominator = baseline[metric]
                row[f'clean_{metric}'] = denominator
                row[f'{metric}_ratio'] = row[metric] / denominator if denominator else float('nan')
            metrics.append(row)
            clean_mean = float(clean[:, j].mean())
            noise_mean = float(predicted[:, j].mean())
            clean_std = float(clean[:, j].std())
            noise_std = float(predicted[:, j].std())
            responses.append({
                'method': name, 'target': row['target'], 'unit': row['unit'],
                'clean_prediction_mean': clean_mean, 'noise_prediction_mean': noise_mean,
                'clean_prediction_std': clean_std, 'noise_prediction_std': noise_std,
                'prediction_mean_change': noise_mean - clean_mean,
                'prediction_mean_ratio': noise_mean / clean_mean if clean_mean else float('nan'),
                'prediction_std_ratio': noise_std / clean_std if clean_std else float('nan'),
                'mean_absolute_prediction_change': float(np.abs(predicted[:, j] - clean[:, j]).mean()),
            })
        average = {'method': name, 'seconds': seconds}
        for metric in ['MAE', 'RMSE', 'R2']:
            average[f'{metric}_ratio'] = float(np.mean([
                row[f'{metric}_ratio'] for row in noise_rows
            ]))
        # Physical MAE/RMSE cannot be averaged across kelvin and dex.
        # Clean MAE/RMSE normalization gives comparable, dimensionless averages.
        average['R2'] = float(np.mean([row['R2'] for row in noise_rows]))
        average['clean_R2'] = float(np.mean([row['R2'] for row in clean_rows]))
        averages.append(average)
        print(f'{name} noise reference: mean MAE ratio={average["MAE_ratio"]:.4f}, '
              f'RMSE ratio={average["RMSE_ratio"]:.4f}, '
              f'R2={average["R2"]:.4f}', flush=True)
        save_rows(output / 'noise_metrics.csv', metrics)
        save_rows(output / 'noise_prediction_responses.csv', responses)
        save_rows(output / 'noise_average_metrics.csv', averages)
    np.savez_compressed(output / 'noise_predictions.npz', **saved)


def plot_contamination(rows, model_names, path, show=True,
                       title='Cumulative outlier contamination: metric ratios to clean baselines',
                       end_percent=100, score_percent=None):
    """Plot target ratios and their arithmetic mean for each metric and model."""
    if len(model_names) > 3:
        raise ValueError('The comparison figure supports up to three models.')
    metrics = ['MAE', 'R2']
    fig, axes = plt.subplots(len(metrics), len(model_names),
                             figsize=(5.4 * len(model_names), 8), sharex=True,
                             sharey='row', constrained_layout=True, squeeze=False)
    scores = {(row['method'], row['metric'], row['target']): row['sweep_score']
              for row in contamination_sweep_scores(rows, end_percent, include_targets=True)}
    if score_percent is not None:
        extra_scores = {(row['method'], row['metric'], row['target']): row['sweep_score']
                        for row in contamination_sweep_scores(
                            rows, end_percent, include_targets=True, score_percent=score_percent)}
    for column in range(len(model_names)):
        name = model_names[column] if column < len(model_names) else None
        axes[0, column].set_title(name or f'Model {column + 1} (reserved)')
        for row_index, metric in enumerate(metrics):
            ax = axes[row_index, column]
            ax.axhline(1, color='gray', linewidth=0.8, linestyle='--')
            ax.set_xlim(0, end_percent)
            ax.grid(alpha=0.25)
            if column == 0:
                label = r'$R^2$' if metric == 'R2' else metric
                ax.set_ylabel(f'{label} / clean {label}')
            if row_index == len(metrics) - 1:
                ax.set_xlabel('Contaminated flux bins (%)')
            if name is None:
                ax.text(0.5, 0.5, 'Reserved for another model',
                        transform=ax.transAxes, ha='center', color='gray')
                continue
            for target, color in zip(TARGETS, ['tab:blue', 'tab:orange', 'tab:green']):
                selected = [r for r in rows if r['method'] == name and r['target'] == target]
                ax.plot([float(r['contamination_percent']) for r in selected],
                        [float(r[f'{metric}_ratio']) for r in selected],
                        color=color, label=target)
            model_rows = [r for r in rows if r['method'] == name]
            steps = sorted({float(r['contamination_percent']) for r in model_rows})
            average_ratios = [
                np.mean([float(r[f'{metric}_ratio']) for r in model_rows
                         if float(r['contamination_percent']) == step])
                for step in steps
            ]
            ax.plot(steps, average_ratios, color='black', linewidth=2.2,
                    linestyle='--', label='Arithmetic mean (3 targets)')
            score_lines = [f'Average: {scores[name, metric, "mean"]:.3f}']
            for target in TARGETS:
                score_lines.append(f'{target}: {scores[name, metric, target]:.3f}')
            if score_percent is not None:
                score_lines.extend(['', f'Average {score_percent:g}%: {extra_scores[name, metric, "mean"]:.3f}'])
                for target in TARGETS:
                    score_lines.append(f'{target} {score_percent:g}%: {extra_scores[name, metric, target]:.3f}')
            ax.text(0.97, 0.97, 'Sweep scores\n' + '\n'.join(score_lines),
                    transform=ax.transAxes, ha='right', va='top', fontsize=9,
                    bbox={'facecolor': 'white', 'alpha': 0.8, 'edgecolor': 'none'})
            ax.legend(fontsize=9, loc='lower left' if metric == 'R2' else 'lower right')
    fig.suptitle(title, fontsize=14)
    fig.savefig(path, dpi=180)
    if show:
        if 'agg' == plt.get_backend().lower():
            page = path.with_suffix('.html')
            page.write_text(
                '<!doctype html><title>Contamination comparison</title>'
                '<body style="margin:0;background:white">'
                f'<img src="{path.name}" style="width:100%;height:auto" '
                'alt="MAE and R-squared contamination comparison"></body>', encoding='utf-8',
            )
            webbrowser.open(page.resolve().as_uri())
        else:
            print('Close the graph window to finish.', flush=True)
            plt.show(block=True)
    plt.close(fig)


def save_rows(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir', type=Path, default=REFERENCE_RUN)
    parser.add_argument('--checkpoint-file', type=Path,
                        help='Explicit checkpoint path; overrides --checkpoint-dir.')
    parser.add_argument('--transformer-checkpoint', type=Path,
                        default=TRANSFORMER_RUN / 'best_supervised_transformer_3cls.pt')
    parser.add_argument('--transformer-batch-size', type=int, default=32)
    parser.add_argument('--llm-checkpoint', type=Path, default=LLM_RUN / 'best.pt')
    parser.add_argument('--llm-backbone', type=Path, help='Optional local pretrained backbone directory.')
    parser.add_argument('--llm-batch-size', type=int, default=256)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--split-file', type=Path, default=REFERENCE_RUN / 'split_ids.npz',
                        help='Common saved split for every model, independent of checkpoint choice.')
    parser.add_argument('--output', type=Path, default=OUT,
                        help='Parent directory for results_date_time/contamination_comparison per run.')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--c-block-size', type=int, default=5)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--clean-only', action='store_true')
    parser.add_argument('--noise-reference', action='store_true',
                        help='Also evaluate Gaussian noise using clean per-wavelength mean/std; '
                             'combine with --clean-only to skip the contamination sweep.')
    parser.add_argument('--no-show', action='store_true',
                        help='Save the graph without opening an interactive window.')
    args = parser.parse_args()
    if not args.no_show and not args.clean_only:
        try:
            if tk is None:
                raise RuntimeError('Tk is not installed')
            window = tk.Tk()
            window.withdraw()
            window.destroy()
        except ((RuntimeError, tk.TclError) if tk is not None else RuntimeError):
            print('Tk viewer unavailable; the graph will open in your browser.')
            plt.switch_backend('Agg')
        else:
            plt.switch_backend('TkAgg')
    if args.batch_size < 1 or args.transformer_batch_size < 1 or args.llm_batch_size < 1:
        parser.error('--batch-size must be positive.')
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                          else 'cpu' if args.device == 'auto' else args.device)
    checkpoint_file = args.checkpoint_file or args.checkpoint_dir / 'best_model.pt'

    # Load the common clean test set once, before any model-specific processing.
    X_test, actual, row_ids = load_test_set(args.data_dir, args.split_file)
    model, scalers, config = load_frozen_mlp(checkpoint_file, device)
    print(f'Frozen MLP: {checkpoint_file.resolve()}; device: {device}')
    transformer, target_mean, target_scale = load_frozen_transformer(
        args.transformer_checkpoint, device, row_ids,
    )
    print(f'Frozen STR: {args.transformer_checkpoint.resolve()}; device: {device}', flush=True)
    llm, llm_mean, llm_scale = load_frozen_llm(
        args.llm_checkpoint, args.llm_backbone, device, row_ids, actual,
    )
    print(f'Frozen LLM: {args.llm_checkpoint.resolve()}; device: {device}', flush=True)
    predictors = {
        'MLP': lambda inputs: predict_mlp(model, scalers, config, inputs, args.batch_size, device),
        'STR': lambda inputs: predict_transformer(
            transformer, target_mean, target_scale, inputs, args.transformer_batch_size, device,
        ),
        'Frozen LLM': lambda inputs: predict_llm(
            llm, llm_mean, llm_scale, inputs, args.llm_batch_size, device,
        ),
    }
    run_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    args.output = args.output / f'results_{run_timestamp}' / 'contamination_comparison'
    args.output.mkdir(parents=True, exist_ok=False)
    rows, clean_timings, predictions = [], [], {}
    for name, predict in predictors.items():
        predict(X_test[:2])  # Warm up kernels; exclude this from reported timing.
        predicted, seconds = timed_prediction(predict, X_test, device)
        predictions[name] = predicted
        model_rows = quality_rows(actual, predicted, name)
        rows.extend(model_rows)
        clean_timings.append({'model': name, 'seconds': seconds, 'spectra': len(actual),
                              'seconds_per_spectrum': seconds / len(actual)})
        for row in model_rows:
            print(f'{name} {row["target"]}: MAE={row["MAE"]:.6g} {row["unit"]}, '
                  f'RMSE={row["RMSE"]:.6g}, R2={row["R2"]:.6g}', flush=True)
        print(f'{name} clean inference: {seconds:.2f} s; '
              f'{1000 * seconds / len(actual):.4f} ms/spectrum', flush=True)
        save_rows(args.output / 'test_metrics.csv', rows)
        save_rows(args.output / 'clean_inference_timings.csv', clean_timings)
    np.savez(args.output / 'test_predictions.npz', row_ids=row_ids, actual=actual,
             predicted=predictions['MLP'], predicted_str=predictions['STR'],
             predicted_llm=predictions['Frozen LLM'])
    metadata = {
        'checkpoint_file': str(checkpoint_file.resolve()),
        'checkpoint_sha256': hashlib.sha256(checkpoint_file.read_bytes()).hexdigest(),
        'transformer_checkpoint': str(args.transformer_checkpoint.resolve()),
        'transformer_checkpoint_sha256': hashlib.sha256(args.transformer_checkpoint.read_bytes()).hexdigest(),
        'transformer_batch_size': args.transformer_batch_size,
        'llm_checkpoint': str(args.llm_checkpoint.resolve()),
        'llm_checkpoint_sha256': hashlib.sha256(args.llm_checkpoint.read_bytes()).hexdigest(),
        'llm_batch_size': args.llm_batch_size,
        'timing_scope': 'warm-up excluded; preprocessing, transfers and forward inference included; CUDA synchronized',
        'data_dir': str(args.data_dir.resolve()),
        'split_file': str(args.split_file.resolve()),
        'test_row_ids_sha256': hashlib.sha256(row_ids.astype('<i8').tobytes()).hexdigest(),
        'test_spectra_sha256': hashlib.sha256(X_test.tobytes()).hexdigest(),
        'test_targets_sha256': hashlib.sha256(actual.tobytes()).hexdigest(),
        'test_count': len(row_ids), 'target_names': TARGETS,
        'noise_reference': {
            'enabled': args.noise_reference, 'seed': args.seed,
            'distribution': 'independent Gaussian per sample and wavelength',
            'statistics': 'mean and population std across clean median-normalized test spectra',
            'interpretation': 'exploratory noise reference, not a mathematical upper bound',
            'global_flux_mean': float(X_test.mean(dtype=np.float64)),
            'global_flux_std': float(X_test.std(dtype=np.float64)),
        },
        'contamination': None if args.clean_only else {
            'steps': 100, 'increment_percent': 1, 'c_block_size': args.c_block_size,
            'seed': args.seed, 'statistics': 'per wavelength across clean test spectra',
            'mask': 'shared across spectra; cumulative nonoverlapping bins',
            'outliers': 'mean plus random sign times uniform (3, 10) sigma',
        }, 'device': str(device), 'batch_size': args.batch_size,
    }
    (args.output / 'evaluation_config.json').write_text(
        json.dumps(metadata, indent=2), encoding='utf-8',
    )
    if args.noise_reference:
        run_noise_reference(X_test, actual, row_ids, predictors, predictions,
                            args.output, args.seed, device)
    if not args.clean_only:
        results = run_contamination(
            X_test, actual, row_ids, predictors, args.output, args.c_block_size, args.seed, device,
        )
        plot_contamination(results, list(predictors),
                           args.output / 'contamination_comparison.png',
                           show=not args.no_show)
    print(f'Saved results: {args.output.resolve()}')


if __name__ == '__main__':
    main()
