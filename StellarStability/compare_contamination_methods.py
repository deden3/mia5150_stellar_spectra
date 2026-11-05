"""Compare frozen MLP, Transformer, and LLM predictions under gradual contamination.

Run: python StellarStability/compare_contamination_methods.py --output <new-folder>
Add --experiment fills for the 0–30% random-mask filling comparison.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import mae_stability as stability

SEED = 42
LEVELS = [0, 1, 2, *range(5, 101, 5)]
METHODS = ['block_outliers', 'random_masking', 'gaussian_replacement']
FILLS = ['zero', 'one', 'interpolation']
METRICS = ['MAE', 'RMSE', 'R2']


def random_steps(row_ids, bin_count):
    """Assign each bin a starting percentage; earlier masks remain in place."""
    steps = np.empty((len(row_ids), bin_count), dtype=np.uint8)
    percentages = np.ceil((np.arange(bin_count) + 1) * 100 / bin_count).astype(np.uint8)
    for index, row_id in enumerate(row_ids):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, int(row_id)]))
        steps[index, rng.permutation(bin_count)] = percentages
    return steps


def make_plan(method, spectra, random_mask_steps):
    """Return when each bin changes and the value that replaces it."""
    if method == 'block_outliers':
        # Shared five-bin blocks, replaced with outliers 3–10 standard deviations away.
        steps, values, _, _ = stability.make_contamination_plan(spectra, 5, SEED)
        return np.broadcast_to(steps, spectra.shape), values
    if method == 'random_masking':
        return random_mask_steps, 0.0
    if method == 'gaussian_replacement':
        # Replace flux, rather than adding noise. Use the same bins as random masking.
        mean = spectra.mean(axis=0, dtype=np.float64)
        std = spectra.std(axis=0, dtype=np.float64)
        values = np.random.default_rng(SEED).normal(mean, std, spectra.shape)
        return random_mask_steps, values.astype(np.float32)
    raise ValueError(f'Unknown method: {method}')


def fill_masked(spectra, mask, method):
    """Fill from original spectra; interpolation uses only surviving pixel anchors."""
    filled = spectra.copy()
    if method in ('zero', 'one'):
        filled[mask] = 0.0 if method == 'zero' else 1.0
    elif method == 'interpolation':
        pixels = np.arange(spectra.shape[1])
        for original, result, missing in zip(spectra, filled, mask):
            good = ~missing
            result[missing] = (np.interp(pixels[missing], pixels[good], original[good],
                                         left=1.0, right=1.0) if good.any() else 1.0)
    else:
        raise ValueError(f'Unknown fill: {method}')
    return filled


def summarize_fills(output, model_names, fills=FILLS):
    """Save per-target sensitivity summaries and an absolute-MAE overlay."""
    fig, axes = stability.plt.subplots(3, len(model_names), figsize=(5.4 * len(model_names), 10),
                                      sharex=True, sharey='row', squeeze=False,
                                      constrained_layout=True)
    summaries = []
    for fill in fills:
        with (output / fill / 'metrics.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        for column, model in enumerate(model_names):
            for index, target in enumerate(stability.TARGETS):
                selected = [r for r in rows if r['method'] == model and r['target'] == target]
                levels = np.array([float(r['contamination_percent']) for r in selected])
                ratios = np.array([float(r['MAE_ratio']) for r in selected])
                doubled = levels[ratios >= 2]
                summaries.append({'fill': fill, 'model': model, 'target': target,
                    'average_MAE_ratio_0_30': float(np.trapz(ratios, levels) / 30),
                    'slope_MAE_ratio_per_percentage_point_0_5': float(np.polyfit(
                        levels[levels <= 5], ratios[levels <= 5], 1)[0]),
                    'first_double_percent': int(doubled[0]) if doubled.size else 'not reached'})
                ax = axes[index, column]
                ax.plot(levels, [float(r['MAE']) for r in selected], label=fill)
                ax.set_title(model if index == 0 else '')
                if column == 0:
                    ax.set_ylabel(f'{target} MAE ({selected[0]["unit"]})')
                if index == 2:
                    ax.set_xlabel('Masked flux bins (%)')
                ax.grid(alpha=0.25)
                ax.legend()
    fig.suptitle('Identical random masks: absolute MAE by filling method')
    fig.savefig(output / 'absolute_mae_comparison.png', dpi=180)
    stability.plt.close(fig)
    stability.save_rows(output / 'fill_summary.csv', summaries)


def load_predictors(row_ids, device, model_names=('MLP', 'Transformer'), actual=None,
                    llm_backbone=None, llm_batch_size=16):
    checkpoints = {
        'MLP': stability.SELECTED_RUN / 'best_model.pt',
        'Transformer': stability.TRANSFORMER_RUN / 'best_supervised_transformer_3cls.pt',
        'LLM': stability.LLM_RUN / 'best.pt',
    }
    if 'MLP' in model_names:
        mlp, scalers, config = stability.load_frozen_mlp(checkpoints['MLP'], device)
    if 'Transformer' in model_names:
        transformer, mean, scale = stability.load_frozen_transformer(
            checkpoints['Transformer'], device, row_ids,
        )
    if 'LLM' in model_names:
        llm, llm_mean, llm_scale = stability.load_frozen_llm(
            checkpoints['LLM'], llm_backbone, device, row_ids, actual,
        )

    def predict_mlp(spectra):
        return stability.predict_mlp(mlp, scalers, config, spectra, 128, device)

    def predict_transformer(spectra):
        return stability.predict_transformer(transformer, mean, scale, spectra, 32, device)

    def predict_llm(spectra):
        return stability.predict_llm(llm, llm_mean, llm_scale, spectra, llm_batch_size, device)

    predictors = {'MLP': predict_mlp, 'Transformer': predict_transformer, 'LLM': predict_llm}
    return ({name: predictors[name] for name in model_names},
            {name: checkpoints[name] for name in model_names})


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def run_method(method, spectra, actual, predictors, clean, baseline, mask_steps, device, output,
               levels=LEVELS):
    folder = output / method
    folder.mkdir()
    if method not in FILLS:
        steps, values = make_plan(method, spectra, mask_steps)
    corrupted = spectra.copy()
    rows, timings = [], []
    previous = 0

    for level in levels:
        # Change only the new bins; retain all contamination from previous levels.
        if method in FILLS:
            corrupted = fill_masked(spectra, mask_steps <= level, method)
        else:
            selected = (steps > previous) & (steps <= level)
            corrupted[selected] = values[selected] if isinstance(values, np.ndarray) else values
        corrupted.setflags(write=False)  # Both models must see identical inputs.

        for name, predict in predictors.items():
            if level == 0:
                predicted, seconds = clean[name], 0.0
            else:
                predicted, seconds = stability.timed_prediction(predict, corrupted, device)
            current = stability.quality_rows(actual, predicted, name)
            for row, clean_row in zip(current, baseline[name]):
                row['contamination_percent'] = level
                row['contaminated_bins'] = round(level * spectra.shape[1] / 100)
                for metric in METRICS:
                    row[f'{metric}_ratio'] = row[metric] / clean_row[metric]
            rows.extend(current)
            timings.append({'method': name, 'contamination_percent': level, 'seconds': seconds})
            print(f'{method} {level}% {name}: logg R2={current[2]["R2"]:.5f}', flush=True)
            stability.save_rows(folder / 'metrics.csv', rows)
            stability.save_rows(folder / 'timings.csv', timings)
            write_json(output / 'progress.json', {
                'status': 'running', 'method': method, 'level': level, 'model': name,
            })
        corrupted.setflags(write=True)
        previous = level

    scores = stability.contamination_sweep_scores(rows, levels[-1])
    stability.save_rows(folder / 'scores.csv', scores)
    stability.plot_contamination(
        rows, list(predictors), folder / 'comparison.png', show=False,
        title=method.replace('_', ' ').title() + ': degradation relative to clean baseline',
        end_percent=levels[-1],
    )
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New results directory')
    parser.add_argument('--experiment', choices=['contaminations', 'fills'], default='contaminations')
    parser.add_argument('--fills', nargs='+', choices=FILLS,
                        help='Fills to compare with --experiment fills (default: all three)')
    parser.add_argument('--models', nargs='+', choices=['MLP', 'Transformer', 'LLM'],
                        default=['MLP', 'Transformer'])
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--llm-backbone', type=Path, help='Local Qwen backbone directory')
    parser.add_argument('--llm-batch-size', type=int, default=16)
    args = parser.parse_args()
    if args.fills and args.experiment != 'fills':
        parser.error('--fills requires --experiment fills')
    output = args.output
    methods = list(dict.fromkeys(args.fills or FILLS)) if args.experiment == 'fills' else METHODS
    args.models = list(dict.fromkeys(args.models))
    levels = list(range(31)) if args.experiment == 'fills' else LEVELS
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if args.llm_batch_size < 1:
        parser.error('--llm-batch-size must be positive')
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is not available')

    spectra, actual, row_ids = stability.load_test_set(
        stability.DATA, stability.REFERENCE_RUN / 'split_ids.npz',
    )
    predictors, checkpoints = load_predictors(row_ids, device, args.models, actual,
                                              args.llm_backbone, args.llm_batch_size)
    metadata = {
        'status': 'running', 'seed': SEED, 'levels': levels, 'methods': methods,
        'experiment': args.experiment,
        'masking': 'cumulative row-id seeded random order for random masks',
        'interpolation': 'pixel coordinates; original unmasked anchors; edge fill 1.0',
        'threads': 4, 'device': str(device), 'test_rows': len(row_ids),
        'llm_backbone': str(args.llm_backbone) if args.llm_backbone else None,
        'llm_batch_size': args.llm_batch_size,
        'checkpoints': {
            name: {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
            for name, path in checkpoints.items()
        },
        'data_sha256': {
            name: hashlib.sha256(array.tobytes()).hexdigest()
            for name, array in [('row_ids', row_ids), ('spectra', spectra), ('targets', actual)]
        },
    }
    write_json(output / 'evaluation_config.json', metadata)

    # Evaluate clean inputs once, then reuse their predictions at 0% contamination.
    clean, baseline = {}, {}
    for name, predict in predictors.items():
        predict(spectra[:2])  # Warm up inference.
        clean[name], seconds = stability.timed_prediction(predict, spectra, device)
        baseline[name] = stability.quality_rows(actual, clean[name], name)
        print(f'{name} clean baseline: {seconds:.2f}s; {baseline[name]}', flush=True)
    if 'MLP' in baseline:
        with (stability.SELECTED_RUN / 'test_metrics.csv').open() as handle:
            recorded = list(csv.DictReader(handle))
        for measured, expected in zip(baseline['MLP'], recorded):
            for metric in METRICS:
                np.testing.assert_allclose(measured[metric], float(expected[metric]), rtol=1e-5, atol=1e-6)
    stability.save_rows(output / 'clean_metrics.csv', [row for rows in baseline.values() for row in rows])
    np.savez(output / 'clean_predictions.npz', row_ids=row_ids, actual=actual, **clean)

    mask_steps = random_steps(row_ids, spectra.shape[1])
    all_scores = []
    for method in methods:
        scores = run_method(method, spectra, actual, predictors, clean, baseline, mask_steps, device,
                            output, levels)
        all_scores.extend(dict(row, contamination_method=method) for row in scores)
        stability.save_rows(output / 'all_scores.csv', all_scores)
    if args.experiment == 'fills':
        summarize_fills(output, list(predictors), methods)
    metadata.update(status='completed', elapsed_seconds=time.time() - started)
    write_json(output / 'evaluation_config.json', metadata)
    write_json(output / 'progress.json', {'status': 'completed', 'elapsed_seconds': metadata['elapsed_seconds']})
    print('Completed', output, flush=True)


if __name__ == '__main__':
    main()
