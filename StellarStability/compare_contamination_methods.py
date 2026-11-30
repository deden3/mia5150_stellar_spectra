"""Compare frozen MLP, Transformer, and LLM predictions under gradual contamination.

Run: python StellarStability/compare_contamination_methods.py --output <new-folder>
Add --experiment fills for 0–30% filling comparisons with random pixels or blocks.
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
FILL_CHOICES = [*FILLS, 'outliers']
METRICS = ['MAE', 'RMSE', 'R2']


def random_steps(row_ids, bin_count, seed=SEED):
    """Assign each bin a starting percentage; earlier masks remain in place."""
    steps = np.empty((len(row_ids), bin_count), dtype=np.uint8)
    percentages = np.ceil((np.arange(bin_count) + 1) * 100 / bin_count).astype(np.uint8)
    for index, row_id in enumerate(row_ids):
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(row_id)]))
        steps[index, rng.permutation(bin_count)] = percentages
    return steps


def make_plan(method, spectra, random_mask_steps, seed=SEED):
    """Return when each bin changes and the value that replaces it."""
    if method == 'block_outliers':
        # Shared five-bin blocks, replaced with outliers 3–10 standard deviations away.
        steps, values, _, _ = stability.make_contamination_plan(spectra, 5, seed)
        return np.broadcast_to(steps, spectra.shape), values
    if method == 'random_masking':
        return random_mask_steps, 0.0
    if method == 'gaussian_replacement':
        # Replace flux, rather than adding noise. Use the same bins as random masking.
        mean = spectra.mean(axis=0, dtype=np.float64)
        std = spectra.std(axis=0, dtype=np.float64)
        values = np.random.default_rng(seed).normal(mean, std, spectra.shape)
        return random_mask_steps, values.astype(np.float32)
    raise ValueError(f'Unknown method: {method}')


def make_fill_plan(spectra, row_ids, pattern, with_outliers=False, seed=SEED):
    """Choose positions independently from replacement values, once per sweep."""
    values = None
    if with_outliers:
        block_steps, values, _, _ = stability.make_contamination_plan(spectra, 5, seed)
    elif pattern == 'blocks':
        block_steps = stability.make_block_steps(spectra.shape[1], 5, np.random.default_rng(seed))
    if pattern == 'random':
        steps = random_steps(row_ids, spectra.shape[1], seed)
    elif pattern == 'blocks':
        steps = np.broadcast_to(block_steps, spectra.shape)
    else:
        raise ValueError(f'Unknown mask pattern: {pattern}')
    return steps, values


def fill_masked(spectra, mask, method, outliers=None):
    """Fill from original spectra; interpolation uses only surviving pixel anchors."""
    filled = spectra.copy()
    if method in ('zero', 'one'):
        filled[mask] = 0.0 if method == 'zero' else 1.0
    elif method == 'outliers':
        if outliers is None or outliers.shape != spectra.shape:
            raise ValueError('Outlier fill requires precomputed values matching spectra.shape')
        filled[mask] = outliers[mask]
    elif method == 'interpolation':
        pixels = np.arange(spectra.shape[1])
        for original, result, missing in zip(spectra, filled, mask):
            good = ~missing
            result[missing] = (np.interp(pixels[missing], pixels[good], original[good],
                                         left=1.0, right=1.0) if good.any() else 1.0)
    else:
        raise ValueError(f'Unknown fill: {method}')
    return filled


def summarize_fills(output, model_names, fills=FILLS, mask_pattern='random', score_percent=None):
    """Save per-target sensitivity summaries and an absolute-MAE overlay."""
    fig, axes = stability.plt.subplots(3, len(model_names), figsize=(5.4 * len(model_names), 10),
                                      sharex=True, sharey='row', squeeze=False,
                                      constrained_layout=True)
    summaries = []
    extra_labels = {}
    for fill in fills:
        with (output / fill / 'metrics.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        if score_percent is not None:
            end_percent = max(float(row['contamination_percent']) for row in rows)
            extra_scores = {(row['method'], row['target']): row['sweep_score']
                            for row in stability.contamination_sweep_scores(
                                rows, end_percent, include_targets=True, score_percent=score_percent)
                            if row['metric'] == 'MAE'}
        for column, model in enumerate(model_names):
            for index, target in enumerate(stability.TARGETS):
                selected = [r for r in rows if r['method'] == model and r['target'] == target]
                levels = np.array([float(r['contamination_percent']) for r in selected])
                ratios = np.array([float(r['MAE_ratio']) for r in selected])
                doubled = levels[ratios >= 2]
                # Explicit trapezoidal integration supports old and new NumPy versions.
                area = np.sum(np.diff(levels) * (ratios[:-1] + ratios[1:]) / 2)
                summaries.append({'fill': fill, 'model': model, 'target': target,
                    'average_MAE_ratio_0_30': float(area / 30),
                    'slope_MAE_ratio_per_percentage_point_0_5': float(np.polyfit(
                        levels[levels <= 5], ratios[levels <= 5], 1)[0]),
                    'first_double_percent': int(doubled[0]) if doubled.size else 'not reached'})
                ax = axes[index, column]
                ax.plot(levels, [float(r['MAE']) for r in selected],
                        label=f'{fill} (score {area / 30:.3f})')
                ax.set_title(model if index == 0 else '')
                if column == 0:
                    ax.set_ylabel(f'{target} MAE ({selected[0]["unit"]})')
                if index == 2:
                    ax.set_xlabel('Masked flux bins (%)')
                ax.grid(alpha=0.25)
                ax.legend()
                if score_percent is not None:
                    extra_labels.setdefault((index, column), []).append(
                        f'{fill}, {target} {score_percent:g}%: {extra_scores[model, target]:.3f}',
                    )
    if score_percent is not None:
        for (index, column), labels in extra_labels.items():
            axes[index, column].text(
                0.97, 0.97, f'Sweep scores (0–{score_percent:g}%)\n' + '\n'.join(labels),
                transform=axes[index, column].transAxes, ha='right', va='top', fontsize=9,
                bbox={'facecolor': 'white', 'alpha': 0.8, 'edgecolor': 'none'},
            )
    fig.suptitle(f'Identical {mask_pattern} masks: absolute MAE by filling method')
    fig.savefig(output / 'absolute_mae_comparison.png', dpi=180)
    stability.plt.close(fig)
    stability.save_rows(output / 'fill_summary.csv', summaries)
    plot_average_fill_comparison(output, model_names, fills, mask_pattern, score_percent)


def plot_average_fill_comparison(output, model_names, fills, mask_pattern, score_percent=None):
    """Overlay filling methods using the mean of three clean-normalized targets."""
    model_names = [name for name in ['MLP', 'Transformer', 'LLM'] if name in model_names]
    metrics = ['MAE', 'R2']
    fig, axes = stability.plt.subplots(
        2, len(model_names), figsize=(5.4 * len(model_names), 8),
        sharex=True, sharey='row', squeeze=False, constrained_layout=True,
    )
    score_labels = {}
    extra_labels = {}
    averages = []
    for fill in fills:
        with (output / fill / 'metrics.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        end_percent = max(float(row['contamination_percent']) for row in rows)
        scores = {(row['method'], row['metric']): row['sweep_score']
                  for row in stability.contamination_sweep_scores(rows, end_percent)}
        if score_percent is not None:
            extra_scores = {(row['method'], row['metric']): row['sweep_score']
                            for row in stability.contamination_sweep_scores(
                                rows, end_percent, score_percent=score_percent)}
        for column, model in enumerate(model_names):
            selected = [row for row in rows if row['method'] == model]
            levels = sorted({float(row['contamination_percent']) for row in selected})
            for row_index, metric in enumerate(metrics):
                ratios = []
                for level in levels:
                    level_rows = [row for row in selected
                                  if float(row['contamination_percent']) == level]
                    if (len(level_rows) != len(stability.TARGETS)
                            or {row['target'] for row in level_rows} != set(stability.TARGETS)):
                        raise ValueError(f'Expected one row per target for {fill}, {model}, {level}%.')
                    ratio = float(np.mean([float(row[f'{metric}_ratio']) for row in level_rows]))
                    ratios.append(ratio)
                    averages.append({'fill': fill, 'model': model, 'metric': metric,
                                     'contamination_percent': level, 'average_ratio': ratio})
                ax = axes[row_index, column]
                ax.plot(levels, ratios, label=fill, linewidth=2)
                ax.set_xlim(0, end_percent)
                score_labels.setdefault((row_index, column), []).append(
                    f'{fill}: {scores[model, metric]:.3f}',
                )
                if score_percent is not None:
                    extra_labels.setdefault((row_index, column), []).append(
                        f'{fill}, Average {score_percent:g}%: {extra_scores[model, metric]:.3f}',
                    )
    for column, model in enumerate(model_names):
        axes[0, column].set_title('STR' if model == 'Transformer' else model)
        for row_index, metric in enumerate(metrics):
            ax = axes[row_index, column]
            ax.axhline(1, color='gray', linewidth=0.8, linestyle='--')
            ax.grid(alpha=0.25)
            if column == 0:
                label = r'$R^2$' if metric == 'R2' else metric
                ax.set_ylabel(f'Mean {label} / clean {label}')
            if row_index == 1:
                ax.set_xlabel('Contaminated flux bins (%)')
            labels = score_labels[row_index, column].copy()
            if score_percent is not None:
                labels.extend(['', *extra_labels[row_index, column]])
            ax.text(0.97, 0.97, 'Sweep scores\n' + '\n'.join(labels),
                    transform=ax.transAxes, ha='right', va='top', fontsize=9,
                    bbox={'facecolor': 'white', 'alpha': 0.8, 'edgecolor': 'none'})
            ax.legend(loc='lower left' if metric == 'R2' else 'lower right')
    fig.suptitle(f'Identical {mask_pattern} masks: mean ratios across Teff, FeH, and logg')
    fig.savefig(output / 'average_ratio_comparison.png', dpi=180)
    stability.save_rows(output / 'average_fill_ratios.csv', averages)

    # Reuse the layout to show the integrated score up to each contamination level.
    sweep_rows = []
    for column, model in enumerate(model_names):
        for row_index, metric in enumerate(metrics):
            ax = axes[row_index, column]
            for line in ax.lines:
                fill = line.get_label()
                if fill not in fills:
                    continue  # Keep the clean-baseline reference line at 1.
                levels = np.asarray(line.get_xdata(), dtype=float)
                ratios = np.asarray(line.get_ydata(), dtype=float)
                areas = np.cumsum(np.diff(levels) * (ratios[:-1] + ratios[1:]) / 2)
                # At 0%, use the clean ratio (the limiting score), avoiding 0/0.
                sweep_scores = np.concatenate(([ratios[0]], areas / levels[1:]))
                line.set_ydata(sweep_scores)
                for level, score in zip(levels, sweep_scores):
                    sweep_rows.append({'fill': fill, 'model': model, 'metric': metric,
                                       'contamination_percent': float(level),
                                       'sweep_score': float(score)})
            ax.relim()
            ax.autoscale_view(scalex=False)
            if column == 0:
                label = r'$R^2$' if metric == 'R2' else metric
                ax.set_ylabel(f'Sweep score of mean {label} / clean {label}')
            if row_index == 1:
                ax.set_xlabel('Sweep endpoint: contamination (%)')
    fig.suptitle(f'Identical {mask_pattern} masks: average-parameter sweep scores from 0% to endpoint')
    fig.savefig(output / 'sweep_score_comparison.png', dpi=180)
    stability.plt.close(fig)
    stability.save_rows(output / 'sweep_score_comparison.csv', sweep_rows)


def load_predictors(row_ids, device, model_names=('MLP', 'Transformer'), actual=None,
                    llm_backbone=None, llm_batch_size=16, llm_checkpoint=None):
    checkpoints = {
        'MLP': stability.SELECTED_RUN / 'best_model.pt',
        'Transformer': stability.TRANSFORMER_RUN / 'best_supervised_transformer_3cls.pt',
        'LLM': llm_checkpoint if llm_checkpoint is not None else stability.LLM_RUN / 'best.pt',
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


def summarize_inference_timings(output, clean_timings, methods):
    """Average actual prediction passes; exclude reused clean predictions at 0%."""
    timings = []
    for method in methods:
        with (output / method / 'timings.csv').open() as handle:
            timings.extend(row for row in csv.DictReader(handle)
                           if float(row['contamination_percent']) > 0)
    summaries = []
    for clean_row in clean_timings:
        name = clean_row['model']
        seconds = [clean_row['seconds']]
        seconds.extend(float(row['seconds']) for row in timings if row['method'] == name)
        average_seconds = float(np.mean(seconds))
        summaries.append({
            'model': name, 'spectra_per_pass': clean_row['spectra'],
            'inference_passes': len(seconds),
            'clean_seconds': clean_row['seconds'],
            'clean_ms_per_spectrum': clean_row['ms_per_spectrum'],
            'total_inference_seconds': float(np.sum(seconds)),
            'average_seconds_per_pass': average_seconds,
            'average_ms_per_spectrum': 1000 * average_seconds / clean_row['spectra'],
        })
    stability.save_rows(output / 'inference_timing_summary.csv', summaries)
    return summaries


def run_method(method, spectra, actual, predictors, clean, baseline, mask_steps, device, output,
               levels=LEVELS, outliers=None, mask_pattern='random', seed=SEED, score_percent=None):
    folder = output / method
    folder.mkdir()
    if method not in FILL_CHOICES:
        steps, values = make_plan(method, spectra, mask_steps, seed)
    corrupted = spectra.copy()
    rows, timings = [], []
    previous = 0

    for level in levels:
        # Change only the new bins; retain all contamination from previous levels.
        if method in FILL_CHOICES:
            corrupted = fill_masked(spectra, mask_steps <= level, method, outliers)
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

    scores = stability.contamination_sweep_scores(rows, levels[-1], include_targets=True)
    stability.save_rows(folder / 'scores.csv', scores)
    if score_percent is not None:
        extra_scores = stability.contamination_sweep_scores(
            rows, levels[-1], include_targets=True, score_percent=score_percent,
        )
        stability.save_rows(folder / 'additional_scores.csv', [
            dict(row, score_end_percent=score_percent) for row in extra_scores
        ])
    stability.plot_contamination(
        rows, list(predictors), folder / 'comparison.png', show=False,
        title=(f'{mask_pattern} masks / {method}' if method in FILL_CHOICES else method)
              + ': degradation relative to clean baseline',
        end_percent=levels[-1],
        score_percent=score_percent,
    )
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New results directory')
    parser.add_argument('--experiment', choices=['contaminations', 'fills'], default='contaminations')
    parser.add_argument('--fills', nargs='+', choices=FILL_CHOICES,
                        help='Fills to compare (default: zero one interpolation; outliers optional)')
    parser.add_argument('--mask-pattern', choices=['random', 'blocks'], default=None,
                        help='With fills: per-star random pixels (default) or shared five-pixel blocks')
    parser.add_argument('--models', nargs='+', choices=['MLP', 'Transformer', 'LLM'],
                        default=['MLP', 'Transformer'])
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--llm-backbone', type=Path, help='Local Qwen backbone directory')
    parser.add_argument('--llm-checkpoint', type=Path, default=stability.LLM_RUN / 'best.pt',
                        help='Trained LLM checkpoint (default: qwen15b_frozen_p80_plateau_local/best.pt)')
    parser.add_argument('--llm-batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=SEED,
                        help='Nonnegative seed for contamination positions and values (default: 42)')
    parser.add_argument('--sweep-score-percent', type=float,
                        help='Add sweep scores over 0–X%% to all plots; X must be within the sweep. '
                             'Unmeasured endpoints are linearly interpolated. Default: no extra scores.')
    args = parser.parse_args()
    if args.seed < 0:
        parser.error('--seed must be nonnegative')
    if args.fills and args.experiment != 'fills':
        parser.error('--fills requires --experiment fills')
    if args.mask_pattern and args.experiment != 'fills':
        parser.error('--mask-pattern requires --experiment fills')
    mask_pattern = args.mask_pattern or 'random'
    output = args.output
    methods = list(dict.fromkeys(args.fills or FILLS)) if args.experiment == 'fills' else METHODS
    args.models = list(dict.fromkeys(args.models))
    levels = list(range(31)) if args.experiment == 'fills' else LEVELS
    if args.sweep_score_percent is not None and (
            not np.isfinite(args.sweep_score_percent)
            or not 0 < args.sweep_score_percent <= levels[-1]):
        parser.error(f'--sweep-score-percent must be greater than 0 and at most {levels[-1]}')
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
                                              args.llm_backbone, args.llm_batch_size, args.llm_checkpoint)
    metadata = {
        'status': 'running', 'seed': args.seed, 'levels': levels, 'methods': methods,
        'additional_sweep_score_percent': args.sweep_score_percent,
        'experiment': args.experiment,
        'masking': 'cumulative; random pixels independent per row ID; five-pixel blocks shared across rows',
        'mask_pattern': mask_pattern if args.experiment == 'fills' else 'per contamination method',
        'shared_block_size': 5,
        'outlier_definition': 'clean per-wavelength mean +/- uniform(3.00001, 9.99999) population std; fixed values',
        'interpolation': 'pixel coordinates; original unmasked anchors; edge fill 1.0',
        'threads': 4, 'device': str(device), 'test_rows': len(row_ids),
        'timing_scope': 'warm-up and contamination generation excluded; preprocessing, transfers '
                        'and forward inference included; CUDA synchronized; average includes '
                        'one clean pass and all nonzero-contamination passes',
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
    clean_timings = []
    for name, predict in predictors.items():
        predict(spectra[:2])  # Warm up inference.
        clean[name], seconds = stability.timed_prediction(predict, spectra, device)
        baseline[name] = stability.quality_rows(actual, clean[name], name)
        clean_timings.append({'model': name, 'spectra': len(spectra), 'seconds': seconds,
                              'ms_per_spectrum': 1000 * seconds / len(spectra)})
        stability.save_rows(output / 'clean_inference_timings.csv', clean_timings)
        print(f'{name} clean baseline: {seconds:.2f}s; {baseline[name]}', flush=True)
        print(f'{name} clean inference: {1000 * seconds / len(spectra):.6f} ms/spectrum',
              flush=True)
    if 'MLP' in baseline:
        with (stability.SELECTED_RUN / 'test_metrics.csv').open() as handle:
            recorded = list(csv.DictReader(handle))
        for measured, expected in zip(baseline['MLP'], recorded):
            for metric in METRICS:
                np.testing.assert_allclose(measured[metric], float(expected[metric]), rtol=1e-5, atol=1e-6)
    stability.save_rows(output / 'clean_metrics.csv', [row for rows in baseline.values() for row in rows])
    np.savez(output / 'clean_predictions.npz', row_ids=row_ids, actual=actual, **clean)

    outliers = None
    if args.experiment == 'fills':
        mask_steps, outliers = make_fill_plan(
            spectra, row_ids, mask_pattern, 'outliers' in methods, seed=args.seed,
        )
    else:
        mask_steps = random_steps(row_ids, spectra.shape[1], seed=args.seed)
    all_scores = []
    for method_index, method in enumerate(methods):
        scores = run_method(method, spectra, actual, predictors, clean, baseline, mask_steps, device,
                            output, levels, outliers, mask_pattern, seed=args.seed,
                            score_percent=args.sweep_score_percent)
        all_scores.extend(dict(row, contamination_method=method) for row in scores)
        stability.save_rows(output / 'all_scores.csv', all_scores)
        timing_summary = summarize_inference_timings(
            output, clean_timings, methods[:method_index + 1],
        )
    if args.experiment == 'fills':
        summarize_fills(output, list(predictors), methods, mask_pattern, args.sweep_score_percent)
    metadata.update(status='completed', elapsed_seconds=time.time() - started)
    write_json(output / 'evaluation_config.json', metadata)
    write_json(output / 'progress.json', {'status': 'completed', 'elapsed_seconds': metadata['elapsed_seconds']})
    for row in timing_summary:
        print(f'{row["model"]} average inference: {row["average_seconds_per_pass"]:.3f} s/pass; '
              f'{row["average_ms_per_spectrum"]:.6f} ms/spectrum '
              f'({row["inference_passes"]} passes)', flush=True)
    print('Completed', output, flush=True)


if __name__ == '__main__':
    main()
