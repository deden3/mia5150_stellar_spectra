"""Compare frozen pretrained and random encoders using reconstruction and Ridge probes.

Example: python evaluate_spectrum_representation.py
For smoke checkpoints, add --smoke-test and provide the smoke --checkpoint path.
"""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib

# Write evaluation figures without requiring an interactive plotting window.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Reuse the exact model and data helpers from Stage 1 to keep the comparison consistent.
from train_spectrum_autoencoder import (
    RUNS, TARGETS, UNITS, SpectrumEncoder, add_data_arguments, choose_device,
    extract_latents, file_sha256, load_autoencoder, load_prepared_data,
    make_spectrum_loader, plot_reconstructions, prepare_output,
    reconstruction_metrics, regression_rows, save_csv, save_json,
    seed_everything, target_values,
)


# Regularization is selected by validation MSE on standardized stellar targets.
ALPHAS = [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0]


def select_probe(train_features, validation_features, y_train, y_validation, alphas):
    """Fit feature scaling on training rows and use one alpha for all targets."""

    # Ridge penalizes coefficient size, so latent dimensions need comparable scales.
    # Learn those scales on training rows and apply them unchanged to validation.
    scaler = StandardScaler().fit(train_features)
    X_train = scaler.transform(train_features).astype(np.float64)
    X_validation = scaler.transform(validation_features).astype(np.float64)
    best_loss, best_probe, best_alpha = float('inf'), None, None
    search = []
    for alpha in alphas:
        # Larger alpha shrinks coefficients more strongly. Every candidate sees
        # the same training rows and predicts all three standardized targets.
        probe = Ridge(alpha=alpha, solver='svd').fit(X_train, y_train)
        predicted = probe.predict(X_validation)
        loss = float(np.mean((predicted - y_validation) ** 2))
        if not np.isfinite(loss):
            raise ValueError('Ridge validation loss is not finite.')
        search.append({'alpha': alpha, 'validation_standardized_MSE': loss})

        # Validation chooses the penalty; test data never participates in the search.
        if loss < best_loss:
            best_loss, best_probe, best_alpha = loss, probe, alpha
    return scaler, best_probe, best_alpha, search


def metric_row(kind, method, split, target, unit, metric, value):
    # One value per row lets reconstruction, latent diagnostics, and target-wise
    # regression scores share a CSV while retaining their distinct meanings.
    return {
        'kind': kind, 'method': method, 'split': split, 'target': target,
        'unit': unit, 'metric': metric, 'value': value,
    }


def pca_diagnostics(features, seed):
    """Fit PCA only to training embeddings and quantify possible collapse."""

    # Limit components to the available rank, including for tiny smoke datasets.
    # Later test visualizations use these training-fitted directions unchanged.
    train_features = features['train'].astype(np.float64)
    pca = PCA(n_components=min(train_features.shape), svd_solver='full', random_state=seed)
    pca.fit(train_features)

    # Nearly constant dimensions and concentration of variance in a few directions
    # can reveal a representation that uses very little of its 128-value capacity.
    variance = np.var(train_features, axis=0)
    total_variance = float(pca.explained_variance_.sum())
    if total_variance > 0:
        fractions = pca.explained_variance_ / total_variance
        positive = fractions[fractions > 0]

        # Effective rank is the exponential of the variance-distribution entropy:
        # about 1 for one dominant direction, larger for more evenly used directions.
        effective_rank = float(np.exp(-np.sum(positive * np.log(positive))))
    else:
        # Fully identical embeddings contain no sample-to-sample variation.
        fractions = np.zeros_like(pca.explained_variance_)
        effective_rank = 0.0
    diagnostics = {
        'mean_dimension_variance': float(variance.mean()),
        'near_constant_dimensions': int(np.sum(variance < 1e-10)),
        'effective_rank': effective_rank,
        'first_two_explained_variance_fraction': float(fractions[:2].sum()),
    }
    return pca, diagnostics


def plot_pca(pcas, features, actual, path):
    # Each encoder gets its own training-fitted PCA. Color the same test rows by
    # each physical target to inspect associations; this plot alone is not a probe score.
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for row, method in enumerate(['trained', 'random']):
        projected = pcas[method].transform(features[method]['test'].astype(np.float64))
        for j, ax in enumerate(axes[row]):
            scatter = ax.scatter(projected[:, 0], projected[:, 1], c=actual[:, j],
                                 s=5, alpha=0.6, cmap='viridis')
            ax.set(xlabel='Principal component 1', ylabel='Principal component 2',
                   title=f'{method.capitalize()} encoder: test rows')
            fig.colorbar(scatter, ax=ax, label=f'{TARGETS[j]} ({UNITS[j]})')
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_probe_comparison(rows, path):
    # Give each target its own axis because MAE units and numerical scales differ.
    # Only final test scores appear here; smaller bars indicate lower error.
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, target, unit in zip(axes, TARGETS, UNITS):
        selected = [row for row in rows if row['target'] == target and row['split'] == 'test']
        ax.bar([row['method'] for row in selected], [row['MAE'] for row in selected],
               color=['tab:blue', 'tab:orange'])
        ax.set(title=target, ylabel=f'Test MAE ({unit})')
        ax.tick_params(axis='x', labelrotation=15)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate(args):
    # 1. Restore the selected autoencoder and freeze its weights. File hashing
    # identifies the exact source checkpoint and later checks it was left untouched.
    seed_everything(args.seed)
    device = choose_device(args.device)
    data = load_prepared_data(args, include_targets=True)
    model, checkpoint = load_autoencoder(args.checkpoint, device, data, args.smoke_test)
    model.requires_grad_(False)
    checkpoint_hash = file_sha256(args.checkpoint)
    output = prepare_output(args.output)

    # 2. Build the comparison encoder with the same architecture but untrained
    # parameters, including CLS and positional embeddings. By default its seed
    # recreates the encoder initialization used before autoencoder training.
    random_seed = args.random_seed if args.random_seed is not None else checkpoint['run_config']['seed']
    seed_everything(random_seed)
    random_encoder = SpectrumEncoder(checkpoint['model_config']).to(device).eval()
    random_encoder.requires_grad_(False)
    encoders = {'trained': model.encoder, 'random': random_encoder}

    # These loaders preserve saved row order. Constructing a test loader does not
    # read its spectra; iteration over it is deferred until probe selection is done.
    loaders = {
        name: make_spectrum_loader(data, name, args.batch_size, device, args.seed)
        for name in data['splits']
    }

    # Record feature scaling, candidate penalties, checkpoint identity, and seeds
    # so the trained-versus-random comparison can be interpreted and repeated.
    config = {
        'checkpoint': str(args.checkpoint.resolve()), 'checkpoint_sha256': checkpoint_hash,
        'model_config': checkpoint['model_config'], 'seed': args.seed,
        'random_encoder_seed': random_seed, 'batch_size': args.batch_size,
        'smoke_test': args.smoke_test, 'data_paths': data['paths'],
        'data_provenance': data['provenance'], 'target_names': TARGETS,
        'y_mean': data['mean'].tolist(), 'y_scale': data['scale'].tolist(),
        'device': str(device), 'torch_version': str(torch.__version__),
        'feature_scaling': 'StandardScaler fit on training embeddings only, per encoder',
        'selection': 'mean validation MSE across three standardized targets',
        'alphas': args.alphas, 'pca_fit_split': 'train',
        'split_counts': {name: len(ids) for name, ids in data['splits'].items()},
    }
    save_json(output / 'evaluation_config.json', config)

    # 3. Use saved training-only target scaling to balance K and dex in the
    # selection loss. Do not refit it on validation labels or the pooled dataset.
    actual_train = target_values(data, 'train')
    actual_validation = target_values(data, 'validation')
    y_train = (actual_train - data['mean']) / data['scale']
    y_validation = (actual_validation - data['mean']) / data['scale']
    if not np.isfinite(y_train).all() or not np.isfinite(y_validation).all():
        raise ValueError('Saved target scaling produced nonfinite standardized targets.')
    features, probes, pcas, diagnostics, probe_rows = {}, {}, {}, {}, []

    # Fit and select both probes before extracting any test representations.
    for method, encoder in encoders.items():
        features[method] = {}

        # Feature extraction never updates either encoder. Each probe receives
        # the same stellar rows, targets, and candidate regularization values.
        for split in ['train', 'validation']:
            features[method][split] = extract_latents(encoder, loaders[split], device)
            print(f'{method} {split}: {features[method][split].shape}', flush=True)

        # Fit the regression mapping on training features, choosing only its
        # regularization strength from validation performance.
        scaler, probe, alpha, search = select_probe(
            features[method]['train'], features[method]['validation'],
            y_train, y_validation, args.alphas,
        )
        probes[method] = (scaler, probe)
        config[f'{method}_probe'] = {'selected_alpha': alpha, 'validation_search': search}

        # Convert predictions back to K/dex before recording per-target scores.
        standardized_predicted = probe.predict(scaler.transform(features[method]['validation']))
        predicted = standardized_predicted * data['scale'] + data['mean']
        probe_rows += regression_rows(actual_validation, predicted, method, 'validation')

        # PCA and collapse checks examine training embeddings without target labels.
        pcas[method], diagnostics[method] = pca_diagnostics(features[method], args.seed)
        print(f'{method}: selected Ridge alpha={alpha}; '
              f'train latent effective rank={diagnostics[method]["effective_rank"]:.3f}', flush=True)

    # 4. Selection is complete. Evaluate each frozen encoder/probe combination
    # on test rows without refitting feature scalers, penalties, or coefficients.
    actual_test = target_values(data, 'test')
    metrics = []
    for method, encoder in encoders.items():
        features[method]['test'] = extract_latents(encoder, loaders['test'], device)
        scaler, probe = probes[method]
        standardized_predicted = probe.predict(scaler.transform(features[method]['test']))
        predicted = standardized_predicted * data['scale'] + data['mean']
        test_rows = regression_rows(actual_test, predicted, method)
        probe_rows += test_rows
        for row in test_rows:
            print(f'{method} {row["target"]}: MAE={row["MAE"]:.4f} {row["unit"]}, '
                  f'R2={row["R2"]:.4f}', flush=True)

        # Keep representation geometry separate from predictive test performance.
        for metric, value in diagnostics[method].items():
            metrics.append(metric_row('latent', method, 'train', 'all', '', metric, value))

    # Store target-wise scores in physical units; R2 is dimensionless.
    for row in probe_rows:
        for metric in ['MAE', 'RMSE', 'R2']:
            metrics.append(metric_row('probe', row['method'], row['split'], row['target'],
                                      row['unit'] if metric != 'R2' else '', metric, row[metric]))

    # 5. Check reconstruction independently of target prediction. Beating a flux-1
    # baseline establishes more than a trivial reconstruction, but does not by
    # itself establish that stellar information is accessible to a linear probe.
    for split in ['validation', 'test']:
        reconstruction = reconstruction_metrics(model, loaders[split], device)
        for metric in ['MSE', 'MAE']:
            metrics.append(metric_row('reconstruction', 'autoencoder', split, 'flux',
                                      'normalized flux', metric, reconstruction[metric]))
            metrics.append(metric_row('reconstruction', 'constant_flux_1', split, 'flux',
                                      'normalized flux', metric, reconstruction[f'constant_{metric}']))
        print(f'{split} reconstruction MSE={reconstruction["MSE"]:.6g}; '
              f'constant MSE={reconstruction["constant_MSE"]:.6g}', flush=True)

    # 6. Save numerical results alongside plots and the row IDs used to make them.
    config['latent_diagnostics'] = diagnostics
    config['reconstruction_plot_row_ids'] = plot_reconstructions(
        model, data, 'test', device, output / 'reconstruction_comparison.png',
    )
    config['pca_plot_row_ids'] = data['splits']['test'].tolist()
    plot_pca(pcas, features, actual_test, output / 'latent_pca.png')
    plot_probe_comparison(probe_rows, output / 'probe_comparison.png')
    save_csv(output / 'representation_metrics.csv', metrics)

    # Evaluation writes only new reports; verify the source model file is unchanged.
    if file_sha256(args.checkpoint) != checkpoint_hash:
        raise RuntimeError('The pretrained checkpoint changed during evaluation.')
    save_json(output / 'evaluation_config.json', config)
    print('Representation evaluation saved to:', output, flush=True)


def main():
    # Accept an existing autoencoder checkpoint and an adjustable Ridge search
    # without requiring edits to the source or to the pretrained model.
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument('--checkpoint', type=Path,
                        default=RUNS / 'tfr_aenc_20261017_183814_062427' / 'best_autoencoder.pt')
    parser.add_argument('--output', type=Path,
                        help='Output directory; default: transformer_runs/PREFIX_TIMESTAMP. '
                             'Add a numbered suffix if it contains results.')
    parser.add_argument('--prefix', default='stellar_representation',
                        help='Run folder prefix (default: stellar_representation). '
                             'Ignored when --output is specified.')
    parser.add_argument('--random-seed', type=int,
                        help='Defaults to the autoencoder initialization seed.')
    parser.add_argument('--alphas', type=float, nargs='+', default=ALPHAS)
    args = parser.parse_args()

    # Reject invalid settings before expensive encoding; isolate smoke reports.
    if not args.prefix or any(
            not (character.isalnum() or character in '_-') for character in args.prefix):
        parser.error('Prefix must contain only letters, numbers, underscores, or hyphens.')
    if args.batch_size < 1 or any(not np.isfinite(alpha) or alpha <= 0 for alpha in args.alphas):
        parser.error('Batch size and all Ridge alphas must be positive and finite.')
    if args.output is None:
        run_root = RUNS / 'smoke' if args.smoke_test else RUNS
        args.output = run_root / f'{args.prefix}_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'

    # A smaller inference batch preserves the agreed model if GPU memory is tight.
    try:
        evaluate(args)
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError('GPU memory exhausted. Choose a smaller --batch-size '
                           'and a new --output.') from error


if __name__ == '__main__':
    # Importing evaluation helpers must not launch an experiment automatically.
    main()
