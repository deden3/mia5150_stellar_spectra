"""Prepare MLP inputs and targets. Run with: py dataset_mlp.py"""

import json
from pathlib import Path

import numpy as np
from numpy.lib.recfunctions import structured_to_unstructured
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# Settings: split the combined dataset while preserving class proportions.
DATA = Path(__file__).resolve().parent.parent / 'Data' / 'stellar_data'
TARGETS = ['Teff', 'FeH', 'logg']
N_TRAIN = 35_000
N_VALIDATION = 5_000
SEED = 42
BATCH_SIZE = 1024  # Process spectra in small batches to limit memory use.


def normalize_spectra(spectra):
    """Divide each spectrum by its own median to remove overall brightness."""
    spectra = np.asarray(spectra, dtype=np.float64)
    medians = np.median(spectra, axis=1, keepdims=True)
    if not np.isfinite(spectra).all() or np.any(medians <= 0):
        raise ValueError('Spectra must be finite and have positive median flux.')
    return spectra / medians


def prepare_data():
    # 1. Load the named arrays and select the three actual regression targets.
    # Class is used only for splitting; U and SNR are excluded.
    X_named = np.load(DATA / 'X.npy', mmap_mode='r', max_header_size=200_000)
    y_named = np.load(DATA / 'y.npy', allow_pickle=False)
    if X_named.dtype.names != tuple(f'W{i}' for i in range(4000)):
        raise ValueError('Expected spectral fields W0 through W3999.')
    X = structured_to_unstructured(X_named, copy=False)
    y = structured_to_unstructured(y_named[TARGETS]).astype(np.float32)
    if X.shape != (len(y), 4000) or not np.isfinite(y).all() or np.isclose(y, -9999).any():
        raise ValueError('Check X/y alignment and target values.')
    if len(y) <= N_TRAIN + N_VALIDATION:
        raise ValueError('Not enough rows for the requested split and a test set.')

    # 2. Shuffle indices within a stratified split, using Class only for sampling.
    # Each subset keeps approximately the full dataset's class proportions.
    # Class is NOT an input or regression target. Arrays remain in original order.
    classes = y_named['Class']
    if not np.isin(classes, [1, 2, 3]).all():
        raise ValueError('Expected Class labels 1, 2, and 3 for stratification.')
    indices = np.arange(len(y))
    train_ids, remaining_ids = train_test_split(
        indices, train_size=N_TRAIN, stratify=classes, random_state=SEED,
    )
    validation_ids, test_ids = train_test_split(
        remaining_ids, train_size=N_VALIDATION,
        stratify=classes[remaining_ids], random_state=SEED,
    )
    for name, ids in [('full', indices), ('train', train_ids),
                      ('validation', validation_ids), ('test', test_ids)]:
        counts = [int(np.sum(classes[ids] == label)) for label in [1, 2, 3]]
        percentages = [round(100 * count / len(ids), 2) for count in counts]
        print(f'{name}: class counts={counts}, percentages={percentages}')

    # 3. Per-bin standardization is disabled. Use per-spectrum medians only.
    # x_scaler = StandardScaler()
    # for start in range(0, N_TRAIN, BATCH_SIZE):
    #     batch_ids = train_ids[start:start + BATCH_SIZE]
    #     x_scaler.partial_fit(normalize_spectra(X[batch_ids]))

    # Save target scaling for later training, but keep y_mlp in actual units.
    # Later: y_scaled = (y - y_mean) / y_scale; invert this for predictions.
    y_scaler = StandardScaler().fit(y[train_ids].astype(np.float64))

    # 4. Divide each spectrum by its own median; do not standardize columns.
    # Running this script replaces the previous prepared files with this split.
    X_mlp = np.lib.format.open_memmap(
        DATA / 'X_mlp.npy', mode='w+', dtype=np.float32, shape=X.shape,
    )
    for start in range(0, len(X), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(X))
        normalized = normalize_spectra(X[start:stop])
        # normalized = x_scaler.transform(normalized)  # Per-bin scaling disabled.
        X_mlp[start:stop] = normalized.astype(np.float32)
    X_mlp.flush()
    del X_mlp

    # 5. Save targets, split indices, and scaling values for future training.
    np.save(DATA / 'y_mlp.npy', y, allow_pickle=False)
    np.savez(DATA / 'mlp_splits.npz',
             train=train_ids, validation=validation_ids, test=test_ids)
    np.savez(DATA / 'mlp_scalers.npz',
             # x_mean=x_scaler.mean_, x_scale=x_scaler.scale_,
             y_mean=y_scaler.mean_, y_scale=y_scaler.scale_, target_names=TARGETS)

    # Also save raw paired subsets using the same split, before any scaling.
    # Read targets from the source to preserve precision before float32 conversion.
    y_original = structured_to_unstructured(y_named[TARGETS])
    np.savez(DATA / 'X_splits.npz',
             train=X[train_ids], validation=X[validation_ids], test=X[test_ids])
    np.savez(DATA / 'y_splits.npz',
             train=y_original[train_ids], validation=y_original[validation_ids],
             test=y_original[test_ids])

    # A short record prevents confusion with the previous split.
    counts = {'train': len(train_ids), 'validation': len(validation_ids), 'test': len(test_ids)}
    metadata = {
        'seed': SEED, 'split_counts': counts, 'split_method': 'two-stage Class-stratified random split',
        'row_order': 'unchanged; use mlp_splits.npz',
        'target_names': TARGETS, 'target_units': ['K', 'dex', 'dex'],
        'normalization': 'per-spectrum median only; per-bin standardization disabled',
        'target_storage': 'actual values; target scaler saved for later training',
        'raw_split_files': ['X_splits.npz', 'y_splits.npz'],
        'raw_split_storage': 'unscaled values; train/validation/test match mlp_splits.npz',
    }
    (DATA / 'mlp_preparation.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Saved X_mlp.npy {X.shape} and y_mlp.npy {y.shape}')
    print('Saved unscaled X_splits.npz and y_splits.npz')
    print('Split counts:', counts)


if __name__ == '__main__':
    prepare_data()
