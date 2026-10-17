"""Load named stellar datasets as numerical arrays for exploratory analysis."""

import argparse
import csv
from pathlib import Path

import numpy as np
from numpy.lib.recfunctions import structured_to_unstructured


# Paths and column names
DATA_ROOT = Path(__file__).resolve().parent.parent / 'Data' / 'stellar_data'
X_COLUMNS = [f'W{i}' for i in range(4000)]
Y_COLUMNS = ['Teff', 'FeH', 'logg', 'U', 'SNR', 'Class']
OUT = Path(__file__).resolve().parent / 'dataset_reports' / 'class_comparison'
SEED = 42


# Compare independent cluster counts and assign consistent classes
def classify_and_compare(y_train, y_test, data_root, output_dir=OUT):
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    from scipy.stats import chi2_contingency, ks_2samp
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.preprocessing import StandardScaler

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    values = {'train': y_train[:, :3], 'test': y_test[:, :3]}
    models, scalers, scores, best_counts = {}, {}, [], {}
    for split, data in values.items():
        if not np.isfinite(data).all() or np.isclose(data, -9999).any():
            raise ValueError(f'{split}: invalid Teff/FeH/logg values; review before clustering')
        scaler = StandardScaler().fit(data)
        scaled = scaler.transform(data)
        scalers[split] = scaler
        subset = np.random.default_rng(SEED).choice(len(data), min(3000, len(data)), replace=False)
        split_scores = []
        for k in range(2, 11):
            model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(scaled)
            score = silhouette_score(scaled[subset], model.labels_[subset])
            row = {'split': split, 'k': k, 'silhouette': score}
            split_scores.append(row)
            scores.append(row)
            if k == 3:
                models[split] = model
            print(f'{split}: k={k}, silhouette={score:.4f}', flush=True)
        best_counts[split] = max(split_scores, key=lambda row: row['silhouette'])['k']

    # Use training units to match the independently fitted three-group centers.
    train_model = models['train']
    train_scaler = scalers['train']
    centers = train_scaler.inverse_transform(train_model.cluster_centers_)
    order = np.argsort(centers[:, 0])
    train_ids = np.empty(3, dtype=int)
    train_ids[order] = np.arange(3)
    test_centers = scalers['test'].inverse_transform(models['test'].cluster_centers_)
    distances = cdist(train_model.cluster_centers_, train_scaler.transform(test_centers))
    train_match, test_match = linear_sum_assignment(distances)
    test_ids = np.empty(3, dtype=int)
    test_ids[test_match] = train_ids[train_match]
    matching = []
    for a, b in zip(train_match, test_match):
        matching.append({'Class': int(train_ids[a]), 'test_native_cluster': int(b),
                         'center_distance_train_sd_units': distances[a, b]})

    independent = {
        'train': train_ids[train_model.labels_],
        'test': test_ids[models['test'].labels_],
    }
    # A single trained rule gives Class the same definition in both datasets.
    shared = {
        'train': independent['train'],
        'test': train_ids[train_model.predict(train_scaler.transform(values['test']))],
    }
    agreement = np.mean(shared['test'] == independent['test'])
    ari = adjusted_rand_score(shared['test'], independent['test'])

    summary, tests = [], []
    for mode, assignments in [('independent_matched', independent), ('shared_train_model', shared)]:
        for split, data in values.items():
            for group in range(3):
                members = data[assignments[split] == group]
                row = {'method': mode, 'split': split, 'Class': group,
                       'count': len(members), 'percent': 100 * len(members) / len(data)}
                for j, name in enumerate(Y_COLUMNS[:3]):
                    row[f'{name}_mean'] = np.mean(members[:, j])
                    row[f'{name}_std'] = np.std(members[:, j], ddof=1)
                summary.append(row)

    # Compare within-class distributions under identical class boundaries.
    for group in range(3):
        train = values['train'][shared['train'] == group]
        test = values['test'][shared['test'] == group]
        if min(len(train), len(test)) < 2:
            raise ValueError(f'Class {group}: insufficient samples for statistical comparison')
        for j, name in enumerate(Y_COLUMNS[:3]):
            a, b = train[:, j], test[:, j]
            scale = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
            delta = abs(np.mean(a) - np.mean(b))
            smd = delta / scale if scale else (0.0 if delta == 0 else np.inf)
            statistic, p_value = ks_2samp(a, b, method='asymp')
            tests.append({'Class': group, 'feature': name, 'ks_distance': statistic,
                          'p_value': p_value, 'absolute_smd': smd})

    # Holm correction controls the familywise error across the nine comparisons.
    p_order = np.argsort([row['p_value'] for row in tests])
    previous = 0.0
    for rank, index in enumerate(p_order):
        adjusted = min(1.0, max(previous, (len(tests) - rank) * tests[index]['p_value']))
        tests[index]['holm_p_value'] = adjusted
        tests[index]['reject_equal_distribution_005'] = adjusted < 0.05
        previous = adjusted
    counts = np.array([np.bincount(shared[split], minlength=3) for split in ['train', 'test']])
    chi2, proportion_p, _, _ = chi2_contingency(counts)
    cramers_v = np.sqrt(chi2 / counts.sum())

    for name, rows in [('cluster_selection', scores), ('center_matching', matching),
                       ('class_summary', summary), ('within_class_tests', tests)]:
        with (output_dir / f'{name}.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    # Save classified copies; retain all fields, row order, and original split files.
    for split in ['train', 'test']:
        data = np.load(Path(data_root) / f'y_{split}.npy', allow_pickle=False)
        original = data.copy()
        data['Class'] = shared[split]
        path = output_dir / f'y_{split}_classified.npy'
        np.save(path, data, allow_pickle=False)
        saved = np.load(path, allow_pickle=False)
        for name in Y_COLUMNS[:5]:
            np.testing.assert_array_equal(saved[name], original[name])
        np.testing.assert_array_equal(saved['Class'], shared[split])
        np.save(output_dir / f'{split}_independent_matched_classes.npy', independent[split])
    np.savez(output_dir / 'train_class_rule.npz', mean=train_scaler.mean_,
             scale=train_scaler.scale_, centers_scaled=train_model.cluster_centers_,
             class_ids=train_ids, feature_names=Y_COLUMNS[:3])

    rejected = sum(row['reject_equal_distribution_005'] for row in tests)
    report = (
        f'Best silhouette count (2..10): {best_counts}\n'
        f'Test independent/shared agreement: {agreement:.2%}; ARI={ari:.4f}\n'
        f'Shared-class counts [0, 1, 2]: train={counts[0]}, test={counts[1]}\n'
        f'Class proportion chi-square={chi2:.4f}, p={proportion_p:.6g}, Cramers V={cramers_v:.4f}\n'
        f'Within-class KS comparisons rejecting equality after Holm correction: {rejected}/9\n'
        'Three-group comparisons are exploratory; k=1 is not evaluated by silhouette.\n'
        'Classified copies use the same training-fitted scaler and boundaries in both splits.\n'
        'Matching centers or accepting a null hypothesis does not establish equivalence.\n'
        'Data-dependent tests are exploratory and assume independent rows.\n'
        'Combining files does not remove distribution shifts. Preserve split provenance;\n'
        'do not merge a held-out evaluation set into model training. No combined dataset created.\n'
    )
    (output_dir / 'conclusion.txt').write_text(report, encoding='utf-8')
    print(report, flush=True)


# Add Class to saved label files when missing
def ensure_class_column(data_root=DATA_ROOT):
    for split in ['test', 'train']:
        path = Path(data_root) / f'y_{split}.npy'
        data = np.load(path, allow_pickle=False)
        names = data.dtype.names
        if data.ndim != 1 or names not in (tuple(Y_COLUMNS[:5]), tuple(Y_COLUMNS)):
            raise ValueError(f'{path.name}: expected the five label fields, optionally followed by Class')

        if 'Class' in names:
            print(f'{path.name}: Class already saved as column 6; preserving values.')
        else:
            fields = [(name, data.dtype.fields[name][0]) for name in names]
            fields.append(('Class', np.int32))
            updated = np.zeros(len(data), dtype=fields)
            for name in names:
                updated[name] = data[name]

            # Write a separate file before replacing the original.
            temporary = path.with_suffix('.class.tmp.npy')
            with temporary.open('xb') as handle:
                np.save(handle, updated, allow_pickle=False)
            temporary.replace(path)
            print(f'{path.name}: saved zero-filled Class as column 6.')

        saved = np.load(path, allow_pickle=False)
        if saved.dtype.names != tuple(Y_COLUMNS):
            raise ValueError(f'{path.name}: saved column names do not match')
        for name in names:
            np.testing.assert_array_equal(saved[name], data[name])
        if 'Class' not in names:
            np.testing.assert_array_equal(saved['Class'], 0)
        print(f'  Verified {len(saved)} rows; Class values: {np.unique(saved["Class"])}')


# Read named fields and check the saved schema
def load_columns(path, columns, optional_fields=()):
    """Select named fields and return a two-dimensional numerical array."""
    data = np.load(
        path, mmap_mode='r', allow_pickle=False, max_header_size=200_000,
    )
    names = data.dtype.names
    if data.ndim != 1 or names is None:
        raise ValueError(f'{path.name}: expected a structured array with named fields')

    missing = set(columns) - set(names)
    extra = set(names) - set(columns) - set(optional_fields)
    if missing or extra:
        raise ValueError(
            f'{path.name}: unexpected columns; '
            f'missing={sorted(missing)}, extra={sorted(extra)}'
        )

    values = structured_to_unstructured(data[columns], copy=False)
    if values.ndim != 2 or values.shape[1] != len(columns):
        raise ValueError(f'{path.name}: expected {len(columns)} columns, got {values.shape}')

    print(f'{path.name}: {len(names)} saved fields -> shape={values.shape}, dtype={values.dtype}')
    omitted = [name for name in names if name not in columns]
    if omitted:
        print(f'  Excluded from EDA: {", ".join(omitted)}')
    return values


# Load spectra and all six label columns
def load_data(data_root=DATA_ROOT):
    data_root = Path(data_root)
    X_test = load_columns(data_root / 'X_test.npy', X_COLUMNS)
    X_train = load_columns(data_root / 'X_train.npy', X_COLUMNS)
    y_test = load_columns(data_root / 'y_test.npy', Y_COLUMNS)
    y_train = load_columns(data_root / 'y_train.npy', Y_COLUMNS)

    print('y_test columns:', ', '.join(Y_COLUMNS))
    print('y_train columns:', ', '.join(Y_COLUMNS))

    for split, X, y in [('test', X_test, y_test), ('train', X_train, y_train)]:
        if len(X) != len(y):
            raise ValueError(f'{split}: X has {len(X)} rows but y has {len(y)}')

    print('Validated: X has 4000 columns; y has 6 columns; X/y row counts match.')
    return X_test, X_train, y_test, y_train


# Combine saved arrays in train-then-test order
def combine_datasets(data_root=DATA_ROOT):
    data_root = Path(data_root)
    arrays = {}
    for prefix, columns in [('X', X_COLUMNS), ('y', Y_COLUMNS)]:
        train = np.load(data_root / f'{prefix}_train.npy', mmap_mode='r', max_header_size=200_000)
        test = np.load(data_root / f'{prefix}_test.npy', mmap_mode='r', max_header_size=200_000)
        if train.ndim != 1 or test.ndim != 1 or train.dtype != test.dtype:
            raise ValueError(f'{prefix}: train/test shapes or field types are incompatible')
        if train.dtype.names != tuple(columns):
            raise ValueError(f'{prefix}: unexpected column names or order')
        if (data_root / f'{prefix}.npy').exists():
            raise FileExistsError(f'{prefix}.npy already exists; no files overwritten')
        arrays[prefix] = (train, test)

    for split in range(2):
        if len(arrays['X'][split]) != len(arrays['y'][split]):
            raise ValueError('X/y row counts differ; cannot preserve row alignment')

    for prefix, (train, test) in arrays.items():
        path = data_root / f'{prefix}.npy'
        output = np.lib.format.open_memmap(
            path, mode='w+', dtype=train.dtype,
            shape=(len(train) + len(test),), version=(2, 0),
        )
        offset = 0
        for source in [train, test]:
            for start in range(0, len(source), 1024):
                stop = min(start + 1024, len(source))
                output[offset + start:offset + stop] = source[start:stop]
            offset += len(source)
        output.flush()
        del output

        saved = np.load(path, mmap_mode='r', max_header_size=200_000)
        offset = 0
        for source in [train, test]:
            for start in range(0, len(source), 1024):
                stop = min(start + 1024, len(source))
                # Byte comparison verifies every field, including NaNs and Class.
                if saved[offset + start:offset + stop].tobytes() != source[start:stop].tobytes():
                    raise ValueError(f'{path.name}: saved values do not match source')
            offset += len(source)
        print(f'Saved and verified {path.name}: {len(saved)} rows, {len(saved.dtype.names)} columns')
        print(f'  Train rows: 0..{len(train) - 1}; test rows: {len(train)}..{len(saved) - 1}')
        del saved


# Cluster the combined three-parameter vectors
def cluster_combined(data_root=DATA_ROOT, output_dir=OUT):
    from label_clustering import cluster_labels, write_csv
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    output_dir = Path(output_dir) / 'combined'
    data = load_columns(Path(data_root) / 'y.npy', Y_COLUMNS)
    # Only Teff, FeH, and logg define the joint clustering vector.
    if not np.isfinite(data[:, :3]).all() or np.isclose(data[:, :3], -9999).any():
        raise ValueError('Invalid clustering features; review before clustering')
    cluster_labels(data[:, :3], 'combined', output_dir)

    # Check whether the silhouette ranking persists on additional random samples.
    scaled = StandardScaler().fit_transform(data[:, :3])
    with (output_dir / 'combined_cluster_scores.csv').open(newline='') as handle:
        candidates = list(csv.DictReader(handle))
    candidates = [row for row in candidates if int(row['k']) > 1]
    candidates.sort(key=lambda row: float(row['silhouette']), reverse=True)
    leading_counts = [int(row['k']) for row in candidates[:3]]
    rows = []
    for k in leading_counts:
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(scaled)
        for seed in [7, 21, 99]:
            subset = np.random.default_rng(seed).choice(len(data), min(3000, len(data)), replace=False)
            score = silhouette_score(scaled[subset], model.labels_[subset])
            rows.append({'k': k, 'sample_seed': seed, 'silhouette': score})
            print(f'Combined ranking check: k={k}, sample_seed={seed}, silhouette={score:.4f}', flush=True)
    write_csv(output_dir / 'silhouette_ranking_checks.csv', rows)


# Save three combined-data classes as labels 1, 2, and 3
def assign_combined_classes(data_root=DATA_ROOT):
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    path = Path(data_root) / 'y.npy'
    original = np.load(path, allow_pickle=False)
    if original.ndim != 1 or original.dtype.names != tuple(Y_COLUMNS):
        raise ValueError('y.npy must contain Teff, FeH, logg, U, SNR, Class in order')
    features = structured_to_unstructured(original[['Teff', 'FeH', 'logg']]).astype(np.float64)
    if not np.isfinite(features).all() or np.isclose(features, -9999).any():
        raise ValueError('Invalid Teff/FeH/logg values; review before classification')

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    model = KMeans(n_clusters=3, n_init=10, random_state=SEED).fit(scaled)

    # Match the previous grouping: number centers by increasing mean Teff.
    centers = scaler.inverse_transform(model.cluster_centers_)
    order = np.argsort(centers[:, 0])
    class_ids = np.empty(3, dtype=np.int32)
    class_ids[order] = [1, 2, 3]
    labels = class_ids[model.labels_]
    updated = original.copy()
    updated['Class'] = labels

    # Verify the complete replacement before updating the original file.
    temporary = path.with_suffix('.classified.tmp.npy')
    with temporary.open('xb') as handle:
        np.save(handle, updated, allow_pickle=False)
    saved = np.load(temporary, allow_pickle=False)
    if saved.shape != original.shape or saved.dtype != original.dtype:
        raise ValueError('Classification changed the saved shape or field types')
    for name in Y_COLUMNS[:5]:
        np.testing.assert_array_equal(saved[name], original[name])
    np.testing.assert_array_equal(saved['Class'], labels)
    temporary.replace(path)

    saved = np.load(path, allow_pickle=False)
    np.testing.assert_array_equal(saved['Class'], labels)
    print(f'Updated and verified {path}')
    for label, count in zip(*np.unique(saved['Class'], return_counts=True)):
        print(f'  Class {int(label)}: {count} stars ({count / len(saved):.1%})')


# Run the initial EDA checks
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--combine', action='store_true', help='Save X.npy and y.npy in train-then-test order and exit')
    parser.add_argument('--cluster-combined', action='store_true', help='Cluster Teff/FeH/logg in y.npy and exit')
    parser.add_argument('--assign-classes', action='store_true', help='Save three cluster labels (1, 2, 3) in y.npy Class and exit')
    parser.add_argument('--add-class', action='store_true', help='Save a zero-filled Class field if missing')
    parser.add_argument('--classify', action='store_true', help='Compare clusters and save consistently classified copies')
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()

    if args.assign_classes:
        assign_combined_classes(args.data_root)
        raise SystemExit(0)

    if args.cluster_combined:
        cluster_combined(args.data_root, args.output_dir)
        raise SystemExit(0)

    if args.combine:
        combine_datasets(args.data_root)
        raise SystemExit(0)

    if args.add_class:
        ensure_class_column(args.data_root)
    X_test, X_train, y_test, y_train = load_data(args.data_root)
    if args.classify:
        classify_and_compare(y_train, y_test, args.data_root, args.output_dir)
