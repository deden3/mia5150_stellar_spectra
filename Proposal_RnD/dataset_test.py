"""Load stellar data; run with --check-overlap to check source-data leakage."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np


# Paths and settings
ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT.parent / "Data" / "stellar_data"
OUT = ROOT / "dataset_reports"
LABEL_NAMES = ['Teff', '[Fe/H]', 'log g']
UNITS = ['K', 'dex', 'dex']
PERCENTILES = [0, 1, 5, 25, 50, 75, 95, 99, 100]
QUANTILE_NAMES = ['min', 'p01', 'p05', 'q25', 'median', 'q75', 'p95', 'p99', 'max']


# Load the four arrays
def load_data(data_root=DATA_ROOT):
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    # Memory mapping avoids loading all ~800 MB of source data into RAM.
    X_test = np.load(data_root / "X_raw_resampled_filtered_test.npy", mmap_mode="r")
    X_train = np.load(data_root / "X_raw_resampled_filtered_train.npy", mmap_mode="r")
    y_test_raw = np.load(data_root / "y_raw_loaded_filtered_test.npy", mmap_mode="r")
    y_train_raw = np.load(data_root / "y_raw_loaded_filtered_train.npy", mmap_mode="r")

    for split, X, y in (("train", X_train, y_train_raw), ("test", X_test, y_test_raw)):
        if X.ndim < 2 or y.ndim != 2 or y.shape[1] < 3:
            raise ValueError(
                f"{split}: expected source samples and at least 3 label columns; "
                f"got X={X.shape}, y={y.shape}"
            )
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"{split}: X has {X.shape[0]} rows but y has {y.shape[0]}")
    if X_train.shape[1:] != X_test.shape[1:]:
        raise ValueError("Train and test source samples have different shapes")

    # Each row is one combined label. Preserve the original column order.
    y_train = y_train_raw[:, :3]
    y_test = y_test_raw[:, :3]
    return X_train, X_test, y_train, y_test


# Inspect alignment and optional source overlap
def report_checks(X_train, X_test, y_train, y_test, check_overlap=False):
    for name, array in (("X_train", X_train), ("X_test", X_test),
                        ("y_train", y_train), ("y_test", y_test)):
        print(f"{name}: shape={array.shape}, dtype={array.dtype}")
    print("X/y row counts match in each split.")
    print("Identical train/test sources:", np.array_equal(X_train, X_test))
    print("Identical train/test labels:", np.array_equal(y_train, y_test))

    # Repeated labels across splits are normal. Compare their distributions.
    for split, labels in (("train", y_train), ("test", y_test)):
        classes, counts = np.unique(labels, axis=0, return_counts=True)
        print(f"{split}: {len(classes)} distinct three-column label combinations")
        if len(classes) <= 20:
            for label, count in zip(classes, counts):
                print(f"  {label}: {count} ({count / len(labels):.1%})")

    if check_overlap:
        # Byte-identical samples only; this does not detect near duplicates.
        if X_train.dtype != X_test.dtype:
            raise ValueError("Byte-level overlap checking requires matching X dtypes")

        def fingerprint(row):
            return hashlib.sha256(np.ascontiguousarray(row).tobytes()).digest()

        train_hashes = {fingerprint(row) for row in X_train}
        matches = sum(fingerprint(row) in train_hashes for row in X_test)
        print(f"Test source rows also present in train (byte-identical): {matches}")


# Summarize each component of the combined label
def column_summary(raw, column, split):
    """Return finite values and their descriptive statistics."""
    raw = np.asarray(raw, dtype=np.float64)
    finite = np.isfinite(raw)
    values = raw[finite]
    quantiles = np.full(len(PERCENTILES), np.nan)
    if len(values):
        quantiles = np.percentile(values, PERCENTILES)

    row = {
        'column': column,
        'split': split,
        'total': len(raw),
        'finite': len(values),
        'nonfinite': int((~finite).sum()),
        'unique': len(np.unique(values)),
    }
    row.update(zip(QUANTILE_NAMES, quantiles))
    row['mean'] = np.mean(values) if len(values) else np.nan
    row['std'] = np.std(values, ddof=1) if len(values) > 1 else np.nan
    return values, row


def compare_column(train, test, column):
    """Compare center, spread, and empirical distributions of finite values."""
    train_std = np.std(train, ddof=1)
    test_std = np.std(test, ddof=1)
    scale = np.sqrt((train_std**2 + test_std**2) / 2)
    mean_difference = abs(np.mean(test) - np.mean(train))
    if scale > 0:
        smd = mean_difference / scale
    else:
        smd = 0.0 if mean_difference == 0 else np.inf
    if train_std > 0:
        std_ratio = test_std / train_std
    else:
        std_ratio = 1.0 if test_std == 0 else np.inf

    # Compare empirical CDFs directly, without histogram bin choices.
    grid = np.unique(np.concatenate([train, test]))
    train_cdf = np.searchsorted(np.sort(train), grid, side='right') / len(train)
    test_cdf = np.searchsorted(np.sort(test), grid, side='right') / len(test)
    ks_distance = np.max(np.abs(train_cdf - test_cdf))
    outside = np.mean((test < train.min()) | (test > train.max()))

    # Descriptive screening thresholds, not a statistical proof.
    similar = smd < 0.1 and 0.9 <= std_ratio <= 1.1 and ks_distance < 0.1
    return {
        'column': column,
        'absolute_standardized_mean_difference': smd,
        'test_train_std_ratio': std_ratio,
        'ks_distance': ks_distance,
        'test_fraction_outside_train_range': outside,
        'similar_by_heuristic': similar,
    }


# Compare train and test, then save the reports
def compare_label_distributions(y_train, y_test, output_dir):
    """Describe each numeric label column, excluding nonfinite values explicitly."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    comparisons = []
    for column, (name, unit) in enumerate(zip(LABEL_NAMES, UNITS)):
        samples = []
        print(f'\nColumn {column}: {name} ({unit})')
        for split, labels in (("train", y_train), ("test", y_test)):
            values, row = column_summary(labels[:, column], column, split)
            samples.append(values)
            summaries.append(row)
            fields = []
            for key, value in row.items():
                if key not in ('column', 'split'):
                    fields.append(f'{key}={value:.6g}')
            print(f'  {split}: ' + ', '.join(fields))

        train, test = samples
        if min(len(train), len(test)) < 2:
            print("  Insufficient finite samples for comparison.")
            continue
        comparison = compare_column(train, test, column)
        comparisons.append(comparison)
        smd = comparison['absolute_standardized_mean_difference']
        std_ratio = comparison['test_train_std_ratio']
        ks_distance = comparison['ks_distance']
        outside = comparison['test_fraction_outside_train_range']
        print(
            f'  |SMD|={smd:.4f}, test/train SD={std_ratio:.4f}, '
            f'KS distance={ks_distance:.4f}, test outside train range={outside:.2%}'
        )
        if comparison['similar_by_heuristic']:
            print('  Screening result: similar marginal distributions')
        else:
            print('  Screening result: distribution differences merit review')

    for filename, rows in (("label_summary.csv", summaries), ("label_comparison.csv", comparisons)):
        if rows:
            with (output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    for split, labels in (("train", y_train), ("test", y_test)):
        finite_rows = labels[np.isfinite(labels).all(axis=1)]
        if len(finite_rows) > 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                correlation = np.corrcoef(finite_rows, rowvar=False)
            print(f"\n{split} label Pearson correlations (constant columns give NaN):\n{correlation}")
    print("\nSimilarity heuristic: |SMD| < 0.1, SD ratio within [0.9, 1.1], KS distance < 0.1.")
    print("This compares finite label values only; similar labels do not prove similar X data,")
    print("identical joint distributions, or correct X/y pairing. Review missingness separately.")
    print(f"Distribution reports saved to {output_dir.resolve()}")


# Export named fields to new NPY files
def export_named_arrays(data_root=DATA_ROOT):
    """Save structured arrays with named fields, preserving original values."""
    data_root = Path(data_root)
    jobs = []
    for split in ['test', 'train']:
        X = np.load(data_root / f'X_raw_resampled_filtered_{split}.npy', mmap_mode='r')
        y = np.load(data_root / f'y_raw_loaded_filtered_{split}.npy', mmap_mode='r')
        if X.ndim != 2 or X.shape[1] != 4000:
            raise ValueError(f'{split}: expected X with 4000 columns, got {X.shape}')
        if y.ndim != 2 or y.shape[1] != 5:
            raise ValueError(f'{split}: expected all 5 original y columns, got {y.shape}')
        if len(X) != len(y):
            raise ValueError(f'{split}: X and y row counts differ')

        X_name = f'X_{split}.npy'
        jobs.append((X, data_root / X_name, [f'W{i}' for i in range(4000)], False))
        jobs.append((y, data_root / f'y_{split}.npy', ['Teff', 'FeH', 'logg', 'U', 'SNR'], True))

    # Check every destination before creating any files.
    for source, path, names, add_class in jobs:
        if path.exists():
            raise FileExistsError(f'Output already exists: {path}')

    for source, path, names, add_class in jobs:
        fields = [(name, source.dtype) for name in names]
        if add_class:
            fields.append(('Class', np.int32))
        dtype = np.dtype(fields)
        output = np.lib.format.open_memmap(
            path, mode='w+', dtype=dtype, shape=(len(source),), version=(2, 0),
        )
        for start in range(0, len(source), 1024):
            stop = min(start + 1024, len(source))
            block = source[start:stop]
            if add_class:
                for column, name in enumerate(names):
                    output[name][start:stop] = block[:, column]
                output['Class'][start:stop] = 0
            else:
                output[start:stop] = np.ascontiguousarray(block).view(dtype).reshape(-1)
        output.flush()
        del output

        # The 4000 field names require a larger header limit than NumPy's default.
        saved = np.load(path, mmap_mode='r', allow_pickle=False, max_header_size=200_000)
        if saved.dtype != dtype or saved.shape != (len(source),):
            raise ValueError(f'Unexpected exported schema: {path}')
        for start in range(0, len(source), 1024):
            stop = min(start + 1024, len(source))
            if add_class:
                for column, name in enumerate(names):
                    np.testing.assert_array_equal(saved[name][start:stop], source[start:stop, column])
                np.testing.assert_array_equal(saved['Class'][start:stop], 0)
            else:
                restored = saved[start:stop].view(source.dtype).reshape(-1, len(names))
                np.testing.assert_array_equal(restored, source[start:stop])
        del saved
        print(f'Saved and verified {path.name}: {len(source)} rows, {len(fields)} fields')


# Run the analysis
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--check-overlap", action="store_true")
    parser.add_argument(
        '--cluster', action='store_true',
        help='Cluster the combined y columns 0, 1, 2 separately per split',
    )
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument(
        '--export-named', action='store_true',
        help='Export named X/y NPY files with a zero-filled Class field, then exit',
    )
    args = parser.parse_args()

    if args.export_named:
        export_named_arrays(args.data_root)
        raise SystemExit(0)

    X_train, X_test, y_train, y_test = load_data(args.data_root)
    report_checks(X_train, X_test, y_train, y_test, args.check_overlap)
    compare_label_distributions(y_train, y_test, args.output_dir)
    if args.cluster:
        from label_clustering import cluster_labels
        cluster_labels(y_train, "train", args.output_dir)
        cluster_labels(y_test, "test", args.output_dir)
