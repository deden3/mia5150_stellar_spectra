# Stellar spectra data

This project uses 51,421 SDSS DR12 spectra, each containing 4,000 flux values,
to predict effective temperature (Teff, K), metallicity (FeH, dex), and surface
gravity (logg, dex). MLP, Transformer, and frozen-LLM experiments share the same
prepared spectra, target order, and saved row partitions.

Run the commands below from the repository root using your Python environment.
Install packages as needed with `python -m pip install <package>`. NumPy is
needed for loading and exporting arrays; the later steps identify additional
packages.

If you only need to reproduce saved model evaluations, `git lfs pull` retrieves
the committed prepared data. The following sections explain rebuilding them
from the source arrays. Export and combine commands require their destination
files not to exist; `dataset_mlp.py` replaces the prepared model files.

## 1. Retrieve the source data from Kaggle

Download [SDSS DR12 Spectra with Atmospheric Parameters](https://www.kaggle.com/datasets/brunobarretousp2025/sdss-dr12-spectra-with-atmospheric-parameters)
from the Kaggle website. Sign in if requested, download the dataset archive,
and extract it. Place the following four files directly in
`Data/stellar_data/`, creating the directory if necessary. If the archive
contains subdirectories, copy the files out of them into this directory.

| Original file | Recorded shape | Contents |
| --- | --- | --- |
| `X_raw_resampled_filtered_train.npy` | `(16409, 4000)` | Original training spectra |
| `X_raw_resampled_filtered_test.npy` | `(35012, 4000)` | Original test spectra |
| `y_raw_loaded_filtered_train.npy` | `(16409, 5)` | Aligned original training labels |
| `y_raw_loaded_filtered_test.npy` | `(35012, 5)` | Aligned original test labels |

The recorded arrays use float32. Each X row corresponds to the same y row in
its original split. The project starts from these already resampled and filtered
arrays; it does not recreate the upstream SDSS filtering or resampling.

## 2. Create X.npy and y.npy

### 2.1. Inspect and export named arrays

Install NumPy if it is not already available:

```sh
python -m pip install numpy
```

[dataset_test.py](Proposal_RnD/dataset_test.py) checks source shapes and label
distributions. Its export mode creates structured NumPy arrays with named
fields while preserving the original values and row order:

```sh
python Proposal_RnD/dataset_test.py --data-root Data/stellar_data
python Proposal_RnD/dataset_test.py --data-root Data/stellar_data --export-named
```

| Exported files | Fields |
| --- | --- |
| `X_train.npy`, `X_test.npy` | `W0` through `W3999` |
| `y_train.npy`, `y_test.npy` | `Teff`, `FeH`, `logg`, `U`, `SNR`, `Class` |

`Class` is initially zero. `U` is retained without a confirmed interpretation;
`SNR` is retained as metadata. Neither is a regression target. The spectral
field names identify ordered bins, not a physical wavelength calibration.

### 2.2. Combine the original partitions

[dataset_eda.py](Proposal_RnD/dataset_eda.py) appends the named test arrays after
the named training arrays, without shuffling or normalizing:

```sh
python Proposal_RnD/dataset_eda.py --data-root Data/stellar_data --combine
```

This produces aligned structured arrays:

- `X.npy`: 51,421 records with 4,000 named flux fields.
- `y.npy`: 51,421 records with the six fields above.

Rows `0:16409` originate from the original training partition; rows
`16409:51421` originate from the original test partition. The script checks
compatible fields and row counts, then verifies the saved values in chunks.
Both files load with shape `(51421,)` because they are structured records;
their numerical matrices contain 4,000 and six columns respectively.

### 2.3. Assign the exploratory classes required for stratification

Install scikit-learn for the class assignment. SciPy and Matplotlib are also
used by the optional statistical analyses and plotting commands below:

```sh
python -m pip install scikit-learn scipy matplotlib
```

```sh
python Proposal_RnD/dataset_eda.py --data-root Data/stellar_data --assign-classes
```

The script standardizes the combined `[Teff, FeH, logg]` vectors and fits
K-means with three clusters, seed 42, and `n_init=10`. It numbers the cluster
centers by increasing mean Teff and writes labels 1, 2, and 3 into `y.npy`'s
`Class` field. The five original fields and row alignment are preserved;
`X.npy` is unchanged. Recorded class counts are 5,529, 31,085, and 14,807.

These are joint groups in three-parameter space, not three independently
classified columns or established physical stellar categories. The classes
must be assigned before running `dataset_mlp.py`, which rejects zero labels.

Optional historical analyses compare the original partitions and candidate
cluster counts:

```sh
python Proposal_RnD/dataset_eda.py --data-root Data/stellar_data --classify
python Proposal_RnD/dataset_eda.py --data-root Data/stellar_data --cluster-combined
```

They produce diagnostic reports and figures. The `--classify` command writes
separate classified copies in the report directory; those copies are not the
inputs to `--combine`. The pooled `--assign-classes` step creates the final
labels used below.

## 3. Prepare the shared MLP, Transformer, and LLM datasets

Run the current preparation script:

```sh
python Proposal_Code/dataset_mlp.py
```

[Proposal_Code/dataset_mlp.py](Proposal_Code/dataset_mlp.py) reads and writes
`Data/stellar_data/`. It performs these operations:

1. Convert the named spectral records to a numerical matrix and select targets
   explicitly in the order `[Teff, FeH, logg]`.
2. Split row indices in two stages using `train_test_split`, seed 42, and
   stratification by `Class`: 35,000 training rows, 5,000 validation rows, and
   11,421 test rows. Arrays retain their original row order.
3. Fit a StandardScaler on training targets only and save its means and scales.
4. Divide each spectrum by its own positive median flux and save float32
   inputs. No per-wavelength input standardization is applied.
5. Save physical-unit targets, split indices, scaling values, and preparation
   metadata. No neural network is trained during preparation.

| Output in `Data/stellar_data/` | Shape or contents |
| --- | --- |
| `X_mlp.npy` | `(51421, 4000)`, float32, median-normalized spectra |
| `y_mlp.npy` | `(51421, 3)`, float32, physical-unit targets |
| `mlp_splits.npz` | `train`, `validation`, `test`: indices into both arrays |
| `mlp_scalers.npz` | `y_mean`, `y_scale`, `target_names` |
| `mlp_preparation.json` | Seed, split counts, target order, and normalization details |

`Class` is used only for stratification. `Class`, `U`, and `SNR` are excluded
from model inputs and prediction targets. Invalid targets, nonfinite spectra,
or nonpositive median flux cause preparation to fail rather than silently
dropping rows.

### 3.1. Load the same rows for every model

```python
from pathlib import Path
import numpy as np

DATA = Path('Data') / 'stellar_data'
X = np.load(DATA / 'X_mlp.npy', mmap_mode='r')
y = np.load(DATA / 'y_mlp.npy')
with np.load(DATA / 'mlp_splits.npz') as saved:
    train_ids = saved['train']
    test_ids = saved['test']
with np.load(DATA / 'mlp_scalers.npz') as saved:
    y_mean = saved['y_mean']
    y_scale = saved['y_scale']

X_train = X[train_ids]
y_train_scaled = (y[train_ids] - y_mean) / y_scale
X_test = X[test_ids]
y_test = y[test_ids]  # Physical units for reporting metrics.
# physical_predictions = standardized_predictions * y_scale + y_mean
```

| Model code | How it uses these files |
| --- | --- |
| [MLP](Proposal_Code/mlp.py) | Reads `Data/stellar_data/` by default. |
| [Transformer](StellarTransformer/train_stellar_base.py) | Reads the same directory by default; training/evaluation scripts accept `--data-dir Data/stellar_data`. The autoencoder reconstructs X without using target values. |
| [Frozen LLM](<Frozen LLM/llm/train.py>) | Reads the same four arrays through its `data_dir` setting, exposed as `--data_dir`. When launched from `Frozen LLM/`, point it to `../Data/stellar_data`. |

There is no separate LLM preprocessing requirement: patching spectra into soft
tokens happens inside the model. Reuse the shared directory instead of creating
independent splits or normalizing the spectra again. Older LLM experiments
kept copies of the prepared files under `Frozen LLM/`; those copies must match
the common data if used for a model comparison.

### 3.2. Reproduction boundaries

Preparation replaces the original Kaggle train/test partition with a new
Class-stratified row split. Class definitions were fitted on pooled labels
before that split, and repeated observations of the same star have not been
ruled out across partitions. These historical results therefore do not provide
an untouched, star-independent external evaluation.

Use the committed prepared arrays and split indices when comparing saved
checkpoints. Rebuilding classes or splits with different source versions,
library versions, or row order can change the experiment. The preparation
script does not regenerate `manifest.json`; `python scripts/verify_data.py`
checks against the committed historical manifest rather than creating a new
one.

## 4. Detailed analysis and further reading

Open the HTML reports in a browser. They are historical records, so their
absolute machine paths may differ from the current repository layout; the
commands above use the current paths.

- [Preparation step 1: creating X.npy and y.npy](Proposal_RnD/1_prep_step1.html):
  original-array checks, label distributions, named exports, original-split
  comparisons, merging, pooled cluster selection, and final class assignment.
- [Preparation step 2: model input and target preparation](Proposal_RnD/2_prep_step2.html):
  target meanings, stratified row partitions, median normalization, training-only
  target scaling, saved artifacts, and the preparation decisions.
- [First MLP run](Proposal_RnD/3_first_run.html): how the prepared arrays were
  used for training, initial results, saved outputs, and inference.
- [Preparation notes](Proposal_RnD/mlp_preparation.md) and
  [detailed numerical reports](Proposal_RnD/dataset_reports/label_summary.csv):
  concise workflow notes and source-label statistics. Keep `dataset_reports/`
  alongside the HTML files to preserve their linked figures and tables.
