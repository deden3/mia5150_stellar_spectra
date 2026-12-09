# Stellar spectra MLP

Predict Teff, FeH, and logg from 4,000 median-normalized spectral bins using
one fixed branched MLP. The selected model is Optuna depth-search trial 45 from
`mlp_depth_20261027_221328`, checkpoint epoch 77. The selected artifacts are
stored separately in `runs/mlp_depth_selected_20261028`.

| Target | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: |
| Teff (K) | 53.334292 | 92.651827 | 0.986606 |
| FeH (dex) | 0.086684 | 0.146294 | 0.947958 |
| logg (dex) | 0.124340 | 0.224437 | **0.862105** |

## Reproduce from GitHub

Install Git LFS and Python 3.11 first. The prepared arrays and split files are
stored through Git LFS; `X_mlp.npy` is approximately 823 MB.

```sh
git lfs install
git clone https://github.com/deden3/mia5150_stellar_spectra.git
cd mia5150_stellar_spectra
git lfs pull --include="Data/stellar_data/*,runs/mlp_depth_selected_20261028/split_ids.npz"
python3.11 -m venv .venv-mlp
.venv-mlp/bin/python -m pip install -r requirements-mlp.txt
.venv-mlp/bin/python scripts/verify_data.py
.venv-mlp/bin/python scripts/verify_selected_mlp.py
```

The last command loads the committed checkpoint and compares its test metrics
with the recorded results. It writes verification output to a temporary directory.
It requires no Optuna installation or search history.

The recorded environment used Intel macOS, PyTorch 2.2.2, and NumPy 1.26.4.
`requirements-mlp-lock.txt` records the original full environment; other platforms
may need platform-specific package builds. Small numerical differences are
possible across hardware and library builds.

## Train the selected model

```sh
.venv-mlp/bin/python Proposal_Code/mlp.py
```

This starts one new CPU training run using the selected settings. The only CLI
options are `--epochs`, `--device`, and `--output`. Use the committed checkpoint
when you need the recorded predictions; retraining produces a new checkpoint.

The network has shared `4000 → 768 → 1024 → 384` layers and a `384 → 256 → 256 → 1` head for
each target. Hidden layers use BatchNorm, GELU, and dropout 0.15886831078700622.
AdamW uses learning rate 0.0018969716240691847 and weight decay
0.00007254659432618137. Batch size is 128, seed is 42, and CPU thread count is 4.
Loss weights are 1:1:1. Training runs up to 200 epochs with early-stopping
patience 20. ReduceLROnPlateau uses factor 0.5, patience 8, threshold 0, and
minimum learning rate 0.000001. The scheduler monitors standardized validation logg MSE. Checkpoints first
minimize the summed positive violations of validation R² floors (Teff
0.9827686796760813; FeH 0.9429638441854021), then minimize logg MSE.
These are the same selection rules used by the winning trial.

Inputs use per-spectrum median normalization only. Targets use the supplied
training-set scalers. Reuse the committed prepared data and split to compare
with the recorded result.

## Selected artifacts

- [Training code](Proposal_Code/mlp.py)
- [Training and inference instructions](Proposal_Code/mlp_run.md)
- [Exact configuration](runs/mlp_depth_selected_20261028/best_config.json)
- [Model checkpoint](runs/mlp_depth_selected_20261028/best_model.pt)
- [Test metrics](runs/mlp_depth_selected_20261028/test_metrics.csv)
- [Provenance and checksums](runs/mlp_depth_selected_20261028/selected_model.json)

The selected model is a single network. Its three heads predict the three
stellar targets together. The inherited row split may contain repeated
observations of a star across splits, and the test set has been inspected during
previous experiments; these scores are not independent external validation.

## Exploratory MLP masking trial

The [October 2 MLP masking trial](Proposal_RnD/mlp_masking_trial/README.md)
records David Eden’s early experiment on random missing bins and contiguous
missing bands using a standalone MLP checkpoint.

## Compare contamination across MLP, Transformer, and LLM

`StellarStability/compare_contamination_methods.py` evaluates the saved checkpoints
without retraining, on the same 11,421 test spectra. Each model receives identical
contaminated inputs. Targets are **Teff (temperature, K), FeH (metallicity, dex),
and logg (surface gravity, dex)**.

After the setup above, install the additional LLM inference dependencies and fetch
its saved test predictions (used to verify test IDs and targets):

```sh
.venv-mlp/bin/python -m pip install -r requirements-stability.txt
git lfs pull --include="Frozen LLM/runs_llm/qwen15b_frozen_p80_plateau_local/test_predictions.npz"
.venv-mlp/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', revision='989aa7980e4cf806f80c7fef2b1adb7bc71aa306', local_dir='.venv-mlp/qwen-backbone', allow_patterns=['config.json', '*.safetensors'])"
```

The Qwen download is approximately 3 GB; the repository's LLM checkpoint contains
only trained adapter/head weights. The command downloads the frozen backbone into the ignored virtual-environment
directory. If it is already downloaded elsewhere, pass that directory with
`--llm-backbone /path/to/downloaded/snapshot`.

### Interpolation across all three models

Run from the repository root, using a **new output directory**:

```sh
MPLBACKEND=Agg .venv-mlp/bin/python StellarStability/compare_contamination_methods.py \
  --experiment fills --fills interpolation \
  --models MLP Transformer LLM --device cuda --llm-batch-size 16 \
  --llm-backbone .venv-mlp/qwen-backbone \
  --output StellarStability/interpolation_three_models
```

This needs a CUDA-capable PyTorch installation and GPU. Reduce `--llm-batch-size`
if GPU memory is insufficient. CPU inference is supported with `--device cpu`,
but the local LLM benchmark projected days for full sweeps. For the faster
MLP/Transformer comparison, use `--models MLP Transformer --device cpu`.
The full LLM interpolation sweep has not yet been completed here.

Masking increases from **0% to 30% in 1% steps**, using cumulative random pixel
positions and seed 42. `fill_masked(..., method='interpolation')` bridges each gap
between surviving original pixels in pixel coordinates. Edge gaps use 1.0.
Unmasked values stay unchanged. This tests random missing data followed by
interpolation, not masking known spectral lines; 1.0 is the normalized median,
not necessarily the local continuum.

### Compare interpolation against other fills

Use the same command with `--fills zero one interpolation` (or omit `--fills`)
and a different output directory. This compares all three replacements at the
same masked positions. The default `--experiment contaminations` instead runs
block outliers, zero masking, and Gaussian **replacement** over 0–100%; Gaussian
replacement is not additive measurement noise.

### Choose random pixels or Dmitri's blocks

With `--experiment fills`, choose positions separately from replacement values:

| Option | Positions affected |
| --- | --- |
| `--mask-pattern random` (default) | Random individual pixels, independently per spectrum |
| `--mask-pattern blocks` | Dmitri's random five-pixel blocks, shared across all spectra |

Either pattern accepts `--fills zero one interpolation outliers`, or any subset.
Outliers are optional and are not included by default. They replace flux with the
clean test-set per-wavelength mean plus or minus 3–10 population standard deviations;
they do not add Gaussian noise. Replacement values are generated once and stay
fixed as the mask grows. All selected fills and models share identical positions.

For example, compare interpolation and outliers on Dmitri's block positions:

```sh
MPLBACKEND=Agg .venv-mlp/bin/python StellarStability/compare_contamination_methods.py \
  --experiment fills --mask-pattern blocks --fills interpolation outliers \
  --models MLP Transformer LLM --device cuda --llm-batch-size 16 \
  --llm-backbone .venv-mlp/qwen-backbone \
  --output StellarStability/block_fill_comparison
```

Use `--mask-pattern random` and a new output directory to repeat with individual
pixels. Both patterns sweep 0–30% in 1% steps. `blocks` + `outliers` reproduces
the original `block_outliers` inputs at matching percentages. Blocks can merge
as masking increases; smaller pieces are used when a full block cannot fit.
This is not targeted spectral-line masking. Comparing random pixels with blocks
changes both gap structure and whether positions are shared across stars.

### Charts and scores

- `interpolation/comparison.png`: **3 × 3 panels** for three models. Columns are
  MLP, Transformer, LLM; rows are MAE, RMSE, and R² divided by their clean values.
  Each panel shows Teff, FeH, logg, and their arithmetic mean.
- `absolute_mae_comparison.png`: columns are the models; rows are Teff, FeH,
  logg. Lines compare the requested fills in physical units. Lower MAE is better.
- Each fill's `metrics.csv` contains absolute metrics and clean-normalized ratios;
  `scores.csv` contains integrated mean-target ratios over the sweep.
- `fill_summary.csv` gives each model/target's average MAE ratio over 0–30%,
  fitted initial slope over 0–5% (ratio per percentage point), and the first
  percentage doubling clean MAE, or `not reached`.
- `evaluation_config.json` records settings and model/data hashes; `progress.json`
  and per-fill `timings.csv` show progress. Partial metrics are saved during the run.

Ratios measure degradation relative to each model's own baseline; also compare
absolute errors. These one-seed, 0–30% scores are not directly comparable to the
older 0–100% summaries. Model paths are defined in `mae_stability.py` and use the
selected depth-search MLP, `tfr_streg_3cls_3heads_p50_alr_20261024_131603_371438`
Transformer, and `Frozen LLM/runs_llm/qwen15b_frozen_p80_plateau_local` checkpoint.
Use `--llm-checkpoint "Frozen LLM/runs_llm/<run>/best.pt"` to select a different
LLM run, and fetch that run's `test_predictions.npz` with Git LFS. Both the older
cosine-schedule and newer adaptive-learning-rate checkpoints are supported;
learning-rate settings do not change inference.
