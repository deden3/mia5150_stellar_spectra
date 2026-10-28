# Stellar spectra MLP

Predict Teff, FeH, and logg from 4,000 median-normalized spectral bins using
one fixed branched MLP. The selected model is Optuna trial 14 from
`mlp_optuna_20261021_105834`, checkpoint epoch 104.

| Target | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: |
| Teff (K) | 52.484783 | 90.844896 | 0.987123 |
| FeH (dex) | 0.085145 | 0.150162 | 0.945169 |
| logg (dex) | 0.126463 | 0.226069 | **0.860092** |

## Reproduce from GitHub

Install Git LFS and Python 3.11 first. The prepared arrays and split files are
stored through Git LFS; `X_mlp.npy` is approximately 823 MB.

```sh
git lfs install
git clone https://github.com/deden3/mia5150_stellar_spectra.git
cd mia5150_stellar_spectra
git lfs pull --include="Data/stellar_data/*,runs/mlp_optuna_20261021_105834/split_ids.npz"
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

The network has shared `4000 → 768 → 256` layers and a `256 → 128 → 1` head for
each target. Hidden layers use BatchNorm, GELU, and dropout 0.13539198821288517.
AdamW uses learning rate 0.0010036828016210776 and weight decay
0.00003688060509157772. Batch size is 128, seed is 42, and CPU thread count is 2.
Loss weights are 1:1:1. Training runs up to 200 epochs with early-stopping
patience 20. ReduceLROnPlateau uses factor 0.5, patience 8, threshold 0, and
minimum learning rate 0.000001. Scheduler and checkpoint selection use
unweighted standardized validation MSE across all three targets.

Inputs use per-spectrum median normalization only. Targets use the supplied
training-set scalers. Reuse the committed prepared data and split to compare
with the recorded result.

## Selected artifacts

- [Training code](Proposal_Code/mlp.py)
- [Training and inference instructions](Proposal_Code/mlp_run.md)
- [Exact configuration](runs/mlp_optuna_20261021_105834/best_config.json)
- [Model checkpoint](runs/mlp_optuna_20261021_105834/best_model.pt)
- [Test metrics](runs/mlp_optuna_20261021_105834/test_metrics.csv)
- [Provenance and checksums](runs/mlp_optuna_20261021_105834/selected_model.json)

The selected model is a single network. Its three heads predict the three
stellar targets together. The inherited row split may contain repeated
observations of a star across splits, and the test set has been inspected during
previous experiments; these scores are not independent external validation.
