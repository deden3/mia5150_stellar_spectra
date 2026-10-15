# Stellar spectra MLP

PyTorch regression of Teff, FeH, and logg from 4,000 median-normalized spectral bins.
This repository contains the training and preparation code, saved splits and target
scalers, the selected CPU run `mlp_20261007_165336_712052`, and the original baseline.

## Setup and train

For the recorded Intel macOS environment, use Python 3.11. PyTorch 2.2.2 is
pinned because later releases do not provide Intel macOS wheels. NumPy 1.26.4
preserves compatibility with this PyTorch release.

```sh
git clone https://github.com/deden3/mia5150_stellar_spectra.git
cd mia5150_stellar_spectra
python3.11 -m venv .venv-mlp
.venv-mlp/bin/python -m pip install -r requirements-mlp.txt
```

`requirements-mlp-lock.txt` records all installed package versions from the local
training environment. Use it instead of `requirements-mlp.txt` to recreate that
full environment. Other operating systems may need different package builds.

The large spectra arrays have **not been uploaded**. They exceed GitHub's ordinary
Git file limit; publishing them as release assets is pending explicit approval.
On the original Mac, copy the prepared array from the existing project:

```sh
cp /Users/davideden/Desktop/MIA5150/Data/stellar_data/X_mlp.npy Data/stellar_data/
.venv-mlp/bin/python scripts/verify_data.py
.venv-mlp/bin/python Proposal_Code/mlp.py
```

On another machine, obtain the same `X_mlp.npy` file from the dataset owner and
place it in `Data/stellar_data` before running these commands.
Targets, split indices, and scalers are already tracked in this repository.
Training uses CUDA when available and CPU otherwise; `--device cpu` explicitly
matches the recorded run. The maximum is 200 epochs with early stopping after
15 consecutive epochs without validation improvement. Each run gets a new folder.

To rebuild the prepared data, also copy `X.npy` from the original project's `Data/stellar_data` folder;
`y.npy` is included in Git. Then install `requirements-preparation.txt` and run
`Proposal_Code/dataset_mlp.py`. This overwrites the prepared data files. The original
preparation environment was not recorded; reuse the supplied arrays and splits
for the closest reproduction of the saved run.

## Selected setup

Training defaults match [run mlp_20261007_165336_712052](runs/mlp_20261007_165336_712052):
shared `4000 → 512 → 256 → 128 → 3` layers with BatchNorm, ReLU, and dropout
0.1 after each hidden linear layer; AdamW learning rate 0.0003 and weight decay
0.0001; batch size 128; seed 42; equal target loss weights; and median-only inputs.
ReduceLROnPlateau uses factor 0.5, patience 5, threshold 0, and minimum rate 0.00001.
Checkpoint selection and early stopping use unweighted validation MSE.
Run `.venv-mlp/bin/python Proposal_Code/mlp.py --device cpu` to use this setup.
The saved checkpoint loads directly into `make_model()` in evaluation mode.
Its best validation MSE was 0.074265. The run folder includes the checkpoint,
configuration, history, split IDs, predictions, metrics, plots, and TensorBoard events.

## Recorded baseline run

The run used seed 42, batch size 128, AdamW with learning rate 0.001 and weight
decay 0.0001, and architecture `4000 → 256 → 128 → 64 → 3`.
It stopped after 48 epochs; epoch 33 had the lowest validation standardized MSE
(0.1076877639). The saved split contains 35,000 training, 5,000 validation, and
11,421 test spectra.

| Target | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: |
| Teff (K) | 76.5701 | 115.0607 | 0.97934 |
| FeH (dex) | 0.10764 | 0.17187 | 0.92817 |
| logg (dex) | 0.17919 | 0.28204 | 0.78224 |

![Training and validation loss](runs/mlp_20261006_195352_572032/learning_curve.png)

![Test predictions](runs/mlp_20261006_195352_572032/test_predictions.png)

The [run folder](runs/mlp_20261006_195352_572032) includes `best_model.pt`,
`config.json`, `history.csv`, `split_ids.npz`, `test_metrics.csv`,
`test_predictions.npz`, both plots, and TensorBoard events. You can inspect these
results without downloading the large spectra arrays or retraining.

```sh
.venv-mlp/bin/python -m tensorboard.main --logdir runs --host 127.0.0.1 --port 6006
```

Open http://localhost:6006. The checkpoint stores model weights, target names,
target scaling, configuration, and the best epoch. For inference, reconstruct
the original `4000 → 256 → 128 → 64 → 3` network with ReLU after each hidden
layer (the current `make_model()` uses the selected wider architecture),
load `model_state`, use evaluation mode,
and undo target scaling with `prediction * y_scale + y_mean`. Inputs must have
4,000 bins in W0–W3999 order and be divided by each spectrum's positive median.

## Reproducibility and scope

SHA-256 hashes and sizes for the input files are recorded in
`Data/stellar_data/manifest.json`. The checkpoint and results were copied from
the completed local run; retraining can produce different values across hardware
and library versions. The script seeds initialization and shuffling but does not
force deterministic algorithms.

Splitting is by row and stratified by Class, not grouped by star identity.
Repeated observations may therefore cross splits. These are results on previously
explored pooled data, not an independent external validation. Choose tuning settings
with validation metrics, not the test metrics produced at the end of each run.

See [training instructions](Proposal_Code/mlp_run.md) and
[preparation notes](Proposal_Code/mlp_preparation.md) for more detail.
