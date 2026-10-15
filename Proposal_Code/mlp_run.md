# Train and evaluate the PyTorch MLP

From the project root (the cloned repository folder), use a
Python 3.11 environment on this Intel Mac. PyTorch 2.2.x is the final Intel
macOS release and does not support Python 3.13. Pin NumPy below 2 for compatibility
with its NumPy integration. Set up once:

```sh
cd mia5150_stellar_spectra
python3.11 -m venv .venv-mlp
.venv-mlp/bin/python -m pip install 'torch==2.2.2' 'numpy<2' matplotlib tensorboard
```

Start TensorBoard in one terminal:

```sh
cd mia5150_stellar_spectra
.venv-mlp/bin/python -m tensorboard.main --logdir runs --host 127.0.0.1 --port 6006
```

Open http://localhost:6006, then start training in another terminal:

```sh
cd mia5150_stellar_spectra
.venv-mlp/bin/python Proposal_Code/mlp.py
```

The script automatically uses CUDA when available and CPU otherwise, including
on this Mac. Explicit selection is available with `--device cpu` or
`--device cuda` (which requires CUDA). The maximum run length is 200 epochs; use
`--epochs 50` to choose another limit. Training stops after 15 epochs without
validation improvement and restores the checkpoint with the lowest validation
loss. The test subset is evaluated once, after this selection.

Data is read from `Data/stellar_data` and results are saved under `runs`, both
relative to the project root derived from the script location, independent of
the terminal's working directory. The prepared `X_mlp.npy`, `y_mlp.npy`,
`mlp_splits.npz`, and `mlp_scalers.npz` files are described in the root README, including how to obtain the large local array; reuse them to
retain the original preprocessing and split.

The default setup matches `runs/mlp_20261007_165336_712052`: a shared
4000 → 512 → 256 → 128 → 3 network, with BatchNorm, ReLU, and dropout 0.1
after each hidden linear layer and linear regression outputs.
It uses AdamW, learning rate 0.0003, weight decay
0.0001, and mini-batches of 128. It reads the existing Class-stratified split
and median-normalized X; no preparation files are modified. Targets are scaled
with the saved training-only statistics, then predictions are converted back
to K/dex/dex for evaluation. ReduceLROnPlateau monitors unweighted validation
MSE with factor 0.5, patience 5, threshold 0, and minimum learning rate 0.00001.
The default loss weights are 1:1:1 and wavelength-bin standardization is disabled.
Use `--device cpu` to match the reference run's device.

Each run creates a unique directory under `runs` containing:

- `tensorboard`: live training/validation MSE and validation MAE per target;
  final test metrics and prediction plots.
- `best_model.pt`: model weights, target scaling, architecture settings, epoch.
- `test_metrics.csv`: per-target MAE, RMSE, R², and bias, plus a training-mean baseline.
- `test_predictions.npz`: physical predictions, actual values, and source row IDs.
- `test_predictions.png` and `learning_curve.png`: static quality plots.
- `history.csv`, `config.json`, and `split_ids.npz`: run history and provenance.

Smaller MAE/RMSE is better; R² near 1 is better. A negative R² indicates
performance worse than predicting the test-target mean. The separately reported
baseline uses only the training mean. These are regression metrics, not accuracy
percentages. Review all three targets rather than only their combined loss.

The row split comes from previously explored pooled data. Repeated observations
of a star have not been excluded by object ID, so these results are not an
independent external validation. CUDA seeds improve repeatability but do not
guarantee identical results across hardware or library versions.

For future inference, reconstruct `make_model()` from mlp.py and load
`checkpoint['model_state']`. Divide each new spectrum by its positive median,
predict standardized targets, then multiply by the checkpoint's `y_scale` and
add `y_mean`. Input order must remain W0 through W3999.


### Target loss weights

Run `python Proposal_Code/mlp.py --device cpu --loss-weights 1 1 2` to give logg twice the training weight of Teff and FeH. The default is `1 1 1`. Values must be finite and positive. The standardized squared errors are weighted and divided by the sum of weights; equal weights reproduce ordinary MSE. Each config records named `loss_weights`, the normalization, and the checkpoint metric.

For a controlled comparison, the scheduler and checkpoint selection still use unweighted validation MSE across all targets. TensorBoard also records validation R² per target. Training loss in history and plots is explicitly labeled weighted, so its magnitude should not be directly compared with unweighted validation loss.


### Separate target branches

Use `--architecture branched` to select the optional model with shared 4000 → 512 → 256 layers and a separate 256 → 128 → 1 branch for each target. Config records the complete branched architecture, and history records per-target validation MAE, RMSE and R². Checkpoints require their original architecture when loading.


### Optional wavelength-bin standardization

Run `python Proposal_Code/mlp.py --device cpu --standardize-inputs` to enable the experiment on the default shared MLP; omitting the flag retains median-only inputs. Keep the architecture fixed when comparing preprocessing. Statistics are fitted exclusively on saved training rows after existing per-spectrum median normalization, using population standard deviation. Bins with standard deviation below `1e-6` are centered but not scaled (scale set to 1). Validation and test use the same training statistics. Prepared data files are not modified.

Each run records the preprocessing settings in `config.json` and saves `input_scaler.npz` (mean, scale). Checkpoints include `x_mean` and `x_scale`. For inference, median-normalize a spectrum exactly as in data preparation, then compute `(spectrum - x_mean) / x_scale`, cast to float32, and pass it to the network. The network itself does not apply input scaling; do it exactly once. Old checkpoints without these keys used median-only inputs. Disabled runs save identity statistics.


### Architecture and dropout controls

Use `--architecture shared --dropout 0` for the wider MLP without dropout, or `--architecture shared --dropout 0.1` for the selected reference setup. Defaults are `shared` and `0.1`. Config records the selected architecture and dropout.
