# MLP data preparation

From the repository root, install `requirements-preparation.txt`, copy
`X.npy` from the original project (see the root README), then run `.venv-mlp/bin/python Proposal_Code/dataset_mlp.py`. Settings are at the top of the script.
This replaces the prepared MLP files, leaving X.npy and y.npy unchanged.
No neural network is trained.

## Five preparation steps

1. Load all combined spectra and select actual targets `[Teff, FeH, logg]`.
2. Stratify row indices by Class using seed 42, preserving class proportions: **35,000 training, 5,000 validation,
   and 11,421 testing**. This replaces the original train/test partition.
3. Divide each spectrum by its own positive median flux. Per-bin standardization
   is commented out and is not applied.
4. Save the median-normalized spectra in `X_mlp.npy` as float32.
5. Save actual targets in `y_mlp.npy`, indices in `mlp_splits.npz`, scaling
   values in `mlp_scalers.npz`, and a short record in `mlp_preparation.json`.

Arrays keep their original row order. Always use the saved indices to obtain
training, validation, and testing subsets. X and y remain aligned.

## Proposed network for a later step

Start with a joint regression MLP: `4000 → 256 → 128 → 64 → 3`, ReLU hidden
layers, linear outputs. Standardize targets using the saved training-only
values during training; invert this scaling to report predictions in K/dex/dex.
Choose model settings with validation data and evaluate the final model on test.
Class is used only to stratify the split. Class, U, and SNR are excluded from model inputs and targets.

```python
X = np.load(DATA / 'X_mlp.npy', mmap_mode='r')
y = np.load(DATA / 'y_mlp.npy')
splits = np.load(DATA / 'mlp_splits.npz')
scalers = np.load(DATA / 'mlp_scalers.npz')
train_ids = splits['train']
y_train_scaled = (y[train_ids] - scalers['y_mean']) / scalers['y_scale']
# Convert future standardized predictions to actual values:
# prediction = prediction_scaled * scalers['y_scale'] + scalers['y_mean']
```

The split is stratified by Class and random by row, not by star identity; repeated observations of the
same star have not been ruled out. This is a new split of previously explored
combined data, not preservation of the original held-out set.
