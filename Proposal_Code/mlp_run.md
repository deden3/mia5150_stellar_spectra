# Train and use the selected MLP

Follow the root [README](../README.md) to install dependencies and retrieve the
prepared data with Git LFS. The selected checkpoint is Optuna depth-search trial 45, epoch
77, with recorded test logg R² **0.8621047762144795**.

## Verify the saved result

From the project root:

```sh
.venv-mlp/bin/python scripts/verify_data.py
.venv-mlp/bin/python scripts/verify_selected_mlp.py
```

Verification loads the saved weights, checks their configuration and split,
and recomputes the test metrics. The checkpoint, configuration, split IDs,
metrics, and provenance are in `runs/mlp_depth_selected_20261028`.

## Train once

```sh
.venv-mlp/bin/python Proposal_Code/mlp.py
```

All model and optimizer settings are fixed to the selected configuration.
The script defaults to CPU, four threads, seed 42, and at most 200 epochs.
Checkpoint selection first minimizes violations of the fixed Teff/FeH validation
R² floors, then minimizes standardized validation logg MSE. The scheduler also
monitors logg MSE. Early stopping uses patience 20 and restores the selected
checkpoint before evaluating it on the test subset. Test predictions never
update model weights.

Optional execution controls:

```sh
.venv-mlp/bin/python Proposal_Code/mlp.py --epochs 200 --device cpu --output runs/my_mlp
```

`--output` must name a new directory. `--device auto` selects CUDA when available;
CPU matches the recorded run. Retraining can differ across hardware and library
builds, so use the saved checkpoint for the recorded result.

Each training run saves the model and scalers, configuration, split IDs, training
history, learning curve, test predictions and plot, and three test-metric rows
(Teff, FeH, logg). TensorBoard logs are saved under the run's `tensorboard` folder.

## Inference from the saved checkpoint

Run this from the project root, supplying `normalized_spectra` as a float32
array of shape `(N, 4000)`. Its columns must be W0 through W3999, with each
spectrum divided by its positive median exactly as in data preparation.

```python
import sys
import torch
sys.path.insert(0, 'Proposal_Code')
import mlp

checkpoint = torch.load(mlp.SELECTED_CHECKPOINT, map_location='cpu', weights_only=True)
model = mlp.make_model()
model.load_state_dict(checkpoint['model_state'])
model.eval()
with torch.inference_mode():
    inputs = torch.as_tensor(normalized_spectra, dtype=torch.float32)
    outputs = model(inputs)
    physical_predictions = outputs * checkpoint['y_scale'] + checkpoint['y_mean']
```

Output columns are Teff (K), FeH (dex), and logg (dex). No extra wavelength-bin
standardization is applied. The full settings are in the saved `best_config.json`;
`mlp.build_config()` records the same settings for new training runs.
