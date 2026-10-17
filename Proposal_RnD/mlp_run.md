# Train and evaluate the PyTorch MLP

Use the project Python environment at `C:\dev\uottawa\mia5150\.venv`.
From the Code folder, start TensorBoard in one terminal:

```powershell
& 'C:\dev\uottawa\mia5150\.venv\Scripts\python.exe' -m tensorboard.main --logdir 'C:\dev\uottawa\mia5150\runs' --host 127.0.0.1 --port 6006
```

Open http://localhost:6006, then start training in another terminal:

```powershell
& 'C:\dev\uottawa\mia5150\.venv\Scripts\python.exe' mlp.py
```

CUDA is required by default. Explicit CPU execution is available with
`& 'C:\dev\uottawa\mia5150\.venv\Scripts\python.exe' mlp.py --device cpu`. The maximum run length is 200 epochs; use
`--epochs 50` to choose another limit. Training stops after 15 epochs without
validation improvement and restores the checkpoint with the lowest validation
loss. The test subset is evaluated once, after this selection.

The network is 4000 → 256 → 128 → 64 → 3, with ReLU hidden activations and
linear regression outputs. It uses AdamW, learning rate 0.001, weight decay
0.0001, and mini-batches of 128. It reads the existing Class-stratified split
and median-normalized X; no preparation files are modified. Targets are scaled
with the saved training-only statistics, then predictions are converted back
to K/dex/dex for evaluation.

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
