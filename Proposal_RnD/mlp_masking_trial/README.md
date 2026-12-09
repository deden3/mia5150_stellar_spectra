# Exploratory MLP masking trial

David Eden ran this experiment on October 2, 2026, using the shared SDSS DR12
train, validation, and test split. He trained a standalone MLP on clean spectra
and froze its weights for the masking tests. The final
[three-model benchmark](../../README_MLP.md#compare-contamination-across-mlp-transformer-and-llm)
uses the tuned MLP and a separate contamination protocol.

- [Notebook](mlp_masking_trial.ipynb) contains the training and evaluation code.
- [Original results](masked_metrics_summary.csv) records clean metrics and the
  mean masked metrics across three mask seeds. `MAE_sd` is the standard deviation
  across those seeds. `degradation_ratio` is masked MAE divided by clean MAE.

The trial masked 10%, 25%, and 50% of the wavelength bins with seeds 42, 43,
and 44. For each spectrum, it removed either random individual bins or a single
contiguous band. It recomputed the spectrum median from the observed bins before
filling missing values with the corresponding wavelength means from the
normalized training spectra. At 50% masking, the temperature MAE was 3.89× the
clean MAE for random bins and 4.48× for a contiguous band. These results describe
one training run on the internal team split.

## Rerun

From the repository root, use Python 3.11 and fetch the shared arrays with Git
LFS. The repository’s MLP requirements supply NumPy, PyTorch, and Matplotlib.

```sh
git lfs pull --include="Data/stellar_data/*"
python3.11 -m venv .venv-mlp
.venv-mlp/bin/python -m pip install -r requirements-mlp.txt
.venv-mlp/bin/python -m pip install pandas==3.0.6 scikit-learn==1.9.1 ipykernel==7.4.0 nbconvert==7.17.1
.venv-mlp/bin/python -m nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=900 --stdout \
  Proposal_RnD/mlp_masking_trial/mlp_masking_trial.ipynb > /tmp/mlp_masking_trial.executed.ipynb
```

You can also open the notebook in Jupyter and run all cells with the same Python
environment. It writes checkpoints, predictions, and figures to a new temporary
directory and prints its path. The original CPU run took about five minutes.

The notebook defaults to `Data/stellar_data`. To repeat the raw-data path used in
the original run, set `MLP_MASKING_DATA_DIR` to a directory containing the four
original Kaggle arrays listed in [README_DATA.md](../../README_DATA.md), plus
`mlp_splits.npz`, `mlp_scalers.npz`, and `y_mlp.npy` from `Data/stellar_data`.
