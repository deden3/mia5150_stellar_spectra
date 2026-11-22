# Stellar spectra Transformer

The Supervised Transformer Regressor (STR) predicts Teff, FeH, and logg from
4,000 median-normalized spectral bins. The selected run is
`tfr_streg_3cls_3heads_p50_alr_20261024_131603_371438`, checkpoint epoch 64.

| Target | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: |
| Teff (K) | 59.564980 | 100.424133 | 0.984265 |
| FeH (dex) | 0.100526 | 0.163512 | 0.934986 |
| logg (dex) | 0.130159 | 0.229851 | 0.855371 |

The model uses patches of 50 flux bins, embedding width 128, four Transformer
layers, four attention heads, feed-forward width 512, dropout 0.1, and learned
positional embeddings. Three CLS tokens feed separate `128 → 64 → 32 → 1`
GELU MLPs, one for each stellar parameter. The encoder and heads are trained
jointly from random initialization using standardized-target MSE.
ReduceLROnPlateau adjusts the learning rate; the selected run has validation
standardized MSE 0.077122 and test standardized MSE 0.075640.

- [STR configuration](transformer_runs/tfr_streg_3cls_3heads_p50_alr_20261024_131603_371438/regression_config.json)
- [STR checkpoint](transformer_runs/tfr_streg_3cls_3heads_p50_alr_20261024_131603_371438/best_supervised_transformer_3cls.pt)
- [STR test metrics](transformer_runs/tfr_streg_3cls_3heads_p50_alr_20261024_131603_371438/test_metrics.csv)
- [Architectures and experiment history](StellarTransformer/transformer_spectra.md)

The saved partition contains 35,000 training, 5,000 validation, and 11,421 test
spectra. These are results on the project's existing test partition, not an
independent external validation. The inherited split may contain repeated
observations of a star across partitions, and the test set has been inspected
during earlier experiments.

## Reproduce from GitHub

Install Git, Git LFS, and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Clone the repository and fetch the prepared data and recorded checkpoints:

```sh
git lfs install
git clone https://github.com/deden3/mia5150_stellar_spectra.git
cd mia5150_stellar_spectra
git lfs pull
```

The prepared `X_mlp.npy` array is approximately 823 MB. Rename the committed
project and lock files to the standard names expected by uv, then recreate the
locked environment with `uv sync`:

```powershell
# Windows PowerShell, from the repository root
Rename-Item uv.dt.lock uv.lock
Rename-Item pyproject.dt.toml pyproject.toml
uv sync --locked
.\.venv\Scripts\Activate.ps1
```

```sh
# Linux or macOS: equivalent rename, sync and activation commands
mv uv.dt.lock uv.lock
mv pyproject.dt.toml pyproject.toml
uv sync --locked
source .venv/bin/activate
```

Run the rename commands once in a fresh clone. If `uv.lock` and `pyproject.toml`
already exist, check that they match the supplied `.dt` files before syncing.
`uv sync --locked` installs the recorded dependencies into `.venv` without
updating the lock file. The supplied project requires Python 3.14 or newer and
configures the CUDA 13.0 PyTorch package index.

Verify the prepared data and check CUDA availability:

```sh
python scripts/verify_data.py
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

The training commands below use an NVIDIA GPU with CUDA. CPU execution is
available by replacing `--device cuda` with `--device cpu`; scalar-token
autoencoder runs can be slow. The supplied lock and CUDA package configuration
must be compatible with the machine used for setup.

The recorded Transformer runs used PyTorch `2.14.1+cu130` and CUDA FP16 mixed
precision; saved configurations record the run settings. Hardware and library
differences can change numerical results. Retraining creates new weights rather
than reproducing the saved checkpoint bit for bit.

Run every command below from the repository root with this environment active.

## General approach

The experiments first tested whether a Transformer could learn useful spectral
representations through reconstruction. Linear Ridge probes compared the
reconstruction-trained encoder with a randomly initialized encoder. Later
experiments attached nonlinear regression heads, fine-tuned the pretrained
encoder, and trained STR directly on stellar labels. The final STR variation
uses one CLS token and MLP per stellar parameter. The full sequence and
configurations are documented in
[transformer_spectra.md](StellarTransformer/transformer_spectra.md).

## Train the spectrum autoencoder

[train_spectrum_autoencoder.py](StellarTransformer/train_spectrum_autoencoder.py)
jointly trains a Transformer encoder and an MLP reconstruction decoder without
using stellar labels:

```text
Spectrum: 4,000 scalar flux tokens + one CLS token
    → Transformer encoder: width 128, four layers, four attention heads
    → Normalized CLS representation: 128 features
    → MLP decoder: 128 → 512 → 1024 → 4000
    → Reconstructed spectrum
```

Run the width-128, learned-position configuration used in the first experiment:

```sh
python StellarTransformer/train_spectrum_autoencoder.py --device cuda --batch-size 32 --epochs 100 --patience 10 --learning-rate 0.0001 --weight-decay 0.0001 --d-model 128 --n-heads 4 --n-layers 4 --dropout 0.1 --lr-scheduler none --seed 42 --output transformer_runs/autoencoder_reproduction
```

The encoder uses bidirectional pre-norm attention, feed-forward width 512, GELU,
and learned absolute positions. The decoder has GELU hidden activations and a
linear output. AdamW minimizes reconstruction MSE on the prepared,
median-normalized input spectra. The lowest validation reconstruction MSE
selects the checkpoint; test reconstruction is evaluated after training.

For a quick pipeline check using only 8 training, 4 validation, and 4 test rows:

```sh
python StellarTransformer/train_spectrum_autoencoder.py --device cuda --smoke-test --epochs 1 --output transformer_runs/smoke/autoencoder_check
```

Smoke-test metrics are functional checks, not experiment results. Use the full
run above when assessing representation quality.

The output folder contains:

- `best_autoencoder.pt`: encoder and decoder weights from the best validation epoch.
- `config.json` and `history.csv`: model settings, provenance, and training history.
- `reconstruction_metrics.csv`: validation/test MSE and MAE, including a constant-flux reference.
- `reconstruction_examples.png` and `test_reconstruction_examples.png`: reconstruction plots.
- `tensorboard/`: training and validation logs.

If the requested output folder already contains files, the script creates a
numbered alternative. Use the actual printed output path in subsequent commands.

The recorded width-128 run selected epoch 76 and achieved test reconstruction
MSE **0.00316523** and MAE **0.0313001**, compared with constant-flux-one MSE
0.0805908. The fixed-position variant and width-256 variant gave higher test
MSE, 0.00414671 and 0.00347024 respectively. To explore those configurations,
add `--use-fixed-positioning` or change `--d-model 128` to `--d-model 256`, using
a new output folder. These are separate experiments.

## Confirm that useful spectral representations are learned

Reconstruction accuracy establishes that the encoder and decoder can represent
the spectra. To test whether the encoder representation also contains stellar
parameter information, run
[evaluate_spectrum_representation.py](StellarTransformer/evaluate_spectrum_representation.py).

Evaluate the autoencoder trained above:

```sh
python StellarTransformer/evaluate_spectrum_representation.py --checkpoint transformer_runs/autoencoder_reproduction/best_autoencoder.pt --device cuda --batch-size 32 --prefix eval128_reproduction
```

Alternatively, evaluate the recorded checkpoint fetched during setup:

```sh
python StellarTransformer/evaluate_spectrum_representation.py --checkpoint transformer_runs/tfr_aenc_20261017_183814_062427/best_autoencoder.pt --device cuda --batch-size 32 --prefix eval128_recorded
```

The checkpoint supplies the encoder architecture. Evaluation keeps its weights
fixed, extracts one 128-feature CLS vector per spectrum, and compares those
features with a random encoder of the same architecture. For each encoder, a
StandardScaler is fitted on training embeddings only. A linear Ridge probe is
then fitted to the three standardized stellar targets, with regularization
selected using mean validation standardized MSE. The default alpha candidates
are `0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000`. Test data are used only for
the final probe evaluation. The script also evaluates spectrum reconstruction
and inspects latent variation with training-fitted PCA.

The recorded width-128 evaluation produced:

| Target | Trained-encoder test MAE | Random-encoder test MAE |
| --- | ---: | ---: |
| Teff (K) | 89.4812 | 237.9279 |
| FeH (dex) | 0.151475 | 0.450227 |
| logg (dex) | 0.258941 | 0.405071 |

Lower errors for the trained representation support that reconstruction training
learned features useful for all three stellar parameters. The probe is linear;
the Transformer autoencoder is nonlinear. These results do not establish that
reconstruction pretraining is better than direct supervised regression.

Results are saved in a timestamped `transformer_runs/eval128_...` folder:

- `representation_metrics.csv`: trained/random probe MAE, RMSE, R², reconstruction metrics, and latent diagnostics.
- `evaluation_config.json`: checkpoint identity, split provenance, scaling, and selected Ridge alphas.
- `probe_comparison.png`, `latent_pca.png`, and `reconstruction_comparison.png`: evaluation figures.

For smoke-checkpoint evaluation, pass the smoke checkpoint path together with
`--smoke-test`; do not use that flag with a full-experiment checkpoint. Reduce
`--batch-size` if GPU memory is insufficient.

[Recorded autoencoder configuration](transformer_runs/tfr_aenc_20261017_183814_062427/config.json)
and [recorded representation metrics](transformer_runs/eval128_20261018/representation_metrics.csv)
provide the reference values above. Shared encoder, data, and training helpers
are implemented in [train_stellar_base.py](StellarTransformer/train_stellar_base.py).
