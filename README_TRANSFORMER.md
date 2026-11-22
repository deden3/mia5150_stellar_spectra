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
locked environment. With Python 3.14 already installed, create `.venv`
with that interpreter and install the locked dependencies:

```powershell
# Windows PowerShell, from the repository root
Rename-Item uv.dt.lock uv.lock
Rename-Item pyproject.dt.toml pyproject.toml
uv venv --python 3.14 .venv
uv sync --locked --python 3.14
.\.venv\Scripts\Activate.ps1
```

```sh
# Linux or macOS: equivalent rename, sync and activation commands
mv uv.dt.lock uv.lock
mv pyproject.dt.toml pyproject.toml
uv venv --python 3.14 .venv
uv sync --locked --python 3.14
source .venv/bin/activate
```

Run the rename commands once in a fresh clone. If `uv.lock` and `pyproject.toml`
already exist, check that they match the supplied `.dt` files before syncing.
`uv venv --python 3.14 .venv` creates the environment in the repository root
using the installed Python 3.14 interpreter.
`uv sync --locked --python 3.14` installs the recorded dependencies without
updating the lock file. Both supplied project files require Python 3.14 or
newer; these instructions explicitly select 3.14. The project configures the
CUDA 13.0 PyTorch package index.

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

## Train a regression head on the frozen encoder

The best recorded frozen-encoder run is `tfr_rhead_20261018_184232_620871`,
using the width-128 autoencoder and selecting regression-head checkpoint epoch
55. On the shared 11,421-spectrum test partition it achieved:

| Target | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: |
| Teff (K) | 79.211470 | 125.930932 | 0.975256 |
| FeH (dex) | 0.129770 | 0.205367 | 0.897442 |
| logg (dex) | 0.209221 | 0.330321 | 0.701303 |

Its validation standardized MSE was 0.143089 and test standardized MSE was
0.142898. The width-256 frozen-encoder attempt recorded higher validation and
test MSE, 0.224605 and 0.224043 respectively. These results concern a frozen
pretrained encoder with a trained MLP head; the STR results at the start of
this README come from a separately trained supervised model.

### Method

[train_stellar_regression_head.py](StellarTransformer/train_stellar_regression_head.py)
loads the autoencoder checkpoint and uses only its encoder for prediction.
The reconstruction decoder is replaced in the prediction path by a regression
MLP attached after the encoder's final CLS LayerNorm:

```text
Spectrum: 4,000 flux bins
    → Frozen pretrained Transformer encoder
    → Normalized CLS representation: 128 features
    → Trainable GELU MLP: 128 → 64 → 32 → 3
    → Standardized Teff, FeH, logg
    → Inverse target scaling: predictions in K, dex, dex
```

The encoder runs in evaluation mode without gradients. Training and validation
representations are extracted once and reused while optimizing only the MLP.
Its two hidden layers use GELU and its output layer is linear. The loss is mean
MSE over the three standardized targets, using the saved training-only target
means and scales. The best validation loss selects the head checkpoint; test
representations and metrics are evaluated after selection. The script checks
that the encoder state and source checkpoint remain unchanged.

### Best recorded configuration

| Setting | Value |
| --- | --- |
| Source autoencoder | `tfr_aenc_20261017_183814_062427/best_autoencoder.pt`, epoch 76 |
| Encoder | Width 128, four layers, four attention heads, feed-forward width 512 |
| Tokenization | Scalar flux tokens, one CLS token, learned absolute positions |
| Encoder dropout | 0.1 in its architecture; disabled during frozen feature extraction |
| Regression head | `128 → 64 → 32 → 3`, GELU hidden activations |
| Optimizer | AdamW; learning rate 0.001; weight decay 0.0001 |
| Learning-rate scheduler | Disabled for this recorded run |
| Batch sizes | 32 for spectrum encoding; 256 for head training |
| Training limit | 100 epochs; early-stopping patience 10 |
| Seed | 42 |
| Selected / completed epochs | 55 / 65 |

Run from the repository root with the environment active:

```sh
python StellarTransformer/train_stellar_regression_head.py --checkpoint transformer_runs/tfr_aenc_20261017_183814_062427/best_autoencoder.pt --device cuda --batch-size 32 --head-batch-size 256 --epochs 100 --patience 10 --learning-rate 0.001 --weight-decay 0.0001 --lr-scheduler none --seed 42 --mlp-run runs/mlp_20261017_155835_434951 --prefix frozen_encoder_reproduction
```

To use a newly trained encoder, replace `--checkpoint` with the actual
`best_autoencoder.pt` path printed by the autoencoder run. Its dataset
provenance and saved split IDs must match the current prepared data. Do not add
`--fine-tune` for frozen-encoder training.

### Options and outputs

| Option | Purpose |
| --- | --- |
| `--checkpoint PATH` | Choose the pretrained autoencoder; its saved configuration supplies the encoder architecture. |
| `--batch-size N` | Control feature-extraction batches; reduce if GPU memory is insufficient. |
| `--head-batch-size N` | Control MLP training batches independently of encoding. |
| `--epochs`, `--patience` | Set the training limit and early stopping. |
| `--learning-rate`, `--weight-decay` | Set the head optimizer parameters. |
| `--lr-scheduler plateau` | Optionally reduce LR on validation plateaus; this changes the recorded fixed-LR experiment. Configure with `--lr-factor`, `--lr-patience`, `--min-lr-ratio`, and `--lr-threshold`. |
| `--device cpu` | Run without CUDA; encoder feature extraction may be slower. |
| `--data-dir PATH` | Select prepared data; defaults to `Data/stellar_data/`. |
| `--mlp-run PATH` | Select the compatible saved MLP run used for comparison plots; does not train an MLP baseline. |
| `--prefix NAME`, `--output PATH` | Set a timestamped run prefix or an explicit output directory. |

Outputs include `best_regression_head.pt`, `regression_config.json`,
`training_history.csv`, `test_metrics.csv`, `test_predictions.npz`, prediction
and residual figures, and TensorBoard logs. The frozen-head checkpoint refers
to its source autoencoder rather than storing a second encoder copy, so retain
both checkpoints. Current comparison tables use the supplied rounded MLP
reference metrics; their plots use the selected MLP run's saved predictions.
Use the Transformer rows when comparing with the frozen-head results above.

- [Recorded frozen-head configuration](transformer_runs/tfr_rhead_20261018_184232_620871/regression_config.json)
- [Recorded head checkpoint](transformer_runs/tfr_rhead_20261018_184232_620871/best_regression_head.pt)
- [Recorded test metrics](transformer_runs/tfr_rhead_20261018_184232_620871/test_metrics.csv)

## Train the Supervised Transformer Regressor (STR)

### Best selected result: three CLS tokens and adaptive learning rate

The selected STR is `tfr_streg_3cls_3heads_p50_alr_20261024_131603_371438`.
It uses three CLS tokens, three independent regression MLPs, patches of 50
flux bins, and adaptive learning-rate reduction. Its epoch-64 checkpoint
achieved the following results on the shared 11,421-spectrum test partition:

| Target | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: |
| Teff (K) | 59.564980 | 100.424133 | 0.984265 |
| FeH (dex) | 0.100526 | 0.163512 | 0.934986 |
| logg (dex) | 0.130159 | 0.229851 | 0.855371 |

Validation standardized MSE was **0.077122** and test standardized MSE was
**0.075640**. This is the selected overall configuration, rather than the
lowest MAE for every target: the adaptive patch-20 run achieved lower FeH MAE
(0.095887). Configuration, checkpoint, and metrics are linked at the start of
this README.

### Why move from reconstruction pretraining to direct supervision?

The autoencoder and Ridge probe showed that useful stellar information could
be learned from reconstruction. However, the best frozen-encoder regression
head still gave MAEs of 79.211 K, 0.129770 dex, and 0.209221 dex for Teff, FeH,
and logg. These were worse than the saved October-17 MLP baseline
(56.742 K, 0.086938 dex, and 0.130274 dex). Increasing the frozen encoder width
to 256 did not resolve the gap.

Reconstruction therefore supplied evidence of representation learning, but
did not produce the strongest representation for parameter prediction. The
STR instead trains a fresh Transformer encoder and its regression head jointly
on the three stellar labels. It uses neither autoencoder weights nor a
reconstruction decoder, allowing the supervised loss to shape the encoder
directly.

### From one shared CLS representation to three target-specific CLS tokens

The first STR used one CLS token and a shared `128 → 64 → 32 → 3` GELU MLP.
It improved Teff and logg over the frozen head, but remained behind the MLP
baseline for all three targets. The next variation retained one CLS token
and attached three independent `128 → 64 → 32 → 1` MLPs. This improved FeH
and logg, although every head still received the same spectral summary.

Three CLS tokens were then introduced so each stellar parameter could have
its own learned summary: CLS 0 feeds the Teff MLP, CLS 1 the FeH MLP, and
CLS 2 the logg MLP. All three tokens attend within the same shared encoder;
the target assignment comes from their attached heads and supervised losses.
This permits different summaries without training three separate encoders.
Patch sizes 10, 20, and 50 were also explored to group adjacent flux bins and
shorten the attention sequence.

| Experiment stage | Patch size | LR schedule | Teff MAE (K) | FeH MAE (dex) | logg MAE (dex) |
| --- | ---: | --- | ---: | ---: | ---: |
| One CLS, shared MLP (Oct 21) | 1 | Fixed | 72.587777 | 0.138475 | 0.179582 |
| One CLS, three MLPs (Oct 22) | 1 | Fixed | 72.427423 | 0.108911 | 0.141298 |
| Three CLS, three MLPs (Oct 24) | 20 | Fixed | 65.636117 | 0.100646 | 0.139119 |
| Three CLS, three MLPs (Oct 24) | 20 | Plateau | 61.189865 | 0.095887 | 0.134280 |
| Selected three-CLS STR (Oct 24) | 50 | Plateau | 59.564980 | 0.100526 | 0.130159 |

These are successive experiments, with patch size also changing between some
stages; the table does not isolate the effect of CLS count alone. Later
six-layer and eight-attention-head variants did not improve the selected
run's overall validation result. The STR substantially narrowed the gap to
the MLP, without establishing an advantage across all targets.

See the [chronological STR records](StellarTransformer/transformer_spectra.md#75-str-experiment-records)
for individual configurations and metrics.

### Adaptive learning rate and training configuration

After the three-CLS model, `ReduceLROnPlateau` was added to reduce the AdamW
learning rate when validation standardized MSE stopped improving. It starts
at `0.0001`, halves the rate after more than five consecutive non-improving
epochs, and stops reducing at `0.000001` (1% of the initial rate). The
scheduler runs after each epoch's validation and checkpoint selection; its
new rate applies to the next epoch. This is a validation-driven schedule in
addition to AdamW's per-parameter adaptive updates.

The selected run used batch size 32, weight decay 0.0001, gradient clipping
at norm 1, seed 42, at most 200 epochs, and early-stopping patience 20.
Training completed 84 epochs; the selected epoch 64 used learning rate
0.000025. Targets are standardized with training-only means and scales;
checkpoint selection uses validation MSE, and final metrics are converted
back to K and dex.

### Run STR with three CLS tokens and adaptive learning rate

From the repository root, with the environment above active:

```sh
python StellarTransformer/train_stellar_streg.py --device cuda --3CLSs --patch-size 50 --d-model 128 --n-layers 4 --n-heads 4 --dropout 0.1 --batch-size 32 --epochs 200 --patience 20 --learning-rate 0.0001 --weight-decay 0.0001 --max-grad-norm 1.0 --lr-scheduler plateau --lr-factor 0.5 --lr-patience 5 --min-lr-ratio 0.01 --lr-threshold 0.0 --seed 42 --mlp-run runs/mlp_20261017_155835_434951 --prefix str_3cls_reproduction
```

`--3CLSs` automatically enables three independent MLPs. With 4,000 input
bins, `--patch-size 50` produces 80 patch embeddings of width 128; adding
three CLS tokens gives an encoder input of shape `[B, 83, 128]`. Four
Transformer layers use four attention heads, feed-forward width 512, learned
positions, and dropout 0.1. Each normalized CLS output enters its own
`128 → 64 → 32 → 1` GELU MLP.

For the earlier alternatives, omit `--3CLSs` and use `--three-mlps` for one
CLS with three heads, or omit both flags for one CLS with a shared head.
Use `--lr-scheduler none` for fixed learning rate. `--mlp-run` supplies saved
baseline predictions for comparison; it does not train the MLP.

The script prints its timestamped output directory under `transformer_runs/`.
Outputs include `best_supervised_transformer_3cls.pt` (both encoder and heads,
with target scaling), `regression_config.json`, `training_history.csv`,
`test_metrics.csv`, `test_predictions.npz`, comparison figures, and TensorBoard
logs. No autoencoder checkpoint is required.
