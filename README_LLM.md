# Stellar spectra frozen LLM

## Results

The selected frozen-LLM run, `qwen15b_frozen_p80_plateau_local`, predicts
effective temperature (Teff), metallicity (FeH), and surface gravity (logg)
from 4,000 median-normalized spectral bins. It uses a frozen
Qwen2.5-1.5B-Instruct backbone with a trained spectrum projector and regression
head, without LoRA. The checkpoint is from epoch 59, selected on validation
MSE. The recorded test results are:

| Target | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: |
| Teff (K) | 58.525669 | 99.853325 | 0.984443 |
| FeH (dex) | 0.092997 | 0.152342 | 0.943565 |
| logg (dex) | 0.125652 | 0.222543 | 0.864422 |

Validation standardized MSE at the selected epoch was 0.073822. Mean signed
test errors are small: −0.29 K, −0.0009 dex, and +0.004 dex.

These metrics use the shared project test partition of 11,421 spectra. They
describe performance on that existing partition, not independent external
validation. The inherited row split may contain repeated observations of a
star across partitions, and the test set has been inspected during earlier
experiments.

- [Recorded test metrics](<Frozen LLM/runs_llm/qwen15b_frozen_p80_plateau_local/test_metrics.json>)
- [Run configuration](<Frozen LLM/runs_llm/qwen15b_frozen_p80_plateau_local/config.json>)
- [Checkpoint](<Frozen LLM/runs_llm/qwen15b_frozen_p80_plateau_local/best.pt>)
- [Training history](<Frozen LLM/runs_llm/qwen15b_frozen_p80_plateau_local/history.json>)
- [Training code](<Frozen LLM/llm/train_alr.py>)

## General approach

This is step 2(b) of the proposal: a pretrained language model with a
regression head. The LLM reads the same prepared spectra, splits, and target
scalers as the MLP and the Transformer (see [README_DATA.md](README_DATA.md)).
There is no LLM-specific preprocessing.

A pretrained LLM expects a sequence of token embeddings, but a spectrum is
4,000 real numbers ordered by wavelength. Three bridges were considered:

- **Text serialization.** Write the flux values as decimal text in a prompt,
  as Lu et al. (2026) did. The Qwen tokenizer gives every digit its own token.
- **Discrete quantization.** Map flux values to new vocabulary IDs. This loses
  precision to the bin width, and the new embeddings start untrained.
- **Patch soft tokens (chosen).** Cut the spectrum into contiguous patches and
  project each patch into one continuous embedding. This is the usual way to
  feed numeric sequences to LLMs (PatchTST, GPT4TS, Time-LLM). It is close to
  the spectral tokenization of Leung & Bovy (2024) and Xu et al. (2026).

Token counts for text serialization were measured on a real spectrum with the
Qwen2.5 tokenizer (`spectra_llm_local.ipynb`, section 2):

| Serialization | Bins kept | Tokens per spectrum |
| --- | ---: | ---: |
| Text, 3 decimals, every bin | 4,000 | 28,027 |
| Text, 2 decimals, every bin | 4,000 | 24,027 |
| Text, 2 decimals, every 4th bin | 1,000 | 6,027 |
| Text, 2 decimals, every 16th bin | 250 | 1,527 |
| **Patch soft tokens, 80 bins per patch, plus readout** | **4,000** | **51** |

Full-resolution text needs about 550 times more tokens than patches, and
attention cost grows with the square of the sequence length. That is not
feasible for 35,000 training spectra within the project's GPU budget.
Shortening the text means rounding and downsampling, which removes narrow
absorption lines. Patch tokens keep every bin at full precision in 51
positions.

## Model

```text
Spectrum: 4,000 median-normalized flux bins
    → 50 patches × 80 bins            (contiguous, wavelength order kept)
    → Projector: Linear 80 → 1536, GELU, Linear 1536 → 1536
    → LayerNorm, gain initialized to Qwen's token-embedding std
    + Learned absolute position for each of the 50 patches
    + Learned [REG] readout token appended last  → 51 tokens
    → Frozen Qwen2.5-1.5B-Instruct, 28 layers, FP16
    → Final hidden state of [REG]
    → Head: LayerNorm, Linear 1536 → 256, GELU, Dropout 0.1, Linear 256 → 3
    → Standardized Teff, FeH, logg  → inverse scaling to K, dex, dex
```

Design choices:

- **Embedding scale.** The LayerNorm gain starts at the standard deviation of
  Qwen's own token embeddings, so the frozen layers receive inputs at the scale
  they saw in pretraining.
- **Absolute positions.** Qwen's rotary encoding (RoPE) gives only relative
  order. The same absorption feature means different things at different
  wavelengths, so each patch also gets a learned absolute position.
- **Readout token.** Qwen is a causal decoder. The last position is the only
  one that attends to every patch, so its hidden state summarizes the spectrum.
- **Frozen backbone.** The proposal planned to try a frozen LLM first and add
  LoRA only if no useful trend appeared. The frozen model already gave
  accurate predictions, so LoRA was not used. The code still supports it.

Only 0.2% of the parameters are trained. The checkpoint stores the trained
weights only (11.9 MB); the backbone is downloaded from Hugging Face.

| Component | Parameters |
| --- | ---: |
| Patch projector | 2,485,248 |
| Projector LayerNorm | 3,072 |
| Patch position embedding | 76,800 |
| Readout token | 1,536 |
| Regression head | 397,315 |
| **Total trainable** | **2,963,971** |
| Frozen Qwen2.5-1.5B backbone | ~1.54 B |

## Reproduce from GitHub

Use the same uv environment as the Transformer. Follow the clone, Git LFS, and
environment steps in
[README_TRANSFORMER.md](README_TRANSFORMER.md#reproduce-from-github). The
locked environment includes PyTorch with CUDA, Transformers, and PEFT.

At minimum, fetch the prepared data and the selected LLM run:

```sh
git lfs pull --include="Data/stellar_data/*,Frozen LLM/runs_llm/qwen15b_frozen_p80_plateau_local/*"
```

The first model build downloads `Qwen/Qwen2.5-1.5B-Instruct` (about 3 GB) into
the Hugging Face cache. A CUDA GPU is strongly recommended. The recorded run used
Windows, PyTorch `2.14.1+cu130`, and an NVIDIA GeForce RTX 4070 Ti (12 GB).
A training batch of 64 used about 10.5 GB of GPU memory in the benchmark.

### Evaluate the selected checkpoint

This restores the trained weights onto the frozen backbone and scores the
11,421 test spectra without retraining. Run it from the repository root with
the environment active:

```python
import sys
from pathlib import Path

import torch

sys.path.insert(0, "Frozen LLM")
from llm.train_alr import Config, build_model, evaluate_test, load_data

device = torch.device("cuda")
run = Path("Frozen LLM/runs_llm/qwen15b_frozen_p80_plateau_local")
checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
model = build_model(Config(**checkpoint["config"]), device)
model.load_state_dict(checkpoint["trainable"], strict=False)

data = load_data("Data/stellar_data", device)
output = Path("Frozen LLM/runs_llm/plateau_local_verification")
output.mkdir(parents=True, exist_ok=True)
evaluate_test(model, data, output)
```

`weights_only=False` is needed because the checkpoint stores NumPy target
scalers. The output folder receives `test_metrics.json` and
`test_predictions.npz`. Expect the recorded metrics, with possible small FP16
differences across hardware and library builds. The same restore logic is used
by `StellarStability/mae_stability.py`.

### Train the selected model

Run from the `Frozen LLM` folder so that `llm` imports as a package:

```sh
cd "Frozen LLM"
python -m llm.train_alr --data_dir ../Data/stellar_data --out_dir runs_llm --model_name Qwen/Qwen2.5-1.5B-Instruct --patch_size 80 --pooling last --use_lora false --batch_size 64 --eval_batch_size 256 --epochs 100 --lr 0.001 --weight_decay 0.01 --warmup_frac 0.05 --lr_schedule plateau --plateau_factor 0.5 --plateau_patience 2 --min_lr 0.00001 --grad_clip 1.0 --patience 10 --train_mask_frac 0.0 --sentinel 0.0 --seed 42 --run_name plateau_reproduction
```

These are the settings recorded in the selected run's `config.json`. Use a new
`--run_name`. If a run is interrupted, repeat the same command: the script
resumes from `last.pt`, including the optimizer and learning-rate state.
Retraining creates new weights rather than reproducing the saved checkpoint
bit for bit.

The command writes `config.json`, `history.json`, `best.pt`, `last.pt`,
`test_metrics.json`, `test_predictions.npz`, and `masking_sweep.json` to
`runs_llm/<run_name>/`. The masking sweep uses `llm/masking.py` (random bins,
sentinel 0.0, 0–50%). The three-model comparison below uses the separate
StellarStability masks. The selected run was launched from a notebook with
TensorBoard logging; the command-line entry point does not write TensorBoard
logs.

### Training configuration

| Setting | Value |
| --- | --- |
| Backbone | `Qwen/Qwen2.5-1.5B-Instruct`, all 28 layers, frozen, FP16 |
| Patch size / sequence | 80 bins / 50 patch tokens + 1 readout token |
| Pooling | Last (`[REG]`) token |
| Mask channel / training-time masking | Off / 0% |
| LoRA | Off |
| Loss | MSE on the three standardized targets (training-set scalers) |
| Optimizer | AdamW; learning rate 0.001; weight decay 0.01; gradient clipping at norm 1.0 |
| Warm-up | Linear over the first 5% of 100 epochs (5 epochs) |
| Learning-rate schedule | ReduceLROnPlateau on validation MSE; factor 0.5; patience 2; threshold 0; minimum 0.00001 |
| Early stopping | Patience 10 on validation MSE; at most 100 epochs |
| Batch size | 64 for training (547 steps per epoch); 256 for evaluation |
| Precision | FP16 autocast with GradScaler; trainable weights in FP32 |
| Seed | 42 |
| Selected / completed epochs | 59 / 69 |

Training data stays on the GPU as FP16 (about 0.4 GB), and batches are taken by
tensor indexing, with no DataLoader. The plateau rule reduced the learning rate
seven times, reaching the 0.00001 floor at epoch 47. The best validation MSE came at epoch
59. Early stopping ended training at epoch 69. `history.json` records about 26
hours of epoch time, with one resume (`config_resume_20261027_221710.json`).

## How the selected run was reached

Three Qwen2.5-1.5B runs with identical architecture are committed. They differ
only in the learning-rate schedule and stopping rules:

| Run | Schedule | Best / completed epochs | Val MSE | Test MAE Teff (K) | Test MAE FeH (dex) | Test MAE logg (dex) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen15b_frozen_p80` | Cosine over 10 epochs, then a 10-epoch warm restart from 0.0003 | 20 / 20 | 0.074360 | 57.688736 | 0.092747 | 0.127628 |
| `qwen15b_frozen_p80_20261023_140423` | Cosine sized for 100 epochs; early-stopping patience 3 | 13 / 16 | 0.094470 | 75.365257 | 0.112992 | 0.153890 |
| **`qwen15b_frozen_p80_plateau_local`** | **Warm-up, then ReduceLROnPlateau** | **59 / 69** | **0.073822** | **58.525669** | **0.092997** | **0.125652** |

- **`qwen15b_frozen_p80`** was the first run, on Google Colab T4 GPUs. Phase 1
  used a 10-epoch cosine schedule from 0.001. Its validation MSE was still
  improving at the end, so the run was extended for 10 more epochs with a new
  warm-up and cosine decay from 0.0003. This two-phase schedule is
  non-standard.
- **`qwen15b_frozen_p80_20261023_140423`** ran locally with a cosine schedule
  sized for 100 epochs. The learning rate was still near its 0.001 peak when
  patience 3 stopped training at epoch 16, so the model did not converge. This
  folder also contains an early `llm/masking.py` sweep (`masking_sweep.csv`,
  `degradation.png`).
- **`qwen15b_frozen_p80_plateau_local`** replaced the fixed schedule with
  ReduceLROnPlateau, matching the adaptive-learning-rate approach of the MLP
  and the Transformer. It reached the lowest validation MSE and is the
  selected run.

The selected and first runs differ by at most 1.6% in test MAE for every
target. The selected run is slightly better for logg and slightly worse for
Teff and FeH. `train.py` is the cosine-only trainer used for the first two
runs. `train_alr.py` adds the plateau schedule and is needed to restore the
selected checkpoint.

## Robustness under contamination

The three-model comparison in `StellarStability/` evaluates the selected
checkpoints of all three models on identical contaminated inputs. It uses no
retraining. [README_MLP.md](README_MLP.md#compare-contamination-across-mlp-transformer-and-llm)
explains the commands, masks, and fill methods.

The table below shows the average MAE ratio (masked MAE / clean MAE) over 0–30%
masked bins. Bins are chosen at random for each spectrum, with seed 42. Lower
values mean less degradation relative to each model's own clean error.

| Fill | Target | MLP | Transformer | LLM |
| --- | --- | ---: | ---: | ---: |
| Zero (sentinel) | Teff | 5.82 | 6.34 | **5.17** |
| Zero (sentinel) | FeH | 5.05 | 6.11 | **4.33** |
| Zero (sentinel) | logg | 5.29 | 3.80 | **3.75** |
| Interpolation | Teff | **1.047** | 1.093 | 1.078 |
| Interpolation | FeH | **1.053** | 1.056 | 1.077 |
| Interpolation | logg | **1.084** | 1.085 | 1.108 |

With zero-filled masked bins, the LLM had the lowest average degradation ratio
for all three targets. With interpolated gaps, all three models stayed within
about 11% of their clean MAE, and the MLP degraded least. Ratios are relative to
each model's own baseline, so compare absolute MAE as well. These are single-seed
results. Results for shared five-bin blocks, constant 1.0 fills, and outliers
are in the same folders.

- [Random-pixel fill summary](StellarStability/all_models_random_fills_20261105/fill_summary.csv)
- [Block fill summary](StellarStability/all_models_block_fills_20261105/fill_summary.csv)
- [Contamination comparison over 0–100%](StellarStability/all_models_contaminations_20261105/)

The comparison re-runs clean inference with batch size 16. Its clean LLM
metrics differ from `test_metrics.json` by less than 0.02% (for example, Teff
MAE 58.535 K versus 58.526 K), likely FP16 numerical differences from the
changed batch size. The recorded checkpoint SHA-256 matches the committed `best.pt`.

## Code

| File | Purpose |
| --- | --- |
| [serialization.py](<Frozen LLM/llm/serialization.py>) | Patch tokenization; text serialization used only to count tokens |
| [model.py](<Frozen LLM/llm/model.py>) | Backbone loading (FP16, SDPA, optional layer truncation), `SpectraLLM`, optional LoRA |
| [masking.py](<Frozen LLM/llm/masking.py>) | Deterministic random and block masks with a sentinel value |
| [train.py](<Frozen LLM/llm/train.py>) | GPU data loading, training with a cosine schedule, evaluation, masking sweep, throughput benchmark, CLI |
| [train_alr.py](<Frozen LLM/llm/train_alr.py>) | `train.py` plus the warm-up and ReduceLROnPlateau schedule used by the selected run |
| [spectra_llm_local.ipynb](<Frozen LLM/llm/spectra_llm_local.ipynb>) | Local notebook: token counts, configuration benchmark, training, test evaluation, masking sweep |
| [spectra_llm_colab.ipynb](<Frozen LLM/llm/spectra_llm_colab.ipynb>) | Google Colab version of the same pipeline |

## Limitations

- The results come from one seed and the shared, previously inspected test
  partition.
- The backbone stays frozen. No randomly initialized backbone of the same
  architecture was trained, so these results do not isolate the contribution of
  language pretraining.
- No masking was applied during training (`train_mask_frac = 0`). Robustness
  is measured at inference only.
