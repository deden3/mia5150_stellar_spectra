# Stellar spectra frozen LLM

## Results

The selected frozen-LLM run, `qwen15b_frozen_p80_plateau_local`, predicts
effective temperature (Teff), metallicity (FeH), and surface gravity (logg)
from 4,000 median-normalized spectral bins. It uses a frozen
Qwen2.5-1.5B-Instruct backbone with a trained spectrum projector and regression
head, without LoRA. The recorded test results are:

| Target | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: |
| Teff (K) | 58.525669 | 99.853325 | 0.984443 |
| FeH (dex) | 0.092997 | 0.152342 | 0.943565 |
| logg (dex) | 0.125652 | 0.222543 | 0.864422 |

These metrics use the shared project test partition of 11,421 spectra. They
describe performance on that existing partition, not independent external
validation. The inherited row split may contain repeated observations of a
star across partitions, and the test set has been inspected during earlier
experiments.

- [Recorded test metrics](<Frozen LLM/runs_llm/qwen15b_frozen_p80_plateau_local/test_metrics.json>)
- [Run configuration](<Frozen LLM/runs_llm/qwen15b_frozen_p80_plateau_local/config.json>)
- [Checkpoint](<Frozen LLM/runs_llm/qwen15b_frozen_p80_plateau_local/best.pt>)
