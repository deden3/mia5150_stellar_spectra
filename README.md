# Stellar spectra as language

This project compares a multilayer perceptron (MLP), a supervised Transformer
regressor, and a frozen large language model (LLM) for predicting effective
temperature, metallicity, and surface gravity from SDSS DR12 stellar spectra.

## Dataset credit

Our experiments use Bruno S. M. Barreto's 2025 Kaggle dataset,
[SDSS DR12 Spectra with Atmospheric Parameters](https://doi.org/10.34740/kaggle/ds/8522572).
Thank you to Bruno for preparing and sharing this dataset.

## Project documentation

1. [Data and preparation](README_DATA.md) explains how to download and explore
   the [source spectra](https://doi.org/10.34740/kaggle/ds/8522572), create
   `X.npy` and `y.npy`, and prepare the shared datasets and splits.
2. [MLP baseline](README_MLP.md) covers setup, training, selected results,
   saved artifacts, and model contamination comparisons.
3. [Supervised Transformer regressor](README_TRANSFORMER.md) covers selected
   results, reproduction, autoencoder training, and evaluation of learned
   spectral representations.
4. [Frozen LLM](README_LLM.md) summarizes selected results and links to the
   configuration, checkpoint, and recorded metrics.
