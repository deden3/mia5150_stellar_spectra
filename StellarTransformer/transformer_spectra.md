# Transformer spectra: architectures, approaches and experiments

This document describes the Transformer implementation by approach, with numbered sections for reference. All 24 run folders previously inventoried are retained. Experiments are chronological within each approach; Section 8 provides the complete chronological index. Dates come from folder names. `eval128_20261018` has a date without a time, so its order relative to other October 18 runs is unspecified.

## 1. General approach

The Transformer experiments followed four stages, using the same prepared spectra and fixed training, validation and test partitions:

1. **Validate representation learning.** Train a Transformer encoder with an MLP decoder to reconstruct spectra without stellar labels. Evaluate the learned representations using linear ridge-regression probes against a randomly initialized encoder, and compare embedding widths and positional encodings.
2. **Predict stellar parameters from pretrained representations.** Attach an MLP regression head to the encoder's CLS representation to predict effective temperature (Teff), metallicity (FeH) and surface gravity (logg). Evaluate both a frozen encoder and joint fine-tuning of the encoder and regression head.
3. **Evaluate direct supervised regression.** Train a Supervised Transformer Regressor (STR) from random initialization as an alternative to reconstruction pretraining. Compare a shared three-output MLP with three target-specific MLPs, initially using one shared CLS token, and investigate spectral patch size and embedding width.
4. **Introduce target-specific summaries.** Replace the single CLS token with three jointly trained CLS tokens, each connected to its corresponding parameter-specific MLP. Evaluate this task-specific STR through patch-size, depth, attention-head, learning-rate-scheduling and random-seed variations.

Models are selected using validation performance and evaluated on the held-out test set using per-parameter MAE, RMSE and R².

## 2. General Transformer block

### 2.1. Main configuration

**STR stands for Supervised Transformer Regressor**, the project's primary Transformer model for predicting three continuous stellar parameters from a spectrum: effective temperature (Teff), metallicity (FeH), and surface gravity (logg). It combines flux embeddings, one or three CLS summary tokens, a stack of Transformer encoder blocks, and one shared or three target-specific MLP regression heads. The encoder and regression heads are initialized randomly and trained together using labeled spectra, minimizing mean squared error across the three standardized targets. Its outputs are converted back to K for Teff and dex for FeH and logg using the saved target means and scales.

The Transformer block described here is the shared building component used by STR and the earlier autoencoder experiments. STR learns its representations directly from the stellar-parameter regression objective; the autoencoder learns from spectrum reconstruction, and the pretrained regression-head approaches attach predictors to that reconstruction-trained encoder. Sections 6 and 7 describe STR's complete structures and recorded variations.

The common encoder is implemented by `EncoderBlock` and `SpectrumEncoder` in [train_stellar_base.py](train_stellar_base.py). The autoencoder, regression-head and STR training scripts import their shared encoder, data and training helpers from this module. It uses bidirectional self-attention, pre-layer normalization, residual additions and a token-wise feed-forward network. Each stacked block has independent parameters. A final LayerNorm normalizes the retained CLS representation(s).

| Setting | Mainly used | Variations recorded in this project |
| --- | --- | --- |
| Input length | 4,000 flux values | Fixed across the recorded experiments |
| Embedding and latent width | 128 | 256 |
| Transformer layers | 4 | 6 in an STR experiment |
| Attention heads per block | 4 | 8 in an STR experiment |
| Feed-forward width | 512 | 1,024 in the width-256 patched STR; the width-256 autoencoder retains 512 |
| Activation | GELU | No other block activation recorded |
| Dropout | 0.1 | No other value recorded |
| Normalization | Pre-norm, final CLS LayerNorm | No post-norm experiment recorded |
| Attention | Noncausal scaled dot-product attention | Backend selected automatically by PyTorch |
| Position encoding | Learned absolute embeddings | Fixed normalized coordinates with trainable projection |
| CLS tokens | 1 | 3 for target-specific STR summaries |
| Flux patch size | 1 in the initial pipeline | 10, 20 and 50 in STR experiments |

At width 128 with four attention heads, each head processes 32 features. The eight-head variant uses 16 features per head; width 256 with four heads uses 64. Output regression heads are separate MLPs and must not be confused with attention heads.

### 2.2. Block computation and schema

For token tensor `X`, the block computes `U = X + Dropout(W_out Attention(Q,K,V))`, where `Q,K,V` come from a joint linear projection of `LayerNorm(X)`. It then computes `Y = U + Dropout(FFN(LayerNorm(U)))`. The FFN is `Linear(D,F) -> GELU -> Dropout -> Linear(F,D)`. Attention dropout is active only during training.

Use a small illustrative example with **no CLS tokens**: one spectrum containing 16 scalar flux values (`B=1`, `T=16`), each with 128 embedding features (`embedding width = d_model = D = 128`). Use four attention heads (`H=4`), so each head has 32 features (`d_head=32`), and feed-forward width `F=512`. Here, **B is the batch size** (the number of spectra processed together), and **T is the spectrum length** (the number of flux values in this scalar-token example). Real project spectra contain **4,000 flux values**, so `T=4000` before adding any CLS tokens when patch size is 1. We use only 16 values here to simplify the illustration. Patch size controls how many consecutive flux values are grouped into one token: a shared trainable `Linear(patch_size,128)` maps each group to a single 128-float embedding vector. For example, patch size 16 maps the 16 flux values in this illustration to one 128-dimensional embedding, whereas patch size 1 maps them to 16 separate 128-dimensional embeddings. This aggregation is a learned linear projection, rather than an average of the flux values. For real patched spectra, the block token count is `4000 / patch_size`, plus any CLS tokens. The embedding dimensions match the main project configuration.

Bracketed dimensions below always include the batch axis. Thus `[1,16,128]` means `[batch, tokens, features]`, while `[1,4,16,32]` means `[batch, heads, tokens, features per head]`.

**1. Embed the input flux and normalize each token.** Start with one spectrum of 16 floating-point flux values, shaped `[1,16]`. Treat each scalar as a one-feature token by reshaping to `[1,16,1]`. The same trainable `Linear(1,128)` maps every scalar flux `f_i` to a vector of 128 floats: `e_i = W*f_i + b`, where `W` and `b` each contain 128 learned values. Thus each flux float is represented by a 128-float embedding vector; this is a learned affine mapping, rather than simply copying the flux 128 times. The full embedded spectrum has shape `[1,16,128]`.

```mermaid
flowchart LR
    F["Input flux: 16 floats [1,16]"] --> R["One scalar per token [1,16,1]"]
    R --> E["Shared Linear 1 to 128"]
    E --> V["16 embedding vectors; 128 floats each [1,16,128]"]
    V --> P["Add position embeddings [1,16,128]"]
    P --> X["Transformer block input X [1,16,128]"]
```

For real spectra, this scalar embedding transforms `[B,4000] -> [B,4000,1] -> [B,4000,128]`. The diagram omits CLS tokens as requested. Embedding and position addition prepare the input before the Transformer block; LayerNorm is the first operation inside the block.

The input `X` has shape `[1,16,128]`. LayerNorm normalizes the 128 features of each token independently, then applies learned scale and bias parameters. It preserves the shape and does not mix tokens. Keep the original `X` for the first residual addition.

```mermaid
flowchart LR
    X["Input X [1,16,128]"] --> LN["LayerNorm over 128 features [1,16,128]"]
    LN --> N["Normalized tokens [1,16,128]"]
    X --> SKIP["Keep X for Step 5 [1,16,128]"]
```

**2. Create queries, keys and values, then split into heads.** Apply the same `Linear(128,384)` to each of the 16 token embeddings. This produces `[1,16,384]`. For each token, the 384 projected values are arranged as 128 query values, followed by 128 key values, followed by 128 value values. The projection learns these values; the following reshape and rearrangement only organize them for attention.

The transformation happens in three operations:

- **Reshape to expose Q/K/V and head axes:** `[1,16,384] -> [1,16,3,4,32]`. The last dimension is split because `384 = 3 * 4 * 32`: three projection types (Q, K, V), four heads per projection, and 32 features per head. No values are averaged or discarded. For one token, query features `0:32` belong to head 0, `32:64` to head 1, `64:96` to head 2, and `96:128` to head 3. The key and value vectors are split in the same way. These are features of the **projected** vectors, not slices of the original input embedding.
- **Reorder the axes:** `[1,16,3,4,32] -> [3,1,4,16,32]` using `permute(2,0,3,1,4)`. The original axes are numbered `0=batch`, `1=token`, `2=Q/K/V`, `3=head`, `4=head feature`. The permutation puts them in the order `Q/K/V, batch, head, token, head feature`. It changes how values are indexed, without calculating new values. Putting the head axis before the token axis lets attention process all four heads independently across the complete 16-token sequence.
- **Separate Q, K and V:** `unbind(0)` removes the leading axis of length three and returns three tensors. `Q` takes entry 0, `K` entry 1, and `V` entry 2. Each has shape **`[1,4,16,32] = [batch, heads, tokens, features per head]`**. Each head sees all 16 tokens, with a 32-feature query, key and value for each token. The 16 tokens are not divided into four groups.

For example, `Q[0,2,5,:]` contains the 32 query features for spectrum 0, head 2 (the third head), and token 5 (the sixth token). Those values come from query features `64:96` in that token's projected output. More generally, if `projected` is the `[1,16,384]` tensor, then `Q[b,h,t,j] = projected[b,t,h*32+j]`, `K[b,h,t,j] = projected[b,t,128+h*32+j]`, and `V[b,h,t,j] = projected[b,t,256+h*32+j]`.

The corresponding implementation is:

```python
# tokens: [1, 16, 128]; self.qkv is Linear(128, 384)
projected = self.qkv(self.norm_attention(tokens))  # [1, 16, 384]
qkv = projected.reshape(1, 16, 3, 4, 32)          # [batch, token, Q/K/V, head, feature]
qkv = qkv.permute(2, 0, 3, 1, 4)                 # [3, 1, 4, 16, 32]
query, key, value = qkv.unbind(0)                  # each: [1, 4, 16, 32]
```

Queries describe what each token seeks, keys what it can match, and values the information it can contribute. All three are learned projections of the normalized embeddings.

```mermaid
flowchart TD
    N["Normalized tokens: batch, token, embedding [1,16,128]"] --> L["Linear 128 to 384: combined QKV [1,16,384]"]
    L --> R["Reshape: batch, token, Q/K/V, head, feature [1,16,3,4,32]"]
    R --> P["Permute axes 2,0,3,1,4: Q/K/V, batch, head, token, feature [3,1,4,16,32]"]
    P --> S["Unbind leading axis: select Q, K and V separately"]
    S --> Q["Q: batch, head, token, feature [1,4,16,32]"]
    S --> K["K: batch, head, token, feature [1,4,16,32]"]
    S --> V["V: batch, head, token, feature [1,4,16,32]"]
```

**3. Compute attention weights between tokens.** Within each head, multiply `Q` by the transposed keys. A `[16,32]` query matrix times a `[32,16]` key matrix produces `[16,16]` scores: each of 16 tokens compares with all 16 tokens, including itself. Across the batch and four heads, the scores have shape `[1,4,16,16]`. Divide by `sqrt(32)`, then apply softmax across the key-token axis. Before dropout, each row sums to one. Attention is bidirectional, so all 16 source tokens are available to each query.

```mermaid
flowchart LR
    Q["Q [1,4,16,32]"] --> MM["Q times transposed K [1,4,16,16]"]
    K["K [1,4,16,32]"] --> KT["Transpose last two axes [1,4,32,16]"]
    KT --> MM
    MM --> SCALE["Divide by sqrt of 32 [1,4,16,16]"]
    SCALE --> SM["Softmax over source tokens [1,4,16,16]"]
```

**4. Use attention weights to combine values.** Apply attention dropout during training; it preserves the tensor shape. Multiply the weights `[1,4,16,16]` by `V` `[1,4,16,32]` to obtain `[1,4,16,32]`. Each token now receives a weighted combination of the 16 source value vectors within each head. For example, one query combines the 16 source vectors as `w1*v1 + w2*v2 + ... + w16*v16`, using its attention weights. The result still has 32 features per head. PyTorch may fuse Steps 3 and 4 without storing the full attention matrix explicitly.

```mermaid
flowchart LR
    W["Attention weights [1,4,16,16]"] --> DROP["Attention dropout [1,4,16,16]"]
    DROP --> MM["Weights times V [1,4,16,32]"]
    V["Values V [1,4,16,32]"] --> MM
    MM --> A["Four head outputs [1,4,16,32]"]
```

**5. Combine heads and add the first residual.** Rearrange the head outputs to `[1,16,4,32]`, then concatenate their features to recover `[1,16,128]`. A `Linear(128,128)` output projection mixes information across heads and includes a learned bias. Apply residual dropout, then add the original `X` element by element. The result `U` has shape `[1,16,128]`: attention updates each token without changing the number of tokens or embedding width.

```mermaid
flowchart LR
    A["Head outputs [1,4,16,32]"] --> R["Rearrange [1,16,4,32]"]
    R --> C["Concatenate head features [1,16,128]"]
    C --> P["Linear 128 to 128; dropout [1,16,128]"]
    P --> ADD["Add element by element [1,16,128]"]
    X["Original X from Step 1 [1,16,128]"] --> ADD
    ADD --> U["First residual output U [1,16,128]"]
```

**6. Normalize before the feed-forward network.** A second LayerNorm, with its own learned parameters, normalizes the 128 features of each token in `U`. The result remains `[1,16,128]`. Keep `U` separately for the second residual addition.

```mermaid
flowchart LR
    U["U from Step 5 [1,16,128]"] --> LN["Second LayerNorm [1,16,128]"]
    LN --> N["Normalized FFN input [1,16,128]"]
    U --> SKIP["Keep U for Step 8 [1,16,128]"]
```

**7. Transform each token's features with the FFN.** `Linear(128,512)` expands each token from 128 to 512 features, producing `[1,16,512]`. GELU introduces nonlinearity, and dropout regularizes the hidden features during training; both preserve the shape. `Linear(512,128)` returns to `[1,16,128]`. The same FFN is applied independently to all 16 tokens. Attention exchanges information between tokens; this FFN transforms features within each token.

```mermaid
flowchart LR
    N["Normalized FFN input [1,16,128]"] --> L1["Linear 128 to 512 [1,16,512]"]
    L1 --> G["GELU [1,16,512]"]
    G --> D["Hidden dropout [1,16,512]"]
    D --> L2["Linear 512 to 128 [1,16,128]"]
```

**8. Add the second residual and pass to the next block.** Apply residual dropout to the FFN output and add the saved `U` element by element. The block output `Y` has shape `[1,16,128]`, matching its input. The next block repeats these operations with separate learned parameters. This example contains no CLS selection or output head; it describes only the Transformer block.

```mermaid
flowchart LR
    F["FFN output from Step 7 [1,16,128]"] --> D["Residual dropout [1,16,128]"]
    D --> ADD["Add element by element [1,16,128]"]
    U["Saved U from Step 6 [1,16,128]"] --> ADD
    ADD --> Y["Block output Y [1,16,128]"]
    Y --> NEXT["Next Transformer block input [1,16,128]"]
```

All dropout operations are disabled during evaluation. The project mainly uses dropout probability 0.1. Increasing token count changes the attention matrix dimensions; changing embedding width or attention-head count changes the feature dimensions.

**Complete block with the same example dimensions:**

```mermaid
flowchart TD
    X["Input X [1,16,128]"] --> LN1["LayerNorm [1,16,128]"]
    LN1 --> QKV["Joint QKV projection [1,16,384]"]
    QKV --> ATT["4-head self-attention; each head output [1,16,32]"]
    ATT --> COMB["Concatenate heads [1,16,128]"]
    COMB --> PROJ["Linear 128 to 128; dropout [1,16,128]"]
    PROJ --> ADD1["Residual addition: U [1,16,128]"]
    X --> ADD1
    ADD1 --> LN2["LayerNorm [1,16,128]"]
    LN2 --> EXP["Linear 128 to 512; GELU; dropout [1,16,512]"]
    EXP --> CONTRACT["Linear 512 to 128; residual dropout [1,16,128]"]
    CONTRACT --> ADD2["Residual addition: Y [1,16,128]"]
    ADD1 --> ADD2
    ADD2 --> Y["Output to next block [1,16,128]"]
```

### 2.3. Why this block fits the task

Bidirectional attention allows spectral regions to exchange information across the complete observed spectrum. CLS provides a compact summary for reconstruction or stellar-parameter regression. Residual paths preserve information while blocks refine it; pre-norm normalizes each sublayer input. These are architectural explanations supported by the implementation, rather than an experimentally verified comparison with other block families. The saved runs do not establish that pre-norm or GELU outperform alternatives.

## 3. Flux embedding and positional information

### 3.1. From scalar flux or patch to a vector

Prepared inputs have shape `(B, 4000)` and preserve spectral-bin order. The autoencoder records per-spectrum median normalization with no additional input normalization. For patch size `P`, reshape to `(B, 4000/P, P)` without overlap. A shared trainable `Linear(P,D)` maps every patch `x_i` to `e_i = W x_i + b`, producing `(B, 4000/P, D)`. For `P=1`, each scalar flux becomes a D-dimensional vector through the same affine projection; its spectral location is supplied separately by position encoding.

| Patch size P | Flux tokens | Sequence length: 1 CLS | Sequence length: 3 CLS |
| --- | --- | --- | --- |
| 1 | 4,000 | 4,001 | 4,003 (not a recorded STR variant) |
| 10 | 400 | 401 | 403 |
| 20 | 200 | 201 | 203 |
| 50 | 80 | 81 | 83 |

Only combinations listed in Section 7 were run. Larger patches shorten attention sequences but combine more neighboring flux bins in each initial projection. Dense attention score matrices scale quadratically with token count; this explains the computational attraction of patching, without claiming a measured speedup from that formula alone.

### 3.2. CLS and position embeddings

One or three trainable CLS vectors are prepended to the flux tokens. Learned absolute position embeddings have shape `(1,T,D)` and are added to the entire sequence, including CLS positions. CLS and learned positions are initialized with normal standard deviation 0.02.

The alternative fixed-position experiment uses sequence coordinates `i/T`, including CLS, followed by a trainable bias-free `Linear(1,D)` projection. It does not use sinusoidal encodings or physical wavelength values. All runs rely on consistently ordered input spectral bins.

```mermaid
flowchart LR
    S["Spectrum: B x 4000"] --> P["Ordered nonoverlapping patches: B x N x P"]
    P --> E["Shared Linear P to D"]
    E --> C["Prepend 1 or 3 learned CLS vectors"]
    C --> POS["Add position vectors"]
    POS --> STACK["L independent Transformer blocks"]
    STACK --> Z["Select CLS outputs; final LayerNorm"]
```

## 4. Autoencoder and representation evaluation

### 4.1. Reconstruction topology and training

The autoencoder uses one CLS token and scalar flux tokens. Its decoder is a dense GELU network `D -> 512 -> 1024 -> 4000`, with a linear output. It reconstructs the input spectrum without stellar labels. This is a Transformer encoder followed by an MLP reconstruction decoder; the decoder is not an attention stack.

```mermaid
flowchart LR
    X["Median-normalized spectrum: 4000"] --> E["Flux embedding + CLS + positions"]
    E --> T["Transformer encoder"]
    T --> Z["Normalized CLS: D"]
    Z --> DEC["MLP: D to 512 to 1024 to 4000"]
    DEC --> R["Reconstructed spectrum"]
    X -. "Reconstruction target" .-> LOSS["Flux MSE"]
    R --> LOSS
```

### 4.2. Autoencoder attempts and selection rationale

The three attempts compare learned positions at width 128, fixed coordinates at width 128, and learned positions at width 256. All use four layers, four attention heads, feed-forward width 512, dropout 0.1, learning rate 0.0001, batch size 32 and seed 42. Exact outcomes are retained in Section 4.4.

The width-128 learned-position model has the lowest saved reconstruction validation MSE (0.00308273) and test MSE (0.00316523). Fixed positioning gives test MSE 0.00414671; width 256 gives 0.00347024. These results support retaining width 128 with learned positions among these attempts. This is a retrospective rationale from the available evidence; no original design-decision record establishes it as the historical reason. The block remains the common implementation when later supervised runs change tokenization and outputs.

### 4.3. Evaluating the representation carried by a spectrum

The representation evaluations extract one CLS vector per spectrum from both the trained autoencoder encoder and a randomly initialized encoder. A separate StandardScaler is fit on each encoder's training embeddings. Ridge regression predicts all three standardized targets; alpha is selected using mean validation standardized MSE from `0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000`. Test spectra are then evaluated without fitting on the test set. PCA is fit on training embeddings to inspect variance and effective dimensionality.

For width 128, the trained representation gives test MAE `(89.4812 K, 0.151475 dex, 0.258941 dex)`, compared with `(237.928 K, 0.450227 dex, 0.405071 dex)` for random embeddings. Width 256 gives trained-probe MAE `(112.492 K, 0.208715 dex, 0.255841 dex)`. Width 128 is better for Teff and FeH; width 256 is slightly better for logg. Trained latent effective rank is approximately 6.11 at width 128 and 4.07 at width 256, with no near-constant dimensions in either trained representation. These probes show useful label information in the reconstruction-trained features; they do not establish that reconstruction is the best regression objective.

### 4.4. Autoencoder and probe experiment records

Records below preserve the historical configurations and results, ordered by run-name date within this approach.

#### 4.4.1. tfr_aenc_20261017_183814_062427

**Timestamp:** 2026-10-17 18:38:14

**Experiment:** Spectrum reconstruction autoencoder.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 1, 4000 flux tokens + 1 CLS token(s). Positioning: learned absolute embeddings.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false
  },
  "seed": 42,
  "epochs": 100,
  "positioning": "learned absolute embeddings",
  "batch_size": 32,
  "learning_rate": 0.0001,
  "log_every": 250,
  "weight_decay": 0.0001,
  "patience": 10,
  "device": "cuda",
  "precision": "cuda_fp16_amp",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "normalization": "prepared per-spectrum median; no additional normalization",
  "attention": "noncausal scaled_dot_product_attention; automatic backend selection",
  "normalization_order": "pre-norm blocks, final CLS LayerNorm",
  "activation": "GELU",
  "decoder_dimensions": [
    128,
    512,
    1024,
    4000
  ],
  "best_epoch": 76,
  "best_validation": {
    "MSE": 0.003082726218942585,
    "MAE": 0.03151523392040752,
    "constant_MSE": 0.08054286723606353,
    "constant_MAE": 0.20646109788279166
  },
  "test_reconstruction": {
    "MSE": 0.0031652313691866406,
    "MAE": 0.031300073855478554,
    "constant_MSE": 0.08059082231611871,
    "constant_MAE": 0.20734246603923076
  },
  "peak_cuda_allocated_GiB": 2.9399476051330566,
  "peak_cuda_reserved_GiB": 3.123046875,
  "epochs_completed": 86
}
```

**Test results:**

| split | method | MSE | MAE |
| --- | --- | --- | --- |
| test | autoencoder | 0.00316523 | 0.0313001 |
| test | constant_flux_1 | 0.0805908 | 0.207342 |

Sources: [configuration](../transformer_runs/tfr_aenc_20261017_183814_062427/config.json), [metrics](../transformer_runs/tfr_aenc_20261017_183814_062427/reconstruction_metrics.csv).

#### 4.4.2. eval128_20261018

**Timestamp:** 2026-10-18 (time not recorded in folder name). Evaluates the October 17 autoencoder.

**Experiment:** Representation evaluation: trained and random encoder ridge probes.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 1, 4000 flux tokens + 1 CLS token(s). Positioning: learned absolute embeddings.

- checkpoint: [tfr_aenc_20261017_183814_062427/best_autoencoder.pt](../transformer_runs/tfr_aenc_20261017_183814_062427/best_autoencoder.pt).

**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false
  },
  "seed": 42,
  "random_encoder_seed": 42,
  "batch_size": 32,
  "smoke_test": false,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "feature_scaling": "StandardScaler fit on training embeddings only, per encoder",
  "selection": "mean validation MSE across three standardized targets",
  "alphas": [
    0.0001,
    0.001,
    0.01,
    0.1,
    1.0,
    10.0,
    100.0,
    1000.0
  ],
  "pca_fit_split": "train",
  "trained_probe": {
    "selected_alpha": 1.0
  },
  "random_probe": {
    "selected_alpha": 0.1
  }
}
```

**Test results:**

| Encoder | Target | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- |
| trained | Teff | 89.4812 | 139.178 | 0.969777 |
| trained | FeH | 0.151475 | 0.233721 | 0.867169 |
| trained | logg | 0.258941 | 0.384149 | 0.59602 |
| random | Teff | 237.928 | 343.635 | 0.815755 |
| random | FeH | 0.450227 | 0.570006 | 0.209935 |
| random | logg | 0.405071 | 0.577118 | 0.0882219 |

Sources: [configuration](../transformer_runs/eval128_20261018/evaluation_config.json), [metrics](../transformer_runs/eval128_20261018/representation_metrics.csv).

#### 4.4.3. tfr_aenc_fixedpe_20261018_200221_799936

**Timestamp:** 2026-10-18 20:02:21

**Experiment:** Spectrum reconstruction autoencoder.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 1, 4000 flux tokens + 1 CLS token(s). Positioning: fixed normalized coordinates with trainable projection.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": true
  },
  "seed": 42,
  "epochs": 100,
  "positioning": "fixed normalized coordinates with trainable projection",
  "batch_size": 32,
  "learning_rate": 0.0001,
  "log_every": 250,
  "weight_decay": 0.0001,
  "patience": 10,
  "device": "cuda",
  "precision": "cuda_fp16_amp",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "normalization": "prepared per-spectrum median; no additional normalization",
  "attention": "noncausal scaled_dot_product_attention; automatic backend selection",
  "normalization_order": "pre-norm blocks, final CLS LayerNorm",
  "activation": "GELU",
  "decoder_dimensions": [
    128,
    512,
    1024,
    4000
  ],
  "best_epoch": 44,
  "best_validation": {
    "MSE": 0.0040493774211412745,
    "MAE": 0.03591814545138112,
    "constant_MSE": 0.08054286723606353,
    "constant_MAE": 0.20646109788279166
  },
  "test_reconstruction": {
    "MSE": 0.0041467131436271525,
    "MAE": 0.03562814409974001,
    "constant_MSE": 0.08059082231611871,
    "constant_MAE": 0.20734246603923076
  },
  "peak_cuda_allocated_GiB": 2.936739921569824,
  "peak_cuda_reserved_GiB": 3.123046875,
  "epochs_completed": 54
}
```

**Test results:**

| split | method | MSE | MAE |
| --- | --- | --- | --- |
| test | autoencoder | 0.00414671 | 0.0356281 |
| test | constant_flux_1 | 0.0805908 | 0.207342 |

Sources: [configuration](../transformer_runs/tfr_aenc_fixedpe_20261018_200221_799936/config.json), [metrics](../transformer_runs/tfr_aenc_fixedpe_20261018_200221_799936/reconstruction_metrics.csv).

#### 4.4.4. tfr_aenc256x4_20261020_211742_472194

**Timestamp:** 2026-10-20 21:17:42

**Experiment:** Spectrum reconstruction autoencoder.

**Topology:** width 256, latent dimension 256, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 1, 4000 flux tokens + 1 CLS token(s). Positioning: learned absolute embeddings.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "d_model": 256,
    "latent_dim": 256,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false
  },
  "seed": 42,
  "epochs": 100,
  "positioning": "learned absolute embeddings",
  "batch_size": 32,
  "learning_rate": 0.0001,
  "log_every": 250,
  "weight_decay": 0.0001,
  "patience": 10,
  "device": "cuda",
  "precision": "cuda_fp16_amp",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "normalization": "prepared per-spectrum median; no additional normalization",
  "attention": "noncausal scaled_dot_product_attention; automatic backend selection",
  "normalization_order": "pre-norm blocks, final CLS LayerNorm",
  "activation": "GELU",
  "decoder_dimensions": [
    256,
    512,
    1024,
    4000
  ],
  "best_epoch": 47,
  "best_validation": {
    "MSE": 0.0034397680040873196,
    "MAE": 0.032656120288077566,
    "constant_MSE": 0.08054286723606353,
    "constant_MAE": 0.20646109788279166
  },
  "test_reconstruction": {
    "MSE": 0.0034702367428671205,
    "MAE": 0.03237014219395756,
    "constant_MSE": 0.08059082231611871,
    "constant_MAE": 0.20734246603923076
  },
  "peak_cuda_allocated_GiB": 4.395481109619141,
  "peak_cuda_reserved_GiB": 4.828125,
  "epochs_completed": 57
}
```

**Test results:**

| split | method | MSE | MAE |
| --- | --- | --- | --- |
| test | autoencoder | 0.00347024 | 0.0323701 |
| test | constant_flux_1 | 0.0805908 | 0.207342 |

Sources: [configuration](../transformer_runs/tfr_aenc256x4_20261020_211742_472194/config.json), [metrics](../transformer_runs/tfr_aenc256x4_20261020_211742_472194/reconstruction_metrics.csv).

#### 4.4.5. eval256_20261021_162709_644716

**Timestamp:** 2026-10-21 16:27:09

**Experiment:** Representation evaluation: trained and random encoder ridge probes.

**Topology:** width 256, latent dimension 256, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 1, 4000 flux tokens + 1 CLS token(s). Positioning: learned absolute embeddings.

- checkpoint: [tfr_aenc256x4_20261020_211742_472194/best_autoencoder.pt](../transformer_runs/tfr_aenc256x4_20261020_211742_472194/best_autoencoder.pt).

**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "d_model": 256,
    "latent_dim": 256,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false
  },
  "seed": 42,
  "random_encoder_seed": 42,
  "batch_size": 32,
  "smoke_test": false,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "feature_scaling": "StandardScaler fit on training embeddings only, per encoder",
  "selection": "mean validation MSE across three standardized targets",
  "alphas": [
    0.0001,
    0.001,
    0.01,
    0.1,
    1.0,
    10.0,
    100.0,
    1000.0
  ],
  "pca_fit_split": "train",
  "trained_probe": {
    "selected_alpha": 0.01
  },
  "random_probe": {
    "selected_alpha": 0.0001
  }
}
```

**Test results:**

| Encoder | Target | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- |
| trained | Teff | 112.492 | 178.239 | 0.950432 |
| trained | FeH | 0.208715 | 0.302877 | 0.776931 |
| trained | logg | 0.255841 | 0.389802 | 0.584044 |
| random | Teff | 225.365 | 329.633 | 0.830464 |
| random | FeH | 0.435904 | 0.557918 | 0.243088 |
| random | logg | 0.400764 | 0.569494 | 0.112153 |

Sources: [configuration](../transformer_runs/eval256_20261021_162709_644716/evaluation_config.json), [metrics](../transformer_runs/eval256_20261021_162709_644716/representation_metrics.csv).

## 5. Regression heads on pretrained encoders

### 5.1. Head attachment and frozen training

The reconstruction MLP is removed from the prediction path. The normalized CLS output of the pretrained encoder feeds a GELU MLP `D -> 64 -> 32 -> 3`, with linear outputs in the fixed order Teff, FeH, logg. Thus the head attaches after the encoder's final CLS LayerNorm, rather than to individual flux tokens or the reconstructed spectrum.

In frozen mode, embeddings are extracted with a fixed encoder and only the MLP is optimized. The width-128 and width-256 frozen runs use respective input widths 128 and 256, with the same 64 and 32 hidden widths. Their test standardized MSE values are 0.142898 and 0.224043 respectively. Encoding batch size and head-training batch size are separate saved settings.

### 5.2. Joint fine-tuning variation

Fine-tuning trains the pretrained encoder and the attached regression MLP together using stellar labels. Recorded rates are 0.00001 for the encoder and 0.001 for the head. The October 20 run explicitly initializes the MLP from the October 18 frozen-head checkpoint; the October 19 configuration does not record a source head checkpoint, so its initial head weights cannot be established from that field. Their test standardized MSE values are 0.101651 and 0.111678 respectively.

```mermaid
flowchart LR
    X["Spectrum"] --> ENC["Pretrained Transformer encoder"]
    ENC --> CLS["CLS output + final LayerNorm"]
    CLS --> H["GELU MLP: D to 64 to 32 to 3"]
    H --> Y["Teff, FeH, logg"]
    MODE["Frozen: update MLP only; fine-tuning: update encoder and MLP"] -.-> ENC
    MODE -.-> H
```

### 5.3. Regression-head experiment records

#### 5.3.1. tfr_rhead_20261018_184232_620871

**Timestamp:** 2026-10-18 18:42:32

**Experiment:** regression.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 1, 4000 flux tokens + 1 CLS token(s). Positioning: learned absolute embeddings.

- autoencoder checkpoint: [tfr_aenc_20261017_183814_062427/best_autoencoder.pt](../transformer_runs/tfr_aenc_20261017_183814_062427/best_autoencoder.pt).

**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false
  },
  "autoencoder_best_epoch": 76,
  "head_dimensions": [
    128,
    64,
    32,
    3
  ],
  "head_activation": "GELU",
  "head_type": "nonlinear_mlp",
  "seed": 42,
  "epochs": 100,
  "patience": 10,
  "encoding_batch_size": 32,
  "head_batch_size": 256,
  "learning_rate": 0.001,
  "weight_decay": 0.0001,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "latent_precision": "FP32 storage; CUDA FP16 encoding",
  "best_epoch": 55,
  "best_validation_standardized_MSE": 0.1430889920005829,
  "test_standardized_MSE": 0.14289823364392118,
  "encoder_unchanged": true,
  "epochs_completed": 65
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| frozen_transformer_mlp_head | Teff | K | 79.2115 | 125.931 | 0.975256 |
| frozen_transformer_mlp_head | FeH | dex | 0.12977 | 0.205367 | 0.897442 |
| frozen_transformer_mlp_head | logg | dex | 0.209221 | 0.330321 | 0.701303 |
| MLP_baseline | Teff | K | 56.7422 | 96.0716 | 0.985599 |
| MLP_baseline | FeH | dex | 0.0869383 | 0.148046 | 0.946703 |
| MLP_baseline | logg | dex | 0.130274 | 0.2303 | 0.854806 |

Sources: [configuration](../transformer_runs/tfr_rhead_20261018_184232_620871/regression_config.json), [metrics](../transformer_runs/tfr_rhead_20261018_184232_620871/test_metrics.csv).

#### 5.3.2. tfr_ftune_20261019_092533_380425

**Timestamp:** 2026-10-19 09:25:33

**Experiment:** fine tune.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 1, 4000 flux tokens + 1 CLS token(s). Positioning: learned absolute embeddings.

- autoencoder checkpoint: [tfr_aenc_20261017_183814_062427/best_autoencoder.pt](../transformer_runs/tfr_aenc_20261017_183814_062427/best_autoencoder.pt).
- No source head checkpoint is recorded; its initialization is not established by this configuration.

**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false
  },
  "training_mode": "fine_tune",
  "autoencoder_best_epoch": 76,
  "head_dimensions": [
    128,
    64,
    32,
    3
  ],
  "head_activation": "GELU",
  "head_type": "nonlinear_mlp",
  "seed": 42,
  "epochs": 100,
  "patience": 10,
  "encoding_batch_size": 32,
  "head_batch_size": 256,
  "learning_rate": 0.001,
  "weight_decay": 0.0001,
  "encoder_learning_rate": 1e-05,
  "max_grad_norm": 1.0,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "latent_precision": "online CUDA FP16 AMP; CPU FP32",
  "validation_reload_verified": true,
  "best_epoch": 37,
  "best_validation_standardized_MSE": 0.11071049811318158,
  "test_standardized_MSE": 0.111677515431229,
  "encoder_unchanged": false,
  "epochs_completed": 47
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| finetuned_transformer_mlp_head | Teff | K | 97.1376 | 141.29 | 0.968852 |
| finetuned_transformer_mlp_head | FeH | dex | 0.123248 | 0.190758 | 0.911515 |
| finetuned_transformer_mlp_head | logg | dex | 0.174409 | 0.278951 | 0.786982 |
| MLP_baseline | Teff | K | 56.7422 | 96.0716 | 0.985599 |
| MLP_baseline | FeH | dex | 0.0869383 | 0.148046 | 0.946703 |
| MLP_baseline | logg | dex | 0.130274 | 0.2303 | 0.854806 |

Sources: [configuration](../transformer_runs/tfr_ftune_20261019_092533_380425/regression_config.json), [metrics](../transformer_runs/tfr_ftune_20261019_092533_380425/test_metrics.csv).

#### 5.3.3. tfr_ftune-aenc-1017-1838-rhead1018-1842_20261020_085005_253897

**Timestamp:** 2026-10-20 08:50:05

**Experiment:** fine tune.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 1, 4000 flux tokens + 1 CLS token(s). Positioning: learned absolute embeddings.

- autoencoder checkpoint: [tfr_aenc_20261017_183814_062427/best_autoencoder.pt](../transformer_runs/tfr_aenc_20261017_183814_062427/best_autoencoder.pt).
- head checkpoint: [tfr_rhead_20261018_184232_620871/best_regression_head.pt](../transformer_runs/tfr_rhead_20261018_184232_620871/best_regression_head.pt).

**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false
  },
  "training_mode": "fine_tune",
  "autoencoder_best_epoch": 76,
  "head_dimensions": [
    128,
    64,
    32,
    3
  ],
  "head_activation": "GELU",
  "head_type": "nonlinear_mlp",
  "seed": 42,
  "epochs": 100,
  "patience": 10,
  "encoding_batch_size": 32,
  "head_batch_size": 256,
  "learning_rate": 0.001,
  "weight_decay": 0.0001,
  "encoder_learning_rate": 1e-05,
  "max_grad_norm": 1.0,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "latent_precision": "online CUDA FP16 AMP; CPU FP32",
  "validation_reload_verified": true,
  "best_epoch": 58,
  "best_validation_standardized_MSE": 0.10476309779948223,
  "test_standardized_MSE": 0.10165086980239871,
  "encoder_unchanged": false,
  "epochs_completed": 68
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| finetuned_transformer_mlp_head | Teff | K | 83.7996 | 126.886 | 0.97488 |
| finetuned_transformer_mlp_head | FeH | dex | 0.117408 | 0.182395 | 0.919104 |
| finetuned_transformer_mlp_head | logg | dex | 0.165687 | 0.26814 | 0.803173 |
| MLP_baseline | Teff | K | 56.7422 | 96.0716 | 0.985599 |
| MLP_baseline | FeH | dex | 0.0869383 | 0.148046 | 0.946703 |
| MLP_baseline | logg | dex | 0.130274 | 0.2303 | 0.854806 |

Sources: [configuration](../transformer_runs/tfr_ftune-aenc-1017-1838-rhead1018-1842_20261020_085005_253897/regression_config.json), [metrics](../transformer_runs/tfr_ftune-aenc-1017-1838-rhead1018-1842_20261020_085005_253897/test_metrics.csv).

#### 5.3.4. tfr_rhead256_20261021_164508_324466

**Timestamp:** 2026-10-21 16:45:08

**Experiment:** frozen.

**Topology:** width 256, latent dimension 256, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 1, 4000 flux tokens + 1 CLS token(s). Positioning: learned absolute embeddings.

- autoencoder checkpoint: [tfr_aenc256x4_20261020_211742_472194/best_autoencoder.pt](../transformer_runs/tfr_aenc256x4_20261020_211742_472194/best_autoencoder.pt).

**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "d_model": 256,
    "latent_dim": 256,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false
  },
  "training_mode": "frozen",
  "autoencoder_best_epoch": 47,
  "head_dimensions": [
    256,
    64,
    32,
    3
  ],
  "head_activation": "GELU",
  "head_type": "nonlinear_mlp",
  "seed": 42,
  "epochs": 100,
  "patience": 10,
  "encoding_batch_size": 32,
  "head_batch_size": 256,
  "learning_rate": 0.001,
  "weight_decay": 0.0001,
  "encoder_learning_rate": 1e-05,
  "max_grad_norm": 1.0,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "latent_precision": "FP32 storage; CUDA FP16 encoding",
  "best_epoch": 58,
  "best_validation_standardized_MSE": 0.22460546520663865,
  "test_standardized_MSE": 0.22404324470043055,
  "encoder_unchanged": true,
  "epochs_completed": 68
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| frozen_transformer_mlp_head | Teff | K | 121.674 | 180.68 | 0.949064 |
| frozen_transformer_mlp_head | FeH | dex | 0.220781 | 0.315764 | 0.757546 |
| frozen_transformer_mlp_head | logg | dex | 0.240769 | 0.369512 | 0.626219 |
| MLP_baseline | Teff | K | 56.7422 | 96.0716 | 0.985599 |
| MLP_baseline | FeH | dex | 0.0869383 | 0.148046 | 0.946703 |
| MLP_baseline | logg | dex | 0.130274 | 0.2303 | 0.854806 |

Sources: [configuration](../transformer_runs/tfr_rhead256_20261021_164508_324466/regression_config.json), [metrics](../transformer_runs/tfr_rhead256_20261021_164508_324466/test_metrics.csv).

## 6. Supervised Transformer regressor (STR): structures

### 6.1. End-to-end supervised model

STR uses the same encoder block family with random initialization and a supervised regression loss. It does not load autoencoder weights. The script calls this `SupervisedTransformer` in [train_stellar_streg.py](train_stellar_streg.py). All encoder, embedding, CLS and output-head parameters are trained jointly using mean MSE across the three standardized targets. Physical outputs are recovered using the saved training target scales and means: `y = y_standardized * y_scale + y_mean`.

### 6.2. One CLS and one shared MLP

A single normalized CLS vector feeds `D -> 64 -> 32 -> 3`. All targets share both the summary vector and MLP hidden layers. This is the first STR run on October 21.

```mermaid
flowchart LR
    X["Spectrum"] --> E["Flux tokens + 1 CLS + positions"]
    E --> T["Transformer stack"]
    T --> C["1 CLS + LayerNorm: B x D"]
    C --> H["Shared GELU MLP: D to 64 to 32 to 3"]
    H --> Y["Teff, FeH, logg"]
```

### 6.3. One CLS and three independent MLPs

The same CLS vector is supplied to three separate `D -> 64 -> 32 -> 1` GELU MLPs. Each head predicts one target, while the summary representation and Transformer remain shared. This structure is used by the October 22 experiments, including the patch-size and width comparisons.

```mermaid
flowchart LR
    X["Flux tokens + 1 CLS + positions"] --> T["Shared Transformer stack"]
    T --> C["1 normalized CLS vector"]
    C --> HT["MLP Teff: D to 64 to 32 to 1"]
    C --> HF["MLP FeH: D to 64 to 32 to 1"]
    C --> HG["MLP logg: D to 64 to 32 to 1"]
    HT --> Y["Concatenate: Teff, FeH, logg"]
    HF --> Y
    HG --> Y
```

### 6.4. Three CLS tokens and three independent MLPs

Three learned CLS tokens participate in the same attention sequence as the flux patches. Final LayerNorm is applied to their outputs. CLS 0 feeds the Teff MLP, CLS 1 the FeH MLP, and CLS 2 the logg MLP. The summaries are target-specific, but all tokens still interact through the shared Transformer stack. They are not three independent encoders. The encoder returns `(B,3,D)` and the concatenated prediction has shape `(B,3)`.

```mermaid
flowchart LR
    X["Spectrum patches"] --> E["Linear patch embedding"]
    E --> SEQ["Prepend CLS 0, CLS 1, CLS 2; add positions"]
    SEQ --> T["Shared Transformer stack: all tokens interact"]
    T --> C0["Normalized CLS 0"]
    T --> C1["Normalized CLS 1"]
    T --> C2["Normalized CLS 2"]
    C0 --> HT["MLP Teff: D to 64 to 32 to 1"]
    C1 --> HF["MLP FeH: D to 64 to 32 to 1"]
    C2 --> HG["MLP logg: D to 64 to 32 to 1"]
    HT --> Y["Concatenate: Teff, FeH, logg"]
    HF --> Y
    HG --> Y
```

## 7. STR as the primary Transformer model

### 7.1. Primary topology and training configuration

STR is the primary Transformer implementation for direct stellar-parameter prediction in this document. Autoencoder reconstruction, linear probes and pretrained-head models provide the preceding exploratory approaches. Among saved completed STR runs, the lowest validation standardized MSE is 0.0771221 for the three-CLS, three-MLP model with patch size 50, width 128, four layers, four attention heads, feed-forward width 512, dropout 0.1 and learned positions. Its test standardized MSE is 0.0756402.

This model processes 80 flux patches plus three CLS tokens, giving sequence shape `(B,83,128)`. Its three MLPs each use `128 -> 64 -> 32 -> 1`. The recorded training configuration uses AdamW, batch size 32, learning rate 0.0001, weight decay 0.0001, gradient norm clipping at 1.0, maximum 200 epochs and early-stopping patience 20. ReduceLROnPlateau monitors validation standardized MSE with factor 0.5, patience 5, relative threshold 0 and minimum LR ratio 0.01 (minimum rate 0.000001). The best checkpoint is epoch 64; training ends at epoch 84.

### 7.2. Complete STR variation matrix

Each row below is one recorded run, in chronological order. `P` is patch size, `D` is embedding width, `L` is block count, `A` is attention-head count, and `F` is feed-forward width. All output MLPs have hidden widths 64 and 32. All these runs use learned positions and dropout 0.1. A dash denotes an unavailable saved outcome at the time this document was updated.

| Run | CLS / MLPs | P | D | L | A | F | LR policy | Seed | Best epoch | Validation MSE | Test MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tfr_streg_20261021_211401_713181 | 1 / 1 | 1 | 128 | 4 | 4 | 512 | fixed | 42 | 33 | 0.116274 | 0.116955 |
| tfr_streg_3heads_20261022_084634_127322 | 1 / 3 | 1 | 128 | 4 | 4 | 512 | fixed | 42 | 66 | 0.0865598 | 0.0833877 |
| tfr_streg_3heads_p20_20261022_181831_912369 | 1 / 3 | 20 | 128 | 4 | 4 | 512 | fixed | 42 | 53 | 0.086309 | 0.0822302 |
| tfr_streg_3heads_p50_20261022_194347_843708 | 1 / 3 | 50 | 128 | 4 | 4 | 512 | fixed | 42 | 25 | 0.0953621 | 0.093908 |
| tfr_streg_3heads_p10_20261022_203240_620235 | 1 / 3 | 10 | 128 | 4 | 4 | 512 | fixed | 42 | 43 | 0.0889241 | 0.0865485 |
| tfr_streg_3heads_p20_20261022_211304_729691 | 1 / 3 | 20 | 256 | 4 | 4 | 1024 | fixed | 42 | 30 | 0.0982859 | 0.098493 |
| tfr_streg_3cls_3heads_p20_20261024_100608_332513 | 3 / 3 | 20 | 128 | 4 | 4 | 512 | fixed | 42 | 47 | 0.0839954 | 0.079217 |
| tfr_streg_3cls_3heads_p20_alr_20261024_110749_820596 | 3 / 3 | 20 | 128 | 4 | 4 | 512 | plateau | 42 | 76 | 0.0801528 | 0.0765504 |
| tfr_streg_3cls_3heads_p10_alr_20261024_121005_587246 | 3 / 3 | 10 | 128 | 4 | 4 | 512 | plateau | 42 | 78 | 0.0800012 | 0.0759899 |
| tfr_streg_3cls_3heads_p50_alr_20261024_131603_371438 | 3 / 3 | 50 | 128 | 4 | 4 | 512 | plateau | 42 | 64 | 0.0771221 | 0.0756402 |
| tfr_streg_3cls_3heads_p50_L6_alr_20261024_141435_741690 | 3 / 3 | 50 | 128 | 6 | 4 | 512 | plateau | 42 | 51 | 0.0794817 | 0.0786808 |
| tfr_streg_3cls_3heads_p50_AH8_alr_20261024_153005_638560 | 3 / 3 | 50 | 128 | 4 | 8 | 512 | plateau | 42 | 36 | 0.0915665 | 0.0874189 |
| tfr_streg_3cls_3heads_p50_SEED42_alr_20261024_172957_392570 | 3 / 3 | 50 | 128 | 4 | 4 | 512 | plateau | 42 | 64 | 0.0771221 | 0.0756402 |
| tfr_streg_3cls_3heads_p50_SEED123_alr_20261024_182709_689181 | 3 / 3 | 50 | 128 | 4 | 4 | 512 | plateau | 123 | 92 | 0.084812 | 0.0840627 |
| tfr_streg_3cls_3heads_p50_SEED555_alr_20261024_194315_198086 | 3 / 3 | 50 | 128 | 4 | 4 | 512 | plateau | 555 | ? | ? | ? |

### 7.3. Interpretation of the STR variations

The initial single-CLS shared-MLP STR records test standardized MSE 0.116955. The scalar-token single-CLS model with three MLPs records 0.0833877. Within the October 22 patched single-CLS runs, patch size 20 at width 128 records 0.0822302, compared with 0.0939080 for patch size 50, 0.0865485 for patch size 10, and 0.0984930 for patch size 20 at width 256. The width-256 run also increases feed-forward width to 1,024, so it changes more than embedding width.

For three CLS tokens at patch size 20, fixed learning rate records test standardized MSE 0.0792170 and plateau scheduling records 0.0765504. With scheduling, patch size 10 records 0.0759899 and patch size 50 records 0.0756402. The small difference between these patch sizes is a saved-run observation, without repeated-seed evidence establishing a general ranking.

At patch size 50, increasing depth to six layers records 0.0786808; increasing attention heads to eight records 0.0874189. The seed-123 run records 0.0840627. The 13:16 and 17:29 seed-42 runs have identical saved metrics and should not be counted as independent seed trials. The seed-555 record has no saved final outcome in the preserved inventory. Configuration changes and unequal training durations limit causal conclusions about individual architectural choices.

### 7.4. Metrics, splits and baseline interpretation

The prepared dataset contains 51,421 spectra split into 35,000 training, 5,000 validation and 11,421 test rows. Training target means and scales are reused for validation, testing and inverse scaling. Reported Teff errors use K; FeH and logg use dex. Mean standardized MSE permits a joint three-target comparison, while per-target MAE, RMSE and R2 remain necessary to understand individual outputs.

Earlier saved MLP baseline rows give MAE approximately `(56.7422 K, 0.0869383 dex, 0.130274 dex)`. October 24 tables instead give `(52.485 K, 0.085 dex, 0.126 dex)` with unavailable RMSE (`nan`). The historical rows below reproduce these differing records. The selected STR's test MAE is `(59.5650 K, 0.100526 dex, 0.130159 dex)`; its lowest joint error among STR runs does not imply an improvement over the reported MLP baseline on every target.

### 7.5. STR experiment records

Exact configurations and available results follow, ordered by run-name timestamp.

#### 7.5.1. tfr_streg_20261021_211401_713181

**Timestamp:** 2026-10-21 21:14:01

**Experiment:** supervised transformer regressor.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 1, 4000 flux tokens + 1 CLS token(s). Positioning: learned absolute embeddings.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false
  },
  "method": "supervised_transformer_regressor",
  "initialization": "random; joint supervised training",
  "head_dimensions": [
    128,
    64,
    32,
    3
  ],
  "head_activation": "GELU",
  "seed": 42,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "joint_gradients_and_updates_verified": true,
  "validation_reload_verified": true,
  "cuda_peak_allocated_bytes": 3081544192,
  "cuda_peak_reserved_bytes": 3328180224,
  "best_epoch": 33,
  "best_validation_standardized_MSE": 0.11627414451459167,
  "test_standardized_MSE": 0.11695483482583317,
  "epochs_completed": 43,
  "run_wall_seconds": 14566.594210500014,
  "training_config": {
    "device": "cuda",
    "batch_size": 32,
    "seed": 42,
    "smoke_test": false,
    "epochs": 100,
    "patience": 10,
    "learning_rate": 0.0001,
    "weight_decay": 0.0001,
    "max_grad_norm": 1.0,
    "d_model": 128,
    "n_heads": 4,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "log_every": 250
  }
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| supervised_transformer_regressor | Teff | K | 72.5878 | 114.323 | 0.979608 |
| supervised_transformer_regressor | FeH | dex | 0.138475 | 0.20159 | 0.90118 |
| supervised_transformer_regressor | logg | dex | 0.179582 | 0.289448 | 0.770649 |
| MLP_baseline | Teff | K | 56.7422 | 96.0716 | 0.985599 |
| MLP_baseline | FeH | dex | 0.0869383 | 0.148046 | 0.946703 |
| MLP_baseline | logg | dex | 0.130274 | 0.2303 | 0.854806 |

Sources: [configuration](../transformer_runs/tfr_streg_20261021_211401_713181/regression_config.json), [metrics](../transformer_runs/tfr_streg_20261021_211401_713181/test_metrics.csv).

#### 7.5.2. tfr_streg_3heads_20261022_084634_127322

**Timestamp:** 2026-10-22 08:46:34

**Experiment:** supervised transformer 3heads.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 1, 4000 flux tokens + 1 CLS token(s). Positioning: learned absolute embeddings.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false
  },
  "method": "supervised_transformer_3heads",
  "initialization": "random; joint supervised training",
  "head_dimensions": [
    128,
    64,
    32,
    1
  ],
  "head_count": 3,
  "head_activation": "GELU",
  "seed": 42,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "joint_gradients_and_updates_verified": true,
  "validation_reload_verified": true,
  "cuda_peak_allocated_bytes": 3081888256,
  "cuda_peak_reserved_bytes": 3328180224,
  "best_epoch": 66,
  "best_validation_standardized_MSE": 0.08655977535963014,
  "test_standardized_MSE": 0.083387728566039,
  "epochs_completed": 76,
  "run_wall_seconds": 26159.514581799973,
  "training_config": {
    "device": "cuda",
    "batch_size": 32,
    "seed": 42,
    "smoke_test": false,
    "three_mlps": true,
    "epochs": 100,
    "patience": 10,
    "learning_rate": 0.0001,
    "weight_decay": 0.0001,
    "max_grad_norm": 1.0,
    "d_model": 128,
    "n_heads": 4,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "log_every": 250
  }
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| supervised_transformer_3heads | Teff | K | 72.4274 | 109.686 | 0.981228 |
| supervised_transformer_3heads | FeH | dex | 0.108911 | 0.168451 | 0.931 |
| supervised_transformer_3heads | logg | dex | 0.141298 | 0.24227 | 0.83932 |
| MLP_baseline | Teff | K | 56.7422 | 96.0716 | 0.985599 |
| MLP_baseline | FeH | dex | 0.0869383 | 0.148046 | 0.946703 |
| MLP_baseline | logg | dex | 0.130274 | 0.2303 | 0.854806 |

Sources: [configuration](../transformer_runs/tfr_streg_3heads_20261022_084634_127322/regression_config.json), [metrics](../transformer_runs/tfr_streg_3heads_20261022_084634_127322/test_metrics.csv).

#### 7.5.3. tfr_streg_3heads_p20_20261022_181831_912369

**Timestamp:** 2026-10-22 18:18:31

**Experiment:** supervised transformer 3heads.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 20, 200 flux tokens + 1 CLS token(s). Positioning: learned absolute embeddings.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "patch_size": 20,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false
  },
  "method": "supervised_transformer_3heads",
  "initialization": "random; joint supervised training",
  "patch_size": 20,
  "num_patches": 200,
  "sequence_length": 201,
  "head_dimensions": [
    128,
    64,
    32,
    1
  ],
  "head_count": 3,
  "head_activation": "GELU",
  "seed": 42,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "joint_gradients_and_updates_verified": true,
  "validation_reload_verified": true,
  "cuda_peak_allocated_bytes": 192577536,
  "cuda_peak_reserved_bytes": 239075328,
  "best_epoch": 53,
  "best_validation_standardized_MSE": 0.08630899194714199,
  "test_standardized_MSE": 0.0822302163888253,
  "epochs_completed": 63,
  "run_wall_seconds": 2204.360172100016,
  "training_config": {
    "device": "cuda",
    "batch_size": 32,
    "seed": 42,
    "smoke_test": false,
    "three_mlps": true,
    "epochs": 100,
    "patience": 10,
    "learning_rate": 0.0001,
    "weight_decay": 0.0001,
    "max_grad_norm": 1.0,
    "patch_size": 20,
    "d_model": 128,
    "n_heads": 4,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "log_every": 250
  }
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| supervised_transformer_3heads | Teff | K | 67.0979 | 110.414 | 0.980978 |
| supervised_transformer_3heads | FeH | dex | 0.103301 | 0.165286 | 0.933568 |
| supervised_transformer_3heads | logg | dex | 0.14469 | 0.241417 | 0.840451 |
| MLP_baseline | Teff | K | 56.7422 | 96.0716 | 0.985599 |
| MLP_baseline | FeH | dex | 0.0869383 | 0.148046 | 0.946703 |
| MLP_baseline | logg | dex | 0.130274 | 0.2303 | 0.854806 |

Sources: [configuration](../transformer_runs/tfr_streg_3heads_p20_20261022_181831_912369/regression_config.json), [metrics](../transformer_runs/tfr_streg_3heads_p20_20261022_181831_912369/test_metrics.csv).

#### 7.5.4. tfr_streg_3heads_p50_20261022_194347_843708

**Timestamp:** 2026-10-22 19:43:47

**Experiment:** supervised transformer 3heads.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 50, 80 flux tokens + 1 CLS token(s). Positioning: learned absolute embeddings.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "patch_size": 50,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false
  },
  "method": "supervised_transformer_3heads",
  "initialization": "random; joint supervised training",
  "patch_size": 50,
  "num_patches": 80,
  "sequence_length": 81,
  "head_dimensions": [
    128,
    64,
    32,
    1
  ],
  "head_count": 3,
  "head_activation": "GELU",
  "seed": 42,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "joint_gradients_and_updates_verified": true,
  "validation_reload_verified": true,
  "cuda_peak_allocated_bytes": 95437824,
  "cuda_peak_reserved_bytes": 121634816,
  "best_epoch": 25,
  "best_validation_standardized_MSE": 0.09536212338833959,
  "test_standardized_MSE": 0.09390803584383925,
  "epochs_completed": 35,
  "run_wall_seconds": 1138.6677930000005,
  "training_config": {
    "device": "cuda",
    "batch_size": 32,
    "seed": 42,
    "smoke_test": false,
    "three_mlps": true,
    "epochs": 100,
    "patience": 10,
    "learning_rate": 0.0001,
    "weight_decay": 0.0001,
    "max_grad_norm": 1.0,
    "patch_size": 50,
    "d_model": 128,
    "n_heads": 4,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "log_every": 250
  }
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| supervised_transformer_3heads | Teff | K | 75.1589 | 116.811 | 0.97871 |
| supervised_transformer_3heads | FeH | dex | 0.114932 | 0.179383 | 0.921753 |
| supervised_transformer_3heads | logg | dex | 0.152849 | 0.256603 | 0.819746 |
| MLP_baseline | Teff | K | 56.7422 | 96.0716 | 0.985599 |
| MLP_baseline | FeH | dex | 0.0869383 | 0.148046 | 0.946703 |
| MLP_baseline | logg | dex | 0.130274 | 0.2303 | 0.854806 |

Sources: [configuration](../transformer_runs/tfr_streg_3heads_p50_20261022_194347_843708/regression_config.json), [metrics](../transformer_runs/tfr_streg_3heads_p50_20261022_194347_843708/test_metrics.csv).

#### 7.5.5. tfr_streg_3heads_p10_20261022_203240_620235

**Timestamp:** 2026-10-22 20:32:40

**Experiment:** supervised transformer 3heads.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 10, 400 flux tokens + 1 CLS token(s). Positioning: learned absolute embeddings.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "patch_size": 10,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false
  },
  "method": "supervised_transformer_3heads",
  "initialization": "random; joint supervised training",
  "patch_size": 10,
  "num_patches": 400,
  "sequence_length": 401,
  "head_dimensions": [
    128,
    64,
    32,
    1
  ],
  "head_count": 3,
  "head_activation": "GELU",
  "seed": 42,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "joint_gradients_and_updates_verified": true,
  "validation_reload_verified": true,
  "cuda_peak_allocated_bytes": 346592256,
  "cuda_peak_reserved_bytes": 438304768,
  "best_epoch": 43,
  "best_validation_standardized_MSE": 0.08892413616672844,
  "test_standardized_MSE": 0.08654849150075264,
  "epochs_completed": 53,
  "run_wall_seconds": 1624.1422374999383,
  "training_config": {
    "device": "cuda",
    "batch_size": 32,
    "seed": 42,
    "smoke_test": false,
    "three_mlps": true,
    "epochs": 100,
    "patience": 10,
    "learning_rate": 0.0001,
    "weight_decay": 0.0001,
    "max_grad_norm": 1.0,
    "patch_size": 10,
    "d_model": 128,
    "n_heads": 4,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "log_every": 250
  }
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| supervised_transformer_3heads | Teff | K | 69.6415 | 109.583 | 0.981263 |
| supervised_transformer_3heads | FeH | dex | 0.115386 | 0.175059 | 0.92548 |
| supervised_transformer_3heads | logg | dex | 0.148482 | 0.245214 | 0.835392 |
| MLP_baseline | Teff | K | 56.7422 | 96.0716 | 0.985599 |
| MLP_baseline | FeH | dex | 0.0869383 | 0.148046 | 0.946703 |
| MLP_baseline | logg | dex | 0.130274 | 0.2303 | 0.854806 |

Sources: [configuration](../transformer_runs/tfr_streg_3heads_p10_20261022_203240_620235/regression_config.json), [metrics](../transformer_runs/tfr_streg_3heads_p10_20261022_203240_620235/test_metrics.csv).

#### 7.5.6. tfr_streg_3heads_p20_20261022_211304_729691

**Timestamp:** 2026-10-22 21:13:04

**Experiment:** supervised transformer 3heads.

**Topology:** width 256, latent dimension 256, 4 layers, 4 attention heads, feed-forward dimension 1024, dropout 0.1; patch size 20, 200 flux tokens + 1 CLS token(s). Positioning: learned absolute embeddings.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "patch_size": 20,
    "d_model": 256,
    "latent_dim": 256,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 1024,
    "dropout": 0.1,
    "use_fixed_positioning": false
  },
  "method": "supervised_transformer_3heads",
  "initialization": "random; joint supervised training",
  "patch_size": 20,
  "num_patches": 200,
  "sequence_length": 201,
  "head_dimensions": [
    256,
    64,
    32,
    1
  ],
  "head_count": 3,
  "head_activation": "GELU",
  "seed": 42,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "joint_gradients_and_updates_verified": true,
  "validation_reload_verified": true,
  "cuda_peak_allocated_bytes": 380745728,
  "cuda_peak_reserved_bytes": 486539264,
  "best_epoch": 30,
  "best_validation_standardized_MSE": 0.09828593726075593,
  "test_standardized_MSE": 0.09849304134504143,
  "epochs_completed": 40,
  "run_wall_seconds": 1374.3397119999863,
  "training_config": {
    "device": "cuda",
    "batch_size": 32,
    "seed": 42,
    "smoke_test": false,
    "three_mlps": true,
    "epochs": 100,
    "patience": 10,
    "learning_rate": 0.0001,
    "weight_decay": 0.0001,
    "max_grad_norm": 1.0,
    "patch_size": 20,
    "d_model": 256,
    "n_heads": 4,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "log_every": 250
  }
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| supervised_transformer_3heads | Teff | K | 84.408 | 127.036 | 0.97482 |
| supervised_transformer_3heads | FeH | dex | 0.118091 | 0.183608 | 0.918024 |
| supervised_transformer_3heads | logg | dex | 0.165849 | 0.26083 | 0.813759 |
| MLP_baseline | Teff | K | 56.7422 | 96.0716 | 0.985599 |
| MLP_baseline | FeH | dex | 0.0869383 | 0.148046 | 0.946703 |
| MLP_baseline | logg | dex | 0.130274 | 0.2303 | 0.854806 |

Sources: [configuration](../transformer_runs/tfr_streg_3heads_p20_20261022_211304_729691/regression_config.json), [metrics](../transformer_runs/tfr_streg_3heads_p20_20261022_211304_729691/test_metrics.csv).

#### 7.5.7. tfr_streg_3cls_3heads_p20_20261024_100608_332513

**Timestamp:** 2026-10-24 10:06:08

**Experiment:** supervised transformer 3cls 3heads.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 20, 200 flux tokens + 3 CLS token(s). Positioning: learned absolute embeddings.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "patch_size": 20,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "num_cls_tokens": 3
  },
  "method": "supervised_transformer_3cls_3heads",
  "initialization": "random; joint supervised training",
  "patch_size": 20,
  "num_patches": 200,
  "sequence_length": 203,
  "num_cls_tokens": 3,
  "d_model": 128,
  "n_heads": 4,
  "n_layers": 4,
  "learning_rate": 0.0001,
  "batch_size": 32,
  "head_dimensions": [
    128,
    64,
    32,
    1
  ],
  "head_count": 3,
  "head_activation": "GELU",
  "seed": 42,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "joint_gradients_and_updates_verified": true,
  "validation_reload_verified": true,
  "cuda_peak_allocated_bytes": 198768640,
  "cuda_peak_reserved_bytes": 236978176,
  "best_epoch": 47,
  "best_validation_standardized_MSE": 0.08399541992520819,
  "test_standardized_MSE": 0.07921697499555046,
  "epochs_completed": 57,
  "run_wall_seconds": 2050.500431900029,
  "training_config": {
    "device": "cuda",
    "batch_size": 32,
    "seed": 42,
    "smoke_test": false,
    "three_mlps": true,
    "three_clss": true,
    "epochs": 100,
    "patience": 10,
    "learning_rate": 0.0001,
    "weight_decay": 0.0001,
    "max_grad_norm": 1.0,
    "patch_size": 20,
    "d_model": 128,
    "n_heads": 4,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "log_every": 250
  }
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| supervised_transformer_3cls_3heads | Teff | K | 65.6361 | 108.944 | 0.981481 |
| supervised_transformer_3cls_3heads | FeH | dex | 0.100646 | 0.161017 | 0.936955 |
| supervised_transformer_3cls_3heads | logg | dex | 0.139119 | 0.237538 | 0.845536 |
| MLP_baseline | Teff | K | 52.485 | nan | 0.987 |
| MLP_baseline | FeH | dex | 0.085 | nan | 0.945 |
| MLP_baseline | logg | dex | 0.126 | nan | 0.86 |

Sources: [configuration](../transformer_runs/tfr_streg_3cls_3heads_p20_20261024_100608_332513/regression_config.json), [metrics](../transformer_runs/tfr_streg_3cls_3heads_p20_20261024_100608_332513/test_metrics.csv).

#### 7.5.8. tfr_streg_3cls_3heads_p20_alr_20261024_110749_820596

**Timestamp:** 2026-10-24 11:07:49

**Experiment:** supervised transformer 3cls 3heads.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 20, 200 flux tokens + 3 CLS token(s). Positioning: learned absolute embeddings.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "patch_size": 20,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "num_cls_tokens": 3
  },
  "method": "supervised_transformer_3cls_3heads",
  "initialization": "random; joint supervised training",
  "patch_size": 20,
  "num_patches": 200,
  "sequence_length": 203,
  "num_cls_tokens": 3,
  "d_model": 128,
  "n_heads": 4,
  "n_layers": 4,
  "learning_rate": 0.0001,
  "batch_size": 32,
  "head_dimensions": [
    128,
    64,
    32,
    1
  ],
  "head_count": 3,
  "head_activation": "GELU",
  "seed": 42,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "adaptive_lr": true,
  "lr_scheduler": "ReduceLROnPlateau",
  "lr_factor": 0.5,
  "lr_patience": 5,
  "lr_threshold": 0.0,
  "lr_threshold_mode": "rel",
  "lr_cooldown": 0,
  "min_lr_ratio": 0.01,
  "lr_monitor": "validation_standardized_MSE",
  "initial_learning_rates": [
    0.0001
  ],
  "minimum_learning_rates": [
    1.0000000000000002e-06
  ],
  "min_lr": 1.0000000000000002e-06,
  "initial_learning_rate": 0.0001,
  "joint_gradients_and_updates_verified": true,
  "best_epoch_learning_rates": [
    6.25e-06
  ],
  "final_learning_rates": [
    1.0000000000000002e-06
  ],
  "final_learning_rate": 1.0000000000000002e-06,
  "validation_reload_verified": true,
  "cuda_peak_allocated_bytes": 198768640,
  "cuda_peak_reserved_bytes": 236978176,
  "best_epoch": 76,
  "best_validation_standardized_MSE": 0.08015284005197829,
  "test_standardized_MSE": 0.07655040789743069,
  "epochs_completed": 96,
  "run_wall_seconds": 3421.1706703000236,
  "training_config": {
    "device": "cuda",
    "batch_size": 32,
    "seed": 42,
    "smoke_test": false,
    "three_mlps": true,
    "three_clss": true,
    "epochs": 200,
    "patience": 20,
    "learning_rate": 0.0001,
    "lr_scheduler": "plateau",
    "lr_factor": 0.5,
    "lr_patience": 5,
    "min_lr_ratio": 0.01,
    "lr_threshold": 0.0,
    "weight_decay": 0.0001,
    "max_grad_norm": 1.0,
    "patch_size": 20,
    "d_model": 128,
    "n_heads": 4,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "log_every": 250
  }
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| supervised_transformer_3cls_3heads | Teff | K | 61.1899 | 104.087 | 0.983096 |
| supervised_transformer_3cls_3heads | FeH | dex | 0.0958871 | 0.157777 | 0.939467 |
| supervised_transformer_3cls_3heads | logg | dex | 0.13428 | 0.2346 | 0.849334 |
| MLP_baseline | Teff | K | 52.485 | nan | 0.987 |
| MLP_baseline | FeH | dex | 0.085 | nan | 0.945 |
| MLP_baseline | logg | dex | 0.126 | nan | 0.86 |

Sources: [configuration](../transformer_runs/tfr_streg_3cls_3heads_p20_alr_20261024_110749_820596/regression_config.json), [metrics](../transformer_runs/tfr_streg_3cls_3heads_p20_alr_20261024_110749_820596/test_metrics.csv).

#### 7.5.9. tfr_streg_3cls_3heads_p10_alr_20261024_121005_587246

**Timestamp:** 2026-10-24 12:10:05

**Experiment:** supervised transformer 3cls 3heads.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 10, 400 flux tokens + 3 CLS token(s). Positioning: learned absolute embeddings.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "patch_size": 10,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "num_cls_tokens": 3
  },
  "method": "supervised_transformer_3cls_3heads",
  "initialization": "random; joint supervised training",
  "patch_size": 10,
  "num_patches": 400,
  "sequence_length": 403,
  "num_cls_tokens": 3,
  "d_model": 128,
  "n_heads": 4,
  "n_layers": 4,
  "learning_rate": 0.0001,
  "batch_size": 32,
  "head_dimensions": [
    128,
    64,
    32,
    1
  ],
  "head_count": 3,
  "head_activation": "GELU",
  "seed": 42,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "adaptive_lr": true,
  "lr_scheduler": "ReduceLROnPlateau",
  "lr_factor": 0.5,
  "lr_patience": 5,
  "lr_threshold": 0.0,
  "lr_threshold_mode": "rel",
  "lr_cooldown": 0,
  "min_lr_ratio": 0.01,
  "lr_monitor": "validation_standardized_MSE",
  "initial_learning_rates": [
    0.0001
  ],
  "minimum_learning_rates": [
    1.0000000000000002e-06
  ],
  "min_lr": 1.0000000000000002e-06,
  "initial_learning_rate": 0.0001,
  "joint_gradients_and_updates_verified": true,
  "best_epoch_learning_rates": [
    6.25e-06
  ],
  "final_learning_rates": [
    1.0000000000000002e-06
  ],
  "final_learning_rate": 1.0000000000000002e-06,
  "validation_reload_verified": true,
  "cuda_peak_allocated_bytes": 347819008,
  "cuda_peak_reserved_bytes": 438304768,
  "best_epoch": 78,
  "best_validation_standardized_MSE": 0.08000124428602849,
  "test_standardized_MSE": 0.07598985561989845,
  "epochs_completed": 98,
  "run_wall_seconds": 3480.7797860000283,
  "training_config": {
    "device": "cuda",
    "batch_size": 32,
    "seed": 42,
    "smoke_test": false,
    "three_mlps": true,
    "three_clss": true,
    "epochs": 200,
    "patience": 20,
    "learning_rate": 0.0001,
    "lr_scheduler": "plateau",
    "lr_factor": 0.5,
    "lr_patience": 5,
    "min_lr_ratio": 0.01,
    "lr_threshold": 0.0,
    "weight_decay": 0.0001,
    "max_grad_norm": 1.0,
    "patch_size": 10,
    "d_model": 128,
    "n_heads": 4,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "log_every": 250
  }
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| supervised_transformer_3cls_3heads | Teff | K | 63.6513 | 107.278 | 0.982043 |
| supervised_transformer_3cls_3heads | FeH | dex | 0.0991825 | 0.161839 | 0.93631 |
| supervised_transformer_3cls_3heads | logg | dex | 0.13166 | 0.229942 | 0.855258 |
| MLP_baseline | Teff | K | 52.485 | nan | 0.987 |
| MLP_baseline | FeH | dex | 0.085 | nan | 0.945 |
| MLP_baseline | logg | dex | 0.126 | nan | 0.86 |

Sources: [configuration](../transformer_runs/tfr_streg_3cls_3heads_p10_alr_20261024_121005_587246/regression_config.json), [metrics](../transformer_runs/tfr_streg_3cls_3heads_p10_alr_20261024_121005_587246/test_metrics.csv).

#### 7.5.10. tfr_streg_3cls_3heads_p50_alr_20261024_131603_371438

**Timestamp:** 2026-10-24 13:16:03

**Experiment:** supervised transformer 3cls 3heads.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 50, 80 flux tokens + 3 CLS token(s). Positioning: learned absolute embeddings.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "patch_size": 50,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "num_cls_tokens": 3
  },
  "method": "supervised_transformer_3cls_3heads",
  "initialization": "random; joint supervised training",
  "patch_size": 50,
  "num_patches": 80,
  "sequence_length": 83,
  "num_cls_tokens": 3,
  "d_model": 128,
  "n_heads": 4,
  "n_layers": 4,
  "learning_rate": 0.0001,
  "batch_size": 32,
  "head_dimensions": [
    128,
    64,
    32,
    1
  ],
  "head_count": 3,
  "head_activation": "GELU",
  "seed": 42,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "adaptive_lr": true,
  "lr_scheduler": "ReduceLROnPlateau",
  "lr_factor": 0.5,
  "lr_patience": 5,
  "lr_threshold": 0.0,
  "lr_threshold_mode": "rel",
  "lr_cooldown": 0,
  "min_lr_ratio": 0.01,
  "lr_monitor": "validation_standardized_MSE",
  "initial_learning_rates": [
    0.0001
  ],
  "minimum_learning_rates": [
    1.0000000000000002e-06
  ],
  "min_lr": 1.0000000000000002e-06,
  "initial_learning_rate": 0.0001,
  "joint_gradients_and_updates_verified": true,
  "best_epoch_learning_rates": [
    2.5e-05
  ],
  "final_learning_rates": [
    3.125e-06
  ],
  "final_learning_rate": 3.125e-06,
  "validation_reload_verified": true,
  "cuda_peak_allocated_bytes": 96435200,
  "cuda_peak_reserved_bytes": 121634816,
  "best_epoch": 64,
  "best_validation_standardized_MSE": 0.07712210172240203,
  "test_standardized_MSE": 0.07564019521917127,
  "epochs_completed": 84,
  "run_wall_seconds": 3174.96011320001,
  "training_config": {
    "device": "cuda",
    "batch_size": 32,
    "seed": 42,
    "smoke_test": false,
    "three_mlps": true,
    "three_clss": true,
    "epochs": 200,
    "patience": 20,
    "learning_rate": 0.0001,
    "lr_scheduler": "plateau",
    "lr_factor": 0.5,
    "lr_patience": 5,
    "min_lr_ratio": 0.01,
    "lr_threshold": 0.0,
    "weight_decay": 0.0001,
    "max_grad_norm": 1.0,
    "patch_size": 50,
    "d_model": 128,
    "n_heads": 4,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "log_every": 250
  }
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| supervised_transformer_3cls_3heads | Teff | K | 59.565 | 100.424 | 0.984265 |
| supervised_transformer_3cls_3heads | FeH | dex | 0.100526 | 0.163512 | 0.934986 |
| supervised_transformer_3cls_3heads | logg | dex | 0.130159 | 0.229851 | 0.855371 |
| MLP_baseline | Teff | K | 52.485 | nan | 0.987 |
| MLP_baseline | FeH | dex | 0.085 | nan | 0.945 |
| MLP_baseline | logg | dex | 0.126 | nan | 0.86 |

Sources: [configuration](../transformer_runs/tfr_streg_3cls_3heads_p50_alr_20261024_131603_371438/regression_config.json), [metrics](../transformer_runs/tfr_streg_3cls_3heads_p50_alr_20261024_131603_371438/test_metrics.csv).

#### 7.5.11. tfr_streg_3cls_3heads_p50_L6_alr_20261024_141435_741690

**Timestamp:** 2026-10-24 14:14:35

**Experiment:** supervised transformer 3cls 3heads.

**Topology:** width 128, latent dimension 128, 6 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 50, 80 flux tokens + 3 CLS token(s). Positioning: learned absolute embeddings.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "patch_size": 50,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 6,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "num_cls_tokens": 3
  },
  "method": "supervised_transformer_3cls_3heads",
  "initialization": "random; joint supervised training",
  "patch_size": 50,
  "num_patches": 80,
  "sequence_length": 83,
  "num_cls_tokens": 3,
  "d_model": 128,
  "n_heads": 4,
  "n_layers": 6,
  "learning_rate": 0.0001,
  "batch_size": 32,
  "head_dimensions": [
    128,
    64,
    32,
    1
  ],
  "head_count": 3,
  "head_activation": "GELU",
  "seed": 42,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "adaptive_lr": true,
  "lr_scheduler": "ReduceLROnPlateau",
  "lr_factor": 0.5,
  "lr_patience": 5,
  "lr_threshold": 0.0,
  "lr_threshold_mode": "rel",
  "lr_cooldown": 0,
  "min_lr_ratio": 0.01,
  "lr_monitor": "validation_standardized_MSE",
  "initial_learning_rates": [
    0.0001
  ],
  "minimum_learning_rates": [
    1.0000000000000002e-06
  ],
  "min_lr": 1.0000000000000002e-06,
  "initial_learning_rate": 0.0001,
  "joint_gradients_and_updates_verified": true,
  "best_epoch_learning_rates": [
    0.0001
  ],
  "final_learning_rates": [
    1.25e-05
  ],
  "final_learning_rate": 1.25e-05,
  "validation_reload_verified": true,
  "cuda_peak_allocated_bytes": 132319232,
  "cuda_peak_reserved_bytes": 169869312,
  "best_epoch": 51,
  "best_validation_standardized_MSE": 0.07948166419821677,
  "test_standardized_MSE": 0.07868076523732144,
  "epochs_completed": 71,
  "run_wall_seconds": 3343.174278499908,
  "training_config": {
    "device": "cuda",
    "batch_size": 32,
    "seed": 42,
    "smoke_test": false,
    "three_mlps": true,
    "three_clss": true,
    "epochs": 200,
    "patience": 20,
    "learning_rate": 0.0001,
    "lr_scheduler": "plateau",
    "lr_factor": 0.5,
    "lr_patience": 5,
    "min_lr_ratio": 0.01,
    "lr_threshold": 0.0,
    "weight_decay": 0.0001,
    "max_grad_norm": 1.0,
    "patch_size": 50,
    "d_model": 128,
    "n_heads": 4,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "log_every": 250,
    "n_layers": 6
  }
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| supervised_transformer_3cls_3heads | Teff | K | 66.7924 | 108.221 | 0.981726 |
| supervised_transformer_3cls_3heads | FeH | dex | 0.100539 | 0.163484 | 0.935009 |
| supervised_transformer_3cls_3heads | logg | dex | 0.137132 | 0.234978 | 0.848848 |
| MLP_baseline | Teff | K | 52.485 | nan | 0.987 |
| MLP_baseline | FeH | dex | 0.085 | nan | 0.945 |
| MLP_baseline | logg | dex | 0.126 | nan | 0.86 |

Sources: [configuration](../transformer_runs/tfr_streg_3cls_3heads_p50_L6_alr_20261024_141435_741690/regression_config.json), [metrics](../transformer_runs/tfr_streg_3cls_3heads_p50_L6_alr_20261024_141435_741690/test_metrics.csv).

#### 7.5.12. tfr_streg_3cls_3heads_p50_AH8_alr_20261024_153005_638560

**Timestamp:** 2026-10-24 15:30:05

**Experiment:** supervised transformer 3cls 3heads.

**Topology:** width 128, latent dimension 128, 4 layers, 8 attention heads, feed-forward dimension 512, dropout 0.1; patch size 50, 80 flux tokens + 3 CLS token(s). Positioning: learned absolute embeddings.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "patch_size": 50,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 8,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "num_cls_tokens": 3
  },
  "method": "supervised_transformer_3cls_3heads",
  "initialization": "random; joint supervised training",
  "patch_size": 50,
  "num_patches": 80,
  "sequence_length": 83,
  "num_cls_tokens": 3,
  "d_model": 128,
  "n_heads": 8,
  "n_layers": 4,
  "learning_rate": 0.0001,
  "batch_size": 32,
  "head_dimensions": [
    128,
    64,
    32,
    1
  ],
  "head_count": 3,
  "head_activation": "GELU",
  "seed": 42,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "adaptive_lr": true,
  "lr_scheduler": "ReduceLROnPlateau",
  "lr_factor": 0.5,
  "lr_patience": 5,
  "lr_threshold": 0.0,
  "lr_threshold_mode": "rel",
  "lr_cooldown": 0,
  "min_lr_ratio": 0.01,
  "lr_monitor": "validation_standardized_MSE",
  "initial_learning_rates": [
    0.0001
  ],
  "minimum_learning_rates": [
    1.0000000000000002e-06
  ],
  "min_lr": 1.0000000000000002e-06,
  "initial_learning_rate": 0.0001,
  "joint_gradients_and_updates_verified": true,
  "best_epoch_learning_rates": [
    2.5e-05
  ],
  "final_learning_rates": [
    3.125e-06
  ],
  "final_learning_rate": 3.125e-06,
  "validation_reload_verified": true,
  "cuda_peak_allocated_bytes": 96631808,
  "cuda_peak_reserved_bytes": 121634816,
  "best_epoch": 36,
  "best_validation_standardized_MSE": 0.09156648916303732,
  "test_standardized_MSE": 0.08741887223407897,
  "epochs_completed": 56,
  "run_wall_seconds": 2119.6248596999794,
  "training_config": {
    "device": "cuda",
    "batch_size": 32,
    "seed": 42,
    "smoke_test": false,
    "three_mlps": true,
    "three_clss": true,
    "epochs": 200,
    "patience": 20,
    "learning_rate": 0.0001,
    "lr_scheduler": "plateau",
    "lr_factor": 0.5,
    "lr_patience": 5,
    "min_lr_ratio": 0.01,
    "lr_threshold": 0.0,
    "weight_decay": 0.0001,
    "max_grad_norm": 1.0,
    "patch_size": 50,
    "d_model": 128,
    "n_heads": 8,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "log_every": 250
  }
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| supervised_transformer_3cls_3heads | Teff | K | 65.3784 | 106.195 | 0.982404 |
| supervised_transformer_3cls_3heads | FeH | dex | 0.109604 | 0.173005 | 0.927218 |
| supervised_transformer_3cls_3heads | logg | dex | 0.152555 | 0.249287 | 0.829879 |
| MLP_baseline | Teff | K | 52.485 | nan | 0.987 |
| MLP_baseline | FeH | dex | 0.085 | nan | 0.945 |
| MLP_baseline | logg | dex | 0.126 | nan | 0.86 |

Sources: [configuration](../transformer_runs/tfr_streg_3cls_3heads_p50_AH8_alr_20261024_153005_638560/regression_config.json), [metrics](../transformer_runs/tfr_streg_3cls_3heads_p50_AH8_alr_20261024_153005_638560/test_metrics.csv).

#### 7.5.13. tfr_streg_3cls_3heads_p50_SEED42_alr_20261024_172957_392570

**Timestamp:** 2026-10-24 17:29:57

**Experiment:** supervised transformer 3cls 3heads.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 50, 80 flux tokens + 3 CLS token(s). Positioning: learned absolute embeddings.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "patch_size": 50,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "num_cls_tokens": 3
  },
  "method": "supervised_transformer_3cls_3heads",
  "initialization": "random; joint supervised training",
  "patch_size": 50,
  "num_patches": 80,
  "sequence_length": 83,
  "num_cls_tokens": 3,
  "d_model": 128,
  "n_heads": 4,
  "n_layers": 4,
  "learning_rate": 0.0001,
  "batch_size": 32,
  "head_dimensions": [
    128,
    64,
    32,
    1
  ],
  "head_count": 3,
  "head_activation": "GELU",
  "seed": 42,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "adaptive_lr": true,
  "lr_scheduler": "ReduceLROnPlateau",
  "lr_factor": 0.5,
  "lr_patience": 5,
  "lr_threshold": 0.0,
  "lr_threshold_mode": "rel",
  "lr_cooldown": 0,
  "min_lr_ratio": 0.01,
  "lr_monitor": "validation_standardized_MSE",
  "initial_learning_rates": [
    0.0001
  ],
  "minimum_learning_rates": [
    1.0000000000000002e-06
  ],
  "min_lr": 1.0000000000000002e-06,
  "initial_learning_rate": 0.0001,
  "joint_gradients_and_updates_verified": true,
  "best_epoch_learning_rates": [
    2.5e-05
  ],
  "final_learning_rates": [
    3.125e-06
  ],
  "final_learning_rate": 3.125e-06,
  "validation_reload_verified": true,
  "cuda_peak_allocated_bytes": 96435200,
  "cuda_peak_reserved_bytes": 121634816,
  "best_epoch": 64,
  "best_validation_standardized_MSE": 0.07712210172240203,
  "test_standardized_MSE": 0.07564019521917127,
  "epochs_completed": 84,
  "run_wall_seconds": 3094.1311417999677,
  "training_config": {
    "device": "cuda",
    "batch_size": 32,
    "seed": 42,
    "smoke_test": false,
    "three_mlps": true,
    "three_clss": true,
    "epochs": 200,
    "patience": 20,
    "learning_rate": 0.0001,
    "lr_scheduler": "plateau",
    "lr_factor": 0.5,
    "lr_patience": 5,
    "min_lr_ratio": 0.01,
    "lr_threshold": 0.0,
    "weight_decay": 0.0001,
    "max_grad_norm": 1.0,
    "patch_size": 50,
    "d_model": 128,
    "n_heads": 4,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "log_every": 250
  }
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| supervised_transformer_3cls_3heads | Teff | K | 59.565 | 100.424 | 0.984265 |
| supervised_transformer_3cls_3heads | FeH | dex | 0.100526 | 0.163512 | 0.934986 |
| supervised_transformer_3cls_3heads | logg | dex | 0.130159 | 0.229851 | 0.855371 |
| MLP_baseline | Teff | K | 52.485 | nan | 0.987 |
| MLP_baseline | FeH | dex | 0.085 | nan | 0.945 |
| MLP_baseline | logg | dex | 0.126 | nan | 0.86 |

Sources: [configuration](../transformer_runs/tfr_streg_3cls_3heads_p50_SEED42_alr_20261024_172957_392570/regression_config.json), [metrics](../transformer_runs/tfr_streg_3cls_3heads_p50_SEED42_alr_20261024_172957_392570/test_metrics.csv).

#### 7.5.14. tfr_streg_3cls_3heads_p50_SEED123_alr_20261024_182709_689181

**Timestamp:** 2026-10-24 18:27:09

**Experiment:** supervised transformer 3cls 3heads.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 50, 80 flux tokens + 3 CLS token(s). Positioning: learned absolute embeddings.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "patch_size": 50,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "num_cls_tokens": 3
  },
  "method": "supervised_transformer_3cls_3heads",
  "initialization": "random; joint supervised training",
  "patch_size": 50,
  "num_patches": 80,
  "sequence_length": 83,
  "num_cls_tokens": 3,
  "d_model": 128,
  "n_heads": 4,
  "n_layers": 4,
  "learning_rate": 0.0001,
  "batch_size": 32,
  "head_dimensions": [
    128,
    64,
    32,
    1
  ],
  "head_count": 3,
  "head_activation": "GELU",
  "seed": 123,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "adaptive_lr": true,
  "lr_scheduler": "ReduceLROnPlateau",
  "lr_factor": 0.5,
  "lr_patience": 5,
  "lr_threshold": 0.0,
  "lr_threshold_mode": "rel",
  "lr_cooldown": 0,
  "min_lr_ratio": 0.01,
  "lr_monitor": "validation_standardized_MSE",
  "initial_learning_rates": [
    0.0001
  ],
  "minimum_learning_rates": [
    1.0000000000000002e-06
  ],
  "min_lr": 1.0000000000000002e-06,
  "initial_learning_rate": 0.0001,
  "joint_gradients_and_updates_verified": true,
  "best_epoch_learning_rates": [
    6.25e-06
  ],
  "final_learning_rates": [
    1.0000000000000002e-06
  ],
  "final_learning_rate": 1.0000000000000002e-06,
  "validation_reload_verified": true,
  "cuda_peak_allocated_bytes": 96435200,
  "cuda_peak_reserved_bytes": 121634816,
  "best_epoch": 92,
  "best_validation_standardized_MSE": 0.0848120082849656,
  "test_standardized_MSE": 0.08406267245012095,
  "epochs_completed": 112,
  "run_wall_seconds": 3982.4343146000756,
  "training_config": {
    "device": "cuda",
    "batch_size": 32,
    "seed": 123,
    "smoke_test": false,
    "three_mlps": true,
    "three_clss": true,
    "epochs": 200,
    "patience": 20,
    "learning_rate": 0.0001,
    "lr_scheduler": "plateau",
    "lr_factor": 0.5,
    "lr_patience": 5,
    "min_lr_ratio": 0.01,
    "lr_threshold": 0.0,
    "weight_decay": 0.0001,
    "max_grad_norm": 1.0,
    "patch_size": 50,
    "d_model": 128,
    "n_heads": 4,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "log_every": 250
  }
}
```

**Test results:**

| method | target | unit | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| supervised_transformer_3cls_3heads | Teff | K | 62.7535 | 105.379 | 0.982674 |
| supervised_transformer_3cls_3heads | FeH | dex | 0.0992847 | 0.163675 | 0.934857 |
| supervised_transformer_3cls_3heads | logg | dex | 0.139636 | 0.247765 | 0.83195 |
| MLP_baseline | Teff | K | 52.485 | nan | 0.987 |
| MLP_baseline | FeH | dex | 0.085 | nan | 0.945 |
| MLP_baseline | logg | dex | 0.126 | nan | 0.86 |

Sources: [configuration](../transformer_runs/tfr_streg_3cls_3heads_p50_SEED123_alr_20261024_182709_689181/regression_config.json), [metrics](../transformer_runs/tfr_streg_3cls_3heads_p50_SEED123_alr_20261024_182709_689181/test_metrics.csv).

#### 7.5.15. tfr_streg_3cls_3heads_p50_SEED555_alr_20261024_194315_198086

**Timestamp:** 2026-10-24 19:43:15

**Experiment:** supervised transformer 3cls 3heads.

**Topology:** width 128, latent dimension 128, 4 layers, 4 attention heads, feed-forward dimension 512, dropout 0.1; patch size 50, 80 flux tokens + 3 CLS token(s). Positioning: learned absolute embeddings.


**Saved configuration and training outcome:**

```json
{
  "model": {
    "input_dim": 4000,
    "patch_size": 50,
    "d_model": 128,
    "latent_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "num_cls_tokens": 3
  },
  "method": "supervised_transformer_3cls_3heads",
  "initialization": "random; joint supervised training",
  "patch_size": 50,
  "num_patches": 80,
  "sequence_length": 83,
  "num_cls_tokens": 3,
  "d_model": 128,
  "n_heads": 4,
  "n_layers": 4,
  "learning_rate": 0.0001,
  "batch_size": 32,
  "head_dimensions": [
    128,
    64,
    32,
    1
  ],
  "head_count": 3,
  "head_activation": "GELU",
  "seed": 555,
  "device": "cuda",
  "torch_version": "2.14.1+cu130",
  "smoke_test": false,
  "adaptive_lr": true,
  "lr_scheduler": "ReduceLROnPlateau",
  "lr_factor": 0.5,
  "lr_patience": 5,
  "lr_threshold": 0.0,
  "lr_threshold_mode": "rel",
  "lr_cooldown": 0,
  "min_lr_ratio": 0.01,
  "lr_monitor": "validation_standardized_MSE",
  "initial_learning_rates": [
    0.0001
  ],
  "minimum_learning_rates": [
    1.0000000000000002e-06
  ],
  "min_lr": 1.0000000000000002e-06,
  "initial_learning_rate": 0.0001,
  "joint_gradients_and_updates_verified": true,
  "best_epoch_learning_rates": [
    0.0001
  ],
  "final_learning_rates": [
    0.0001
  ],
  "final_learning_rate": 0.0001,
  "training_config": {
    "device": "cuda",
    "batch_size": 32,
    "seed": 555,
    "smoke_test": false,
    "three_mlps": true,
    "three_clss": true,
    "epochs": 200,
    "patience": 20,
    "learning_rate": 0.0001,
    "lr_scheduler": "plateau",
    "lr_factor": 0.5,
    "lr_patience": 5,
    "min_lr_ratio": 0.01,
    "lr_threshold": 0.0,
    "weight_decay": 0.0001,
    "max_grad_norm": 1.0,
    "patch_size": 50,
    "d_model": 128,
    "n_heads": 4,
    "dropout": 0.1,
    "use_fixed_positioning": false,
    "log_every": 250
  }
}
```

**Results unavailable:** no saved test metrics CSV was present at documentation time. This run may still be in progress; no outcome is inferred.

Sources: [configuration](../transformer_runs/tfr_streg_3cls_3heads_p50_SEED555_alr_20261024_194315_198086/regression_config.json).

## 8. Global chronological index

### 8.1. Run order and approach references

This index preserves the history across approaches. Within October 18, the date-only evaluation is listed first without assigning an exact time. Folder-name microseconds break ties when present; displayed timestamps below use seconds.

| # | Run timestamp | Approach | Run folder |
| --- | --- | --- | --- |
| 1 | 2026-10-17 18:38:14 | 4.4: autoencoder / probe | `tfr_aenc_20261017_183814_062427` |
| 2 | 2026-10-18 (time unspecified) | 4.4: autoencoder / probe | `eval128_20261018` |
| 3 | 2026-10-18 18:42:32 | 5.3: pretrained regression | `tfr_rhead_20261018_184232_620871` |
| 4 | 2026-10-18 20:02:21 | 4.4: autoencoder / probe | `tfr_aenc_fixedpe_20261018_200221_799936` |
| 5 | 2026-10-19 09:25:33 | 5.3: pretrained regression | `tfr_ftune_20261019_092533_380425` |
| 6 | 2026-10-20 08:50:05 | 5.3: pretrained regression | `tfr_ftune-aenc-1017-1838-rhead1018-1842_20261020_085005_253897` |
| 7 | 2026-10-20 21:17:42 | 4.4: autoencoder / probe | `tfr_aenc256x4_20261020_211742_472194` |
| 8 | 2026-10-21 16:27:09 | 4.4: autoencoder / probe | `eval256_20261021_162709_644716` |
| 9 | 2026-10-21 16:45:08 | 5.3: pretrained regression | `tfr_rhead256_20261021_164508_324466` |
| 10 | 2026-10-21 21:14:01 | 7.5: STR | `tfr_streg_20261021_211401_713181` |
| 11 | 2026-10-22 08:46:34 | 7.5: STR | `tfr_streg_3heads_20261022_084634_127322` |
| 12 | 2026-10-22 18:18:31 | 7.5: STR | `tfr_streg_3heads_p20_20261022_181831_912369` |
| 13 | 2026-10-22 19:43:47 | 7.5: STR | `tfr_streg_3heads_p50_20261022_194347_843708` |
| 14 | 2026-10-22 20:32:40 | 7.5: STR | `tfr_streg_3heads_p10_20261022_203240_620235` |
| 15 | 2026-10-22 21:13:04 | 7.5: STR | `tfr_streg_3heads_p20_20261022_211304_729691` |
| 16 | 2026-10-24 10:06:08 | 7.5: STR | `tfr_streg_3cls_3heads_p20_20261024_100608_332513` |
| 17 | 2026-10-24 11:07:49 | 7.5: STR | `tfr_streg_3cls_3heads_p20_alr_20261024_110749_820596` |
| 18 | 2026-10-24 12:10:05 | 7.5: STR | `tfr_streg_3cls_3heads_p10_alr_20261024_121005_587246` |
| 19 | 2026-10-24 13:16:03 | 7.5: STR | `tfr_streg_3cls_3heads_p50_alr_20261024_131603_371438` |
| 20 | 2026-10-24 14:14:35 | 7.5: STR | `tfr_streg_3cls_3heads_p50_L6_alr_20261024_141435_741690` |
| 21 | 2026-10-24 15:30:05 | 7.5: STR | `tfr_streg_3cls_3heads_p50_AH8_alr_20261024_153005_638560` |
| 22 | 2026-10-24 17:29:57 | 7.5: STR | `tfr_streg_3cls_3heads_p50_SEED42_alr_20261024_172957_392570` |
| 23 | 2026-10-24 18:27:09 | 7.5: STR | `tfr_streg_3cls_3heads_p50_SEED123_alr_20261024_182709_689181` |
| 24 | 2026-10-24 19:43:15 | 7.5: STR | `tfr_streg_3cls_3heads_p50_SEED555_alr_20261024_194315_198086` |

### 8.2. Source and maintenance notes

The shared components are defined in [train_stellar_base.py](train_stellar_base.py). Architecture descriptions were checked against [train_spectrum_autoencoder.py](train_spectrum_autoencoder.py), [train_stellar_regression_head.py](train_stellar_regression_head.py) and [train_stellar_streg.py](train_stellar_streg.py). Each experiment record links its saved configuration and available metrics. Historical configuration blocks retain their original recorded values; source-code explanations describe the implementation inspected for this revision.

When adding runs, update the appropriate approach's experiment records, the STR variation matrix if relevant, and the global index. Preserve the distinction between unavailable results and completed outcomes. Selection rationales inferred from metrics should remain identified as interpretations unless an original experimental rationale is available.
