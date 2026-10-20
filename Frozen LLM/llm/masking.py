"""Model-independent wavelength masking shared by the MLP, Transformer and LLM.

Every model must see the *same* held-out spectra with the *same* masked bins.
Masks are generated deterministically from (row id, fraction, mode, seed), so any
team member calling ``make_mask`` with the same arguments gets identical masks,
regardless of batch order or which subset of rows is evaluated.

Masked bins are replaced by a sentinel value (proposal, Section 6).
"""
from __future__ import annotations

import numpy as np

N_BINS = 4000
DEFAULT_SENTINEL = 0.0  # median-normalized flux is ~1; only 0.08% of bins are <= 0


def _row_rng(row_id: int, frac: float, mode: str, seed: int) -> np.random.Generator:
    # Stable per-row stream: same row -> same mask, independent of evaluation order.
    key = [int(seed), int(row_id), int(round(frac * 1_000_000)), sum(map(ord, mode))]
    return np.random.default_rng(np.random.SeedSequence(key))


def make_mask(row_ids, frac: float, mode: str = "random", block_size: int = 50,
              seed: int = 2026, n_bins: int = N_BINS) -> np.ndarray:
    """Boolean mask of shape (len(row_ids), n_bins); True = bin is masked.

    mode="random": ``frac`` of the bins chosen independently per spectrum.
    mode="block":  contiguous wavelength chunks of ``block_size`` bins with a random
                   per-spectrum offset (so chunks do not line up with LLM patches).
    """
    row_ids = np.asarray(row_ids)
    mask = np.zeros((len(row_ids), n_bins), dtype=bool)
    if frac <= 0:
        return mask
    n_mask = int(round(frac * n_bins))
    for r, rid in enumerate(row_ids):
        rng = _row_rng(rid, frac, mode, seed)
        if mode == "random":
            mask[r, rng.choice(n_bins, n_mask, replace=False)] = True
        elif mode == "block":
            offset = int(rng.integers(block_size))
            starts = np.arange(offset, n_bins - block_size + 1, block_size)
            n_blocks = int(np.ceil(n_mask / block_size))
            for s in rng.choice(starts, min(n_blocks, len(starts)), replace=False):
                mask[r, s:s + block_size] = True
            # Trim/pad to exactly n_mask bins so every mode masks the same amount.
            on = np.flatnonzero(mask[r])
            if len(on) > n_mask:
                mask[r, rng.choice(on, len(on) - n_mask, replace=False)] = False
            elif len(on) < n_mask:
                off = np.flatnonzero(~mask[r])
                mask[r, rng.choice(off, n_mask - len(on), replace=False)] = True
        else:
            raise ValueError(f"unknown mask mode: {mode}")
    return mask


def apply_mask(X: np.ndarray, mask: np.ndarray, sentinel: float = DEFAULT_SENTINEL) -> np.ndarray:
    """Return a copy of X with masked bins set to ``sentinel``."""
    out = np.array(X, dtype=np.float32, copy=True)
    out[mask] = sentinel
    return out
