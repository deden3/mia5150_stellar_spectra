"""How a 4,000-bin spectrum is turned into something an LLM can read.

Two serializations are implemented:

1. Patch tokens (used for training) - the spectrum is cut into contiguous
   wavelength patches of ``patch_size`` bins; each patch becomes one "soft token"
   through a learned projection into the LLM embedding space. 4000 bins / 80 = 50
   tokens per star. This is the approach of PatchTST / GPT4TS / Time-LLM and of
   Leung & Bovy (2024) and Xu et al. (2026) for spectra.

2. Text tokens (kept for comparison/justification only) - the flux values are
   written as decimal strings, as Lu et al. (2026) did following LLMTime
   (Gruver et al., 2023). Use ``text_token_count`` to show how many tokens that
   costs with the real Qwen tokenizer (~25k tokens per star at full resolution).
"""
from __future__ import annotations

import numpy as np
import torch


# ----------------------------------------------------------------------------
# 1. Patch tokens
# ----------------------------------------------------------------------------
def to_patches(x: torch.Tensor, patch_size: int, mask: torch.Tensor | None = None) -> torch.Tensor:
    """(B, n_bins) -> (B, n_patches, patch_size[*2]).

    If ``mask`` (True = masked) is given, a 0/1 mask channel is appended to each
    patch so the projector can tell sentinel bins from real zeros.
    """
    B, n_bins = x.shape
    if n_bins % patch_size:
        raise ValueError(f"patch_size {patch_size} must divide {n_bins}")
    patches = x.reshape(B, n_bins // patch_size, patch_size)
    if mask is not None:
        m = mask.reshape(B, n_bins // patch_size, patch_size).to(patches.dtype)
        patches = torch.cat([patches, m], dim=-1)
    return patches


# ----------------------------------------------------------------------------
# 2. Text tokens (LLMTime / Lu et al. style)
# ----------------------------------------------------------------------------
def spectrum_to_text(x: np.ndarray, decimals: int = 3, stride: int = 1,
                     wl_range: tuple[int, int] | None = None) -> str:
    """Write a spectrum as text, e.g. '<flux>1.023, 0.998, ...</flux>'."""
    vals = np.asarray(x)[::stride]
    body = ", ".join(f"{v:.{decimals}f}" for v in vals)
    head = "Given the median-normalized flux of a stellar spectrum"
    if wl_range:
        head += f" sorted by wavelength from {wl_range[0]} to {wl_range[1]} angstrom"
    return f"{head}, predict [Teff, [Fe/H], logg]. <flux>{body}</flux>"


def text_token_count(tokenizer, x: np.ndarray, **kw) -> int:
    return len(tokenizer(spectrum_to_text(x, **kw))["input_ids"])
