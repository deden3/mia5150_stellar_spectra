"""Pretrained LLM backbone + patch projector + regression head."""
from __future__ import annotations

import torch
from torch import nn

from .serialization import to_patches


def load_backbone(name_or_config, dtype: torch.dtype, n_layers: int | None = None):
    """Load a decoder-only HF model without its LM head, optionally keeping only
    the first ``n_layers`` blocks (intermediate layers are often the most useful
    features, and every removed layer saves forward *and* backward time)."""
    from transformers import AutoModel

    if isinstance(name_or_config, str):
        try:
            model = AutoModel.from_pretrained(name_or_config, dtype=dtype, attn_implementation="sdpa")
        except TypeError:  # transformers < 4.56
            model = AutoModel.from_pretrained(name_or_config, torch_dtype=dtype, attn_implementation="sdpa")
    else:  # a config object, used for offline tests with a tiny random model
        model = AutoModel.from_config(name_or_config).to(dtype)

    if n_layers is not None and n_layers < len(model.layers):
        model.layers = model.layers[:n_layers]
        model.config.num_hidden_layers = n_layers
        if getattr(model.config, "layer_types", None):
            model.config.layer_types = model.config.layer_types[:n_layers]
    return model


class SpectraLLM(nn.Module):
    """spectrum (B, 4000) -> patches -> soft tokens -> LLM -> readout token -> (B, 3)."""

    def __init__(self, backbone, n_bins: int = 4000, patch_size: int = 80, n_targets: int = 3,
                 mask_channel: bool = False, pooling: str = "last", head_hidden: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.patch_size = patch_size
        self.n_patches = n_bins // patch_size
        self.mask_channel = mask_channel
        self.pooling = pooling
        D = backbone.config.hidden_size

        for p in self.backbone.parameters():
            p.requires_grad = False

        # Match the scale of the soft tokens to the LLM's real token embeddings,
        # otherwise the frozen layers receive out-of-distribution inputs.
        emb_std = backbone.get_input_embeddings().weight.float().std().item()

        in_dim = patch_size * (2 if mask_channel else 1)
        self.projector = nn.Sequential(nn.Linear(in_dim, D), nn.GELU(), nn.Linear(D, D))
        self.in_norm = nn.LayerNorm(D)
        nn.init.constant_(self.in_norm.weight, emb_std)
        # Absolute wavelength position of each patch (RoPE only gives relative order).
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, D))
        # Learned [REG] token appended at the end: in a causal LLM it is the only
        # position that attends to every patch, so it is the natural readout.
        self.readout = nn.Parameter(torch.randn(1, 1, D) * emb_std)
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, head_hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(head_hidden, n_targets))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B = x.shape[0]
        if self.mask_channel and mask is None:
            mask = torch.zeros_like(x, dtype=torch.bool)
        patches = to_patches(x, self.patch_size, mask if self.mask_channel else None)
        tokens = self.in_norm(self.projector(patches)) + self.pos_embed
        tokens = torch.cat([tokens, self.readout.expand(B, -1, -1)], dim=1)
        dtype = self.backbone.get_input_embeddings().weight.dtype
        hidden = self.backbone(inputs_embeds=tokens.to(dtype), use_cache=False).last_hidden_state
        pooled = hidden[:, -1] if self.pooling == "last" else hidden[:, :-1].mean(1)
        return self.head(pooled.float())

    def trainable_state_dict(self) -> dict:
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k in names}


def add_lora(model: SpectraLLM, r: int = 16, alpha: int = 32, dropout: float = 0.05,
             targets=("q_proj", "k_proj", "v_proj", "o_proj")) -> None:
    """Wrap the backbone with LoRA adapters (kept in fp32 so GradScaler works)."""
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
                     target_modules=list(targets))
    model.backbone = get_peft_model(model.backbone, cfg)
    for p in model.backbone.parameters():
        if p.requires_grad:
            p.data = p.data.float()
