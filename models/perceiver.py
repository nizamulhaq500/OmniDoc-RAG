"""Perceiver Resampler modules for OmniDoc-RAG.

Compresses a sequence of N visual patch tokens (e.g., 1,024 from a 32x32 grid)
into K learned latent vectors (e.g., 64) using cross-attention.

Two variants are provided:
- PerceiverResampler: multi-layer block stack (cross-attn, latent self-attn, FFN).
- SingleLayerPerceiverResampler: single cross-attention + FFN block with L2-normalized
  output, matching the architecture used to train checkpoints/omnidoc_step_12000.pt.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from .rope2d import RotaryEmbedding2D, apply_rotary_emb_2d


def _resolve_grid_hw(
    num_tokens: int,
    grid_hw: Optional[Tuple[int, int]],
    use_rope2d: bool,
) -> Optional[Tuple[int, int]]:
    """Infer square grid_hw when omitted, or fail loudly if non-square."""
    if grid_hw is not None:
        if grid_hw[0] * grid_hw[1] != num_tokens:
            raise ValueError(
                f"Token count ({num_tokens}) does not match grid_hw "
                f"{grid_hw} (product {grid_hw[0] * grid_hw[1]})"
            )
        return grid_hw
    if not use_rope2d:
        return None
    side = int(math.isqrt(num_tokens))
    if side * side != num_tokens:
        raise ValueError(
            f"grid_hw must be provided when use_rope2d=True and token count "
            f"({num_tokens}) is not a perfect square."
        )
    return (side, side)


def _init_latents(num_latents: int, dim: int, init_mode: str = "normal") -> torch.Tensor:
    """Initialize latent query matrix of shape (num_latents, dim)."""
    param = torch.empty(num_latents, dim)
    if init_mode == "normal":
        nn.init.normal_(param, mean=0.0, std=0.02)
    elif init_mode == "orthogonal":
        if num_latents <= dim:
            # Row-orthonormal initialization: Z @ Z.T = I_K
            nn.init.orthogonal_(param)
        else:
            nn.init.orthogonal_(param)
    else:
        raise ValueError(f"Unknown init_mode '{init_mode}'. Expected 'normal' or 'orthogonal'.")
    return param


class FeedForward(nn.Module):
    """Pre-norm two-layer MLP with GELU activation."""

    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        inner_dim = int(dim * mult)
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, inner_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PerceiverAttention(nn.Module):
    """Multi-head cross- or self-attention with optional 2D-RoPE on keys."""

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        head_dim: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.dropout = dropout
        inner_dim = heads * head_dim

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim, bias=False),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q_input: torch.Tensor,
        kv_input: torch.Tensor,
        rope_2d: Optional[RotaryEmbedding2D] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        q = self.to_q(self.norm_q(q_input))
        k = self.to_k(self.norm_kv(kv_input))
        v = self.to_v(self.norm_kv(kv_input))

        q = rearrange(q, "b k (h d) -> b h k d", h=self.heads)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.heads)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.heads)

        if rope_2d is not None and grid_hw is not None:
            cos, sin = rope_2d.get_cos_sin(grid_hw[0], grid_hw[1], device=k.device, dtype=k.dtype)
            k = apply_rotary_emb_2d(k, cos, sin)

        attn_dropout = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=attn_dropout)
        out = rearrange(out, "b h k d -> b k (h d)")
        return self.to_out(out)


class PerceiverBlock(nn.Module):
    """Single Perceiver layer: cross-attention, latent self-attention, and FFN."""

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        head_dim: int = 64,
        ff_mult: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.cross_attn = PerceiverAttention(dim, heads=heads, head_dim=head_dim, dropout=dropout)
        self.self_attn = PerceiverAttention(dim, heads=heads, head_dim=head_dim, dropout=dropout)
        self.ffn = FeedForward(dim, mult=ff_mult, dropout=dropout)

    def forward(
        self,
        latents: torch.Tensor,
        x: torch.Tensor,
        rope_2d: Optional[RotaryEmbedding2D] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        latents = latents + self.cross_attn(latents, x, rope_2d=rope_2d, grid_hw=grid_hw)
        latents = latents + self.self_attn(latents, latents)
        latents = latents + self.ffn(latents)
        return latents


class PerceiverResampler(nn.Module):
    """Multi-layer Perceiver Resampler: (B, N, D) -> (B, num_latents, D)."""

    def __init__(
        self,
        dim: int = 768,
        depth: int = 2,
        num_latents: int = 64,
        heads: int = 8,
        head_dim: int = 64,
        ff_mult: int = 4,
        dropout: float = 0.0,
        use_rope2d: bool = True,
        init_mode: str = "normal",
    ):
        super().__init__()
        self.dim = dim
        self.num_latents = num_latents
        self.use_rope2d = use_rope2d

        self.latents = nn.Parameter(_init_latents(num_latents, dim, init_mode=init_mode))
        self.rope_2d = RotaryEmbedding2D(dim=head_dim) if use_rope2d else None

        self.layers = nn.ModuleList([
            PerceiverBlock(
                dim=dim,
                heads=heads,
                head_dim=head_dim,
                ff_mult=ff_mult,
                dropout=dropout,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        b, n, _ = x.shape
        resolved_hw = _resolve_grid_hw(n, grid_hw, self.use_rope2d)
        latents = repeat(self.latents, "k d -> b k d", b=b)
        for layer in self.layers:
            latents = layer(latents, x, rope_2d=self.rope_2d, grid_hw=resolved_hw)
        return self.norm(latents)


class SingleLayerPerceiverResampler(nn.Module):
    """Single-layer Perceiver cross-attention resampler with L2-normalized output.

    Matches the exact state_dict schema and forward math of
    notebooks/kaggle_scaled_pretraining.ipynb and checkpoints/omnidoc_step_12000.pt.
    """

    def __init__(
        self,
        dim: int = 768,
        num_latents: int = 64,
        heads: int = 8,
        head_dim: int = 64,
        use_rope2d: bool = True,
        init_mode: str = "normal",
    ):
        super().__init__()
        self.dim = dim
        self.num_latents = num_latents
        self.heads = heads
        self.head_dim = head_dim
        self.inner_dim = heads * head_dim
        self.use_rope2d = use_rope2d

        self.latents = nn.Parameter(_init_latents(num_latents, dim, init_mode=init_mode))
        self.rope2d = RotaryEmbedding2D(dim=head_dim) if use_rope2d else None

        self.to_q = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_k = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_v = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_out = nn.Linear(self.inner_dim, dim)

        self.norm_latents = nn.LayerNorm(dim)
        self.norm_context = nn.LayerNorm(dim)
        self.norm_out = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        grid_hw: Optional[Tuple[int, int]] = None,
        return_attn: bool = False,
    ):
        b, n, _ = x.shape
        resolved_hw = _resolve_grid_hw(n, grid_hw, self.use_rope2d)
        latents = repeat(self.latents, "k d -> b k d", b=b)

        q = rearrange(self.to_q(self.norm_latents(latents)), "b k (h d) -> b h k d", h=self.heads)
        k = rearrange(self.to_k(self.norm_context(x)), "b n (h d) -> b h n d", h=self.heads)
        v = rearrange(self.to_v(self.norm_context(x)), "b n (h d) -> b h n d", h=self.heads)

        if self.use_rope2d and self.rope2d is not None and resolved_hw is not None:
            cos, sin = self.rope2d.get_cos_sin(
                resolved_hw[0], resolved_hw[1], device=k.device, dtype=k.dtype
            )
            k = apply_rotary_emb_2d(k, cos, sin)

        dots = torch.matmul(q, k.transpose(-1, -2)) * (self.head_dim ** -0.5)
        attn = F.softmax(dots, dim=-1)
        out = torch.matmul(attn, v)
        out = rearrange(out, "b h k d -> b k (h d)")

        latents = latents + self.to_out(out)
        latents = latents + self.mlp(self.norm_out(latents))
        latents = F.normalize(latents, p=2, dim=-1)

        if return_attn:
            return latents, attn
        return latents
