"""2D rotary position embeddings (2D-RoPE) for patch grids.

Splits each attention head dimension in half: the first half encodes vertical
(row / y) coordinates and the second half encodes horizontal (column / x)
coordinates using standard 1D RoPE frequencies (Su et al., 2021).

When applied to both queries and keys on a 2D grid (e.g., self-attention), the
resulting dot product depends only on the relative offset (y1 - y2, x1 - x2).
When applied only to keys (as in cross-attention from coordinate-free latent
queries), it acts as a sinusoidal 2D positional encoding on the keys.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Return [-x2, x1] where x = [x1, x2] along the last dimension."""
    half_dim = x.shape[-1] // 2
    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb_2d(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply precomputed 2D cosine/sine tables to x of shape (B, H, N, D_h)."""
    return (x * cos) + (rotate_half(x) * sin)


class RotaryEmbedding2D(nn.Module):
    """2D rotary position embedding module for H x W patch grids."""

    def __init__(
        self,
        dim: int,
        base: float = 10000.0,
    ):
        super().__init__()
        if dim <= 0 or dim % 4 != 0:
            raise ValueError(
                f"RotaryEmbedding2D dimension must be positive and divisible by 4, got {dim}"
            )
        if base <= 0:
            raise ValueError(f"RotaryEmbedding2D base must be positive, got {base}")

        self.dim = dim
        self.base = base
        self.dim_axis = dim // 2

        inv_freq = 1.0 / (
            base ** (torch.arange(0, self.dim_axis, 2, dtype=torch.float32) / self.dim_axis)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self._cached_h = 0
        self._cached_w = 0
        self._cached_cos: Optional[torch.Tensor] = None
        self._cached_sin: Optional[torch.Tensor] = None

    def _compute_grid_frequencies(
        self,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (cos, sin) tables in float32, then cast to the requested dtype."""
        if height <= 0 or width <= 0:
            raise ValueError(f"Grid dimensions must be positive, got ({height}, {width})")

        inv_freq = self.inv_freq.to(device=device, dtype=torch.float32)
        y_pos = torch.arange(height, device=device, dtype=torch.float32)
        x_pos = torch.arange(width, device=device, dtype=torch.float32)

        freqs_y = torch.outer(y_pos, inv_freq)  # (H, D_h / 4)
        freqs_x = torch.outer(x_pos, inv_freq)  # (W, D_h / 4)

        freqs_y = freqs_y.view(height, 1, -1).expand(height, width, -1)
        freqs_x = freqs_x.view(1, width, -1).expand(height, width, -1)

        # Layout: [y_freqs, x_freqs] duplicated to match rotate_half pairing
        freqs_2d = torch.cat([freqs_y, freqs_x], dim=-1).reshape(height * width, -1)
        emb = torch.cat([freqs_2d, freqs_2d], dim=-1)  # (H * W, D_h)

        cos = emb.cos().to(dtype=dtype).view(1, 1, height * width, self.dim)
        sin = emb.sin().to(dtype=dtype).view(1, 1, height * width, self.dim)
        return cos, sin

    def get_cos_sin(
        self,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return cached or freshly computed (cos, sin) tables."""
        if (
            self._cached_cos is None
            or self._cached_sin is None
            or self._cached_h != height
            or self._cached_w != width
            or self._cached_cos.device != device
            or self._cached_cos.dtype != dtype
        ):
            cos, sin = self._compute_grid_frequencies(height, width, device, dtype)
            self._cached_h = height
            self._cached_w = width
            self._cached_cos = cos
            self._cached_sin = sin

        return self._cached_cos, self._cached_sin

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        height: int,
        width: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rotate query and key tensors of shape (B, H, height * width, dim)."""
        if q.shape != k.shape:
            raise ValueError(f"Query and key shapes must match, got {q.shape} vs {k.shape}")
        if q.shape[-1] != self.dim:
            raise ValueError(f"Expected head dim {self.dim}, got {q.shape[-1]}")

        num_patches = q.shape[2]
        if num_patches != height * width:
            raise ValueError(
                f"Sequence length ({num_patches}) does not match "
                f"height * width ({height} * {width} = {height * width})"
            )

        cos, sin = self.get_cos_sin(height, width, device=q.device, dtype=q.dtype)
        return apply_rotary_emb_2d(q, cos, sin), apply_rotary_emb_2d(k, cos, sin)
