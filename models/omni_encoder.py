"""Lightweight from-scratch dual-encoder for local experiments and unit tests.

Combines a Conv2d patch projection, PerceiverResampler (with optional 2D-RoPE),
and a learned token/position query embedding table trained with
SymmetricPatchInfoNCELoss.
"""

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from einops import rearrange

from losses.contrastive_loss import SymmetricPatchInfoNCELoss
from .perceiver import PerceiverResampler


class VisionPatchExtractor(nn.Module):
    """Non-overlapping Conv2d patch projection: (B, C, H, W) -> (B, H_p * W_p, D)."""

    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 768,
        patch_size: int = 32,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        feat = self.proj(x)
        h_grid, w_grid = feat.shape[2], feat.shape[3]
        patches = rearrange(feat, "b d h w -> b (h w) d")
        patches = self.norm(patches)
        return patches, (h_grid, w_grid)


class QueryEmbedding(nn.Module):
    """Token plus learned position embeddings for short text queries."""

    def __init__(
        self,
        vocab_size: int = 30522,
        embed_dim: int = 768,
        max_seq_len: int = 128,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token_embeddings = nn.Embedding(vocab_size, embed_dim)
        self.position_embeddings = nn.Embedding(max_seq_len, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Query length ({seq_len}) exceeds max_seq_len ({self.max_seq_len})"
            )
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.norm(self.token_embeddings(input_ids) + self.position_embeddings(positions))
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(dtype=x.dtype)
        return x


class OmniDocDualEncoder(nn.Module):
    """From-scratch dual-encoder: Conv2d + PerceiverResampler vs QueryEmbedding."""

    def __init__(
        self,
        embed_dim: int = 768,
        patch_size: int = 32,
        num_latents: int = 64,
        perceiver_depth: int = 2,
        heads: int = 8,
        head_dim: int = 64,
        vocab_size: int = 30522,
        max_query_len: int = 128,
        init_temperature: float = 0.07,
        use_rope2d: bool = True,
        latent_init_mode: str = "normal",
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_latents = num_latents

        self.patch_extractor = VisionPatchExtractor(
            in_channels=3,
            embed_dim=embed_dim,
            patch_size=patch_size,
        )
        self.perceiver = PerceiverResampler(
            dim=embed_dim,
            depth=perceiver_depth,
            num_latents=num_latents,
            heads=heads,
            head_dim=head_dim,
            use_rope2d=use_rope2d,
            init_mode=latent_init_mode,
        )
        self.query_encoder = QueryEmbedding(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            max_seq_len=max_query_len,
        )
        self.loss_fn = SymmetricPatchInfoNCELoss(
            init_temperature=init_temperature,
            learnable_temperature=True,
        )

    def encode_document(self, images: torch.Tensor) -> torch.Tensor:
        raw_patches, grid_hw = self.patch_extractor(images)
        return self.perceiver(raw_patches, grid_hw=grid_hw)

    def encode_query(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.query_encoder(input_ids, attention_mask=attention_mask)

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        doc_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        doc_latents = self.encode_document(images)
        query_embeds = self.encode_query(input_ids, attention_mask=attention_mask)
        return self.loss_fn(
            queries=query_embeds,
            documents=doc_latents,
            query_mask=attention_mask,
            doc_ids=doc_ids,
        )

    def compute_retrieval_scores(
        self,
        queries: torch.Tensor,
        documents: torch.Tensor,
        query_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.loss_fn.compute_maxsim_scores(queries, documents, query_mask=query_mask)
