"""Dual-encoder pairing a trainable Conv2d patch stem + Perceiver Resampler
with a pretrained Hugging Face text encoder (default: bert-base-uncased).

Note: The vision branch is trained from scratch via a single Conv2d patch
projection followed by the Perceiver Resampler (no pretrained ViT/SigLIP
weights are loaded).

Use ``ScaledOmniDocDualEncoder.from_checkpoint`` to load saved checkpoints
strictly; it auto-detects the single-layer ``resampler_v1`` layout used by
``checkpoints/omnidoc_step_12000.pt`` versus the multi-layer ``resampler_v2``
layout.
"""

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from transformers import AutoModel

from losses.contrastive_loss import SymmetricPatchInfoNCELoss
from .perceiver import PerceiverResampler, SingleLayerPerceiverResampler


class ScaledOmniDocDualEncoder(nn.Module):
    """Document-image / text-query dual-encoder with a pretrained text backbone."""

    def __init__(
        self,
        text_backbone: str = "bert-base-uncased",
        embed_dim: int = 768,
        patch_size: int = 32,
        num_latents: int = 64,
        perceiver_depth: int = 2,
        heads: int = 8,
        head_dim: int = 64,
        init_temperature: float = 0.07,
        use_rope2d: bool = True,
        freeze_text_backbone: bool = False,
        arch: str = "resampler_v2",
        latent_init_mode: str = "normal",
    ):
        super().__init__()
        if arch not in ("resampler_v1", "resampler_v2"):
            raise ValueError(f"Unknown arch '{arch}'. Expected 'resampler_v1' or 'resampler_v2'.")

        self.embed_dim = embed_dim
        self.num_latents = num_latents
        self.patch_size = patch_size
        self.arch = arch
        self.text_backbone = text_backbone

        # Trainable Conv2d patch projection (not a pretrained ViT)
        self.patch_proj = nn.Conv2d(
            in_channels=3,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.patch_norm = nn.LayerNorm(embed_dim)

        if arch == "resampler_v1":
            self.perceiver = SingleLayerPerceiverResampler(
                dim=embed_dim,
                num_latents=num_latents,
                heads=heads,
                head_dim=head_dim,
                use_rope2d=use_rope2d,
                init_mode=latent_init_mode,
            )
            loss_param = "log_inv_tau"
            self._normalize_queries = True
        else:
            self.perceiver = PerceiverResampler(
                dim=embed_dim,
                depth=perceiver_depth,
                num_latents=num_latents,
                heads=heads,
                head_dim=head_dim,
                use_rope2d=use_rope2d,
                init_mode=latent_init_mode,
            )
            loss_param = "log_tau"
            self._normalize_queries = False

        self.text_encoder = AutoModel.from_pretrained(text_backbone)
        self.text_proj = nn.Linear(self.text_encoder.config.hidden_size, embed_dim)
        self.text_norm = nn.LayerNorm(embed_dim)

        if freeze_text_backbone:
            for param in self.text_encoder.parameters():
                param.requires_grad = False

        self.loss_fn = SymmetricPatchInfoNCELoss(
            init_temperature=init_temperature,
            learnable_temperature=True,
            parameterization=loss_param,
        )

    def encode_document(self, images: torch.Tensor) -> torch.Tensor:
        """Encode document images (B, 3, H, W) into latents (B, num_latents, D)."""
        feat = self.patch_proj(images)
        h_grid, w_grid = feat.shape[2], feat.shape[3]
        patches = rearrange(feat, "b d h w -> b (h w) d")
        patches = self.patch_norm(patches)
        return self.perceiver(patches, grid_hw=(h_grid, w_grid))

    def encode_query(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode query token IDs (B, L) into token vectors (B, L, D)."""
        outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        query_embeds = self.text_norm(self.text_proj(outputs.last_hidden_state))
        if self._normalize_queries:
            query_embeds = F.normalize(query_embeds, p=2, dim=-1)
        return query_embeds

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

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        device: str = "cpu",
        text_backbone: str = "bert-base-uncased",
        use_rope2d: bool = True,
    ) -> Tuple["ScaledOmniDocDualEncoder", Dict]:
        """Strictly load a ScaledOmniDocDualEncoder checkpoint and return (model, metadata)."""
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state

        if "perceiver.to_q.weight" in sd:
            arch = "resampler_v1"
            num_latents, embed_dim = sd["perceiver.latents"].shape
            patch_size = sd["patch_proj.weight"].shape[-1]
            inner_dim = sd["perceiver.to_q.weight"].shape[0]
            heads = inner_dim // 64
            head_dim = 64
            depth = 1
        elif any(k.startswith("perceiver.layers.") for k in sd):
            arch = "resampler_v2"
            num_latents, embed_dim = sd["perceiver.latents"].shape
            patch_size = sd["patch_proj.weight"].shape[-1]
            layer_ids = {int(k.split(".")[2]) for k in sd if k.startswith("perceiver.layers.")}
            depth = max(layer_ids) + 1
            inner_dim = sd["perceiver.layers.0.cross_attn.to_q.weight"].shape[0]
            heads = 8
            head_dim = inner_dim // heads
        else:
            raise ValueError(f"Unrecognized checkpoint layout in {ckpt_path}")

        args = state.get("args", {}) if isinstance(state, dict) else {}
        model = cls(
            text_backbone=args.get("text_backbone", text_backbone),
            embed_dim=embed_dim,
            patch_size=patch_size,
            num_latents=num_latents,
            perceiver_depth=depth,
            heads=heads,
            head_dim=head_dim,
            use_rope2d=use_rope2d,
            arch=arch,
        )
        # strict=True so missing/unexpected keys fail loudly instead of silently randomizing layers.
        model.load_state_dict(sd, strict=True)
        model.to(device)
        meta = {
            "arch": arch,
            "embed_dim": embed_dim,
            "patch_size": patch_size,
            "num_latents": num_latents,
            "depth": depth,
            "heads": heads,
            "head_dim": head_dim,
            "step": state.get("step", state.get("global_step")) if isinstance(state, dict) else None,
            "epoch": state.get("epoch") if isinstance(state, dict) else None,
            "loss": state.get("loss") if isinstance(state, dict) else None,
        }
        return model, meta
