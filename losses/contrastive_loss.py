"""Symmetric contrastive InfoNCE loss using ColBERT-style MaxSim scoring.

For a batch of query token sequences Q (B, L, D) and document latent sequences
D (B, K, D), the pairwise relevance score is:

    Score(Q_i, D_j) = sum_{l=1}^L mask_{i,l} * max_{k=1..K} <q_{i,l}, d_{j,k}>

where vectors are L2-normalized along D. The loss averages query-to-document
and document-to-query cross-entropy over the batch.
"""

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SymmetricPatchInfoNCELoss(nn.Module):
    """Symmetric InfoNCE loss over pairwise MaxSim token-to-latent scores."""

    def __init__(
        self,
        init_temperature: float = 0.07,
        learnable_temperature: bool = True,
        min_temperature: float = 0.01,
        max_temperature: float = 1.0,
        parameterization: str = "log_tau",
    ):
        super().__init__()
        if init_temperature <= 0:
            raise ValueError(f"init_temperature must be positive, got {init_temperature}")
        if parameterization not in ("log_tau", "log_inv_tau"):
            raise ValueError(
                f"parameterization must be 'log_tau' or 'log_inv_tau', got '{parameterization}'"
            )

        self.min_temperature = min_temperature
        self.max_temperature = max_temperature
        self.parameterization = parameterization

        if parameterization == "log_tau":
            init_val = torch.tensor(math.log(init_temperature), dtype=torch.float32)
            if learnable_temperature:
                self.log_tau = nn.Parameter(init_val)
            else:
                self.register_buffer("log_tau", init_val)
        else:
            init_val = torch.tensor(math.log(1.0 / init_temperature), dtype=torch.float32)
            if learnable_temperature:
                self.log_inv_tau = nn.Parameter(init_val)
            else:
                self.register_buffer("log_inv_tau", init_val)

    @property
    def temperature(self) -> torch.Tensor:
        """Current temperature clamped to [min_temperature, max_temperature]."""
        if self.parameterization == "log_tau":
            raw_tau = torch.exp(self.log_tau)
        else:
            raw_tau = torch.exp(-self.log_inv_tau)
        return torch.clamp(raw_tau, min=self.min_temperature, max=self.max_temperature)

    def compute_maxsim_scores(
        self,
        queries: torch.Tensor,
        documents: torch.Tensor,
        query_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute pairwise MaxSim score matrix of shape (B_q, B_d)."""
        if queries.ndim != 3 or documents.ndim != 3:
            raise ValueError(
                f"Expected 3D tensors (B, T, D), got queries {queries.shape} "
                f"and documents {documents.shape}"
            )
        if queries.shape[-1] != documents.shape[-1]:
            raise ValueError(
                f"Embedding dim mismatch: queries ({queries.shape[-1]}) "
                f"vs documents ({documents.shape[-1]})"
            )

        q_norm = F.normalize(queries.float(), p=2, dim=-1)
        d_norm = F.normalize(documents.float(), p=2, dim=-1)

        sim_matrix = torch.einsum("b l d, c k d -> b c l k", q_norm, d_norm)
        max_sim = sim_matrix.max(dim=-1).values  # (B_q, B_d, L)

        if query_mask is not None:
            mask = query_mask.unsqueeze(1).to(dtype=max_sim.dtype)
            max_sim = max_sim * mask

        return max_sim.sum(dim=-1)

    def forward(
        self,
        queries: torch.Tensor,
        documents: torch.Tensor,
        query_mask: Optional[torch.Tensor] = None,
        doc_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute symmetric InfoNCE loss.

        If doc_ids is supplied, off-diagonal pairs sharing the same document ID
        are masked out so duplicate pages in a batch are not treated as negatives.
        """
        batch_size = queries.shape[0]
        if batch_size != documents.shape[0]:
            raise ValueError(
                f"Batch size mismatch: queries ({batch_size}) vs documents ({documents.shape[0]})"
            )

        raw_scores = self.compute_maxsim_scores(queries, documents, query_mask=query_mask)
        tau = self.temperature.float()
        scaled_scores = raw_scores / tau

        if doc_ids is not None:
            if len(doc_ids) != batch_size:
                raise ValueError(f"doc_ids length ({len(doc_ids)}) != batch_size ({batch_size})")
            same_doc = torch.tensor(
                [[doc_ids[i] == doc_ids[j] for j in range(batch_size)] for i in range(batch_size)],
                device=queries.device,
                dtype=torch.bool,
            )
            eye = torch.eye(batch_size, device=queries.device, dtype=torch.bool)
            false_neg = same_doc & ~eye
            scaled_scores = scaled_scores.masked_fill(false_neg, -1e9)

        targets = torch.arange(batch_size, device=queries.device, dtype=torch.long)
        loss_q2d = F.cross_entropy(scaled_scores, targets)
        loss_d2q = F.cross_entropy(scaled_scores.transpose(0, 1), targets)
        total_loss = 0.5 * (loss_q2d + loss_d2q)

        diag_scores = torch.diag(raw_scores)
        if batch_size > 1:
            mean_neg = (raw_scores.sum() - diag_scores.sum()) / (batch_size * (batch_size - 1))
        else:
            mean_neg = torch.tensor(0.0, device=queries.device)

        metrics = {
            "loss": total_loss.detach(),
            "loss_q2d": loss_q2d.detach(),
            "loss_d2q": loss_d2q.detach(),
            "temperature": tau.detach(),
            "mean_pos_score": diag_scores.mean().detach(),
            "mean_neg_score": mean_neg.detach(),
        }
        return total_loss, metrics
