"""Stage 2 prototype: visual-prefix conditioning for a causal language model.

Connects a Patch Extractor + Perceiver Resampler visual encoder to an MLP
cross-modal projector and a causal decoder backbone.

When ``lm_backbone`` is omitted, a small 1-layer TransformerDecoder stand-in is
constructed for fast CPU unit tests. Pass a pretrained Hugging Face causal LM
(e.g., Qwen2.5, optionally wrapped with PEFT/LoRA) for real fine-tuning.
"""

import argparse
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from models.omni_encoder import VisionPatchExtractor
from models.perceiver import PerceiverResampler


class OmniDocVisualProjector(nn.Module):
    """Two-layer MLP mapping visual latents (B, K, D_vis) to (B, K, D_llm)."""

    def __init__(self, vis_dim: int = 512, llm_dim: int = 896, dropout: float = 0.05):
        super().__init__()
        self.norm = nn.LayerNorm(vis_dim)
        self.mlp = nn.Sequential(
            nn.Linear(vis_dim, llm_dim, bias=True),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(llm_dim, llm_dim, bias=True),
            nn.Dropout(dropout),
        )

    def forward(self, visual_latents: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.norm(visual_latents))


class OmniDocVLM(nn.Module):
    """Visual-prefix VLM prototype pairing Perceiver latents with a decoder LM."""

    def __init__(
        self,
        vis_dim: int = 512,
        llm_dim: int = 896,
        patch_size: int = 32,
        num_latents: int = 64,
        perceiver_depth: int = 2,
        heads: int = 8,
        vocab_size: int = 30522,
        lm_backbone: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.vis_dim = vis_dim
        self.llm_dim = llm_dim
        self.num_latents = num_latents
        head_dim = vis_dim // heads

        self.patch_extractor = VisionPatchExtractor(
            in_channels=3, embed_dim=vis_dim, patch_size=patch_size
        )
        self.perceiver = PerceiverResampler(
            dim=vis_dim,
            depth=perceiver_depth,
            num_latents=num_latents,
            heads=heads,
            head_dim=head_dim,
            use_rope2d=True,
        )
        self.visual_projector = OmniDocVisualProjector(vis_dim=vis_dim, llm_dim=llm_dim)

        if lm_backbone is not None:
            self.lm = lm_backbone
            self.embed_tokens = self.lm.get_input_embeddings()
        else:
            # Lightweight mock decoder for CPU tests only (not a pretrained LLM)
            self.embed_tokens = nn.Embedding(vocab_size, llm_dim)
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=llm_dim,
                nhead=2,
                dim_feedforward=llm_dim * 2,
                batch_first=True,
            )
            self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=1)
            self.lm_head = nn.Linear(llm_dim, vocab_size, bias=False)
            self.lm = None

    def encode_document(self, images: torch.Tensor) -> torch.Tensor:
        """Encode document images (B, 3, H, W) into visual prefix (B, K, D_llm)."""
        patches, grid_hw = self.patch_extractor(images)
        latents = self.perceiver(patches, grid_hw=grid_hw)
        return self.visual_projector(latents)

    def _run_mock_decoder(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        seq_len = inputs_embeds.shape[1]
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=inputs_embeds.device),
            diagonal=1,
        )
        hidden = self.decoder(
            inputs_embeds, inputs_embeds, tgt_mask=causal_mask, memory_mask=causal_mask
        )
        return self.lm_head(hidden)

    def forward(
        self,
        images: torch.Tensor,
        prompt_ids: torch.Tensor,
        answer_ids: Optional[torch.Tensor] = None,
        prompt_mask: Optional[torch.Tensor] = None,
        answer_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass computing teacher-forced cross-entropy on answer tokens only."""
        device = images.device
        b = images.shape[0]

        visual_prefix = self.encode_document(images)
        k = visual_prefix.shape[1]

        prompt_embeds = self.embed_tokens(prompt_ids)
        l_prompt = prompt_embeds.shape[1]
        vis_mask = torch.ones((b, k), dtype=torch.long, device=device)
        p_mask = (
            prompt_mask.to(device=device, dtype=torch.long)
            if prompt_mask is not None
            else torch.ones((b, l_prompt), dtype=torch.long, device=device)
        )

        if answer_ids is not None:
            answer_embeds = self.embed_tokens(answer_ids)
            l_answer = answer_embeds.shape[1]
            a_mask = (
                answer_mask.to(device=device, dtype=torch.long)
                if answer_mask is not None
                else torch.ones((b, l_answer), dtype=torch.long, device=device)
            )

            inputs_embeds = torch.cat([visual_prefix, prompt_embeds, answer_embeds], dim=1)
            attn_mask = torch.cat([vis_mask, p_mask, a_mask], dim=1)

            labels = torch.full(
                (b, k + l_prompt + l_answer), -100, dtype=torch.long, device=device
            )
            ans_labels = answer_ids.masked_fill(a_mask == 0, -100)
            labels[:, k + l_prompt :] = ans_labels

            if self.lm is not None:
                outputs = self.lm(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attn_mask,
                    labels=labels,
                )
                return outputs.loss, outputs.logits

            logits = self._run_mock_decoder(inputs_embeds)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            return loss, logits

        inputs_embeds = torch.cat([visual_prefix, prompt_embeds], dim=1)
        attn_mask = torch.cat([vis_mask, p_mask], dim=1)
        if self.lm is not None:
            outputs = self.lm(inputs_embeds=inputs_embeds, attention_mask=attn_mask)
            logits = outputs.logits
        else:
            logits = self._run_mock_decoder(inputs_embeds)
        return torch.tensor(0.0, device=device), logits

    @torch.no_grad()
    def generate_answer(
        self,
        images: torch.Tensor,
        prompt_ids: torch.Tensor,
        prompt_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 32,
        eos_token_id: int = 102,
    ) -> torch.Tensor:
        """Greedy autoregressive decoding without KV cache (for small tests)."""
        self.eval()
        device = images.device
        b = images.shape[0]
        visual_prefix = self.encode_document(images)
        k = visual_prefix.shape[1]
        curr_embeds = torch.cat([visual_prefix, self.embed_tokens(prompt_ids)], dim=1)

        vis_mask = torch.ones((b, k), dtype=torch.long, device=device)
        p_mask = (
            prompt_mask.to(device=device, dtype=torch.long)
            if prompt_mask is not None
            else torch.ones((b, prompt_ids.shape[1]), dtype=torch.long, device=device)
        )
        curr_mask = torch.cat([vis_mask, p_mask], dim=1)

        generated_tokens = []
        for _ in range(max_new_tokens):
            if self.lm is not None:
                outputs = self.lm(inputs_embeds=curr_embeds, attention_mask=curr_mask)
                next_token_logits = outputs.logits[:, -1, :]
            else:
                next_token_logits = self._run_mock_decoder(curr_embeds)[:, -1, :]

            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            generated_tokens.append(next_token)

            if (next_token == eos_token_id).all():
                break

            curr_embeds = torch.cat([curr_embeds, self.embed_tokens(next_token)], dim=1)
            curr_mask = torch.cat(
                [curr_mask, torch.ones((b, 1), dtype=torch.long, device=device)], dim=1
            )

        return torch.cat(generated_tokens, dim=-1)


class SyntheticVLMDataset(Dataset):
    """Random tensor triplets for CPU sanity testing."""

    def __init__(self, num_samples: int = 8, img_size: int = 64, vocab_size: int = 500):
        self.num_samples = num_samples
        self.img_size = img_size
        self.vocab_size = vocab_size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "image": torch.randn(3, self.img_size, self.img_size),
            "prompt_ids": torch.randint(1, self.vocab_size, (8,)),
            "answer_ids": torch.randint(1, self.vocab_size, (6,)),
            "prompt_mask": torch.ones(8, dtype=torch.float32),
            "answer_mask": torch.ones(6, dtype=torch.float32),
        }


def collate_vlm(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    return {
        "images": torch.stack([item["image"] for item in batch], dim=0),
        "prompt_ids": torch.stack([item["prompt_ids"] for item in batch], dim=0),
        "answer_ids": torch.stack([item["answer_ids"] for item in batch], dim=0),
        "prompt_mask": torch.stack([item["prompt_mask"] for item in batch], dim=0),
        "answer_mask": torch.stack([item["answer_mask"] for item in batch], dim=0),
    }


def train_stage2_vlm(
    model: OmniDocVLM,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any] = None,
    device: Optional[torch.device] = None,
    epochs: int = 1,
    max_steps: Optional[int] = None,
    log_interval: int = 5,
) -> Dict[str, List[float]]:
    """Run Stage 2 training loop over a VLM dataloader."""
    target_device = device if device is not None else torch.device("cpu")
    model.to(target_device)
    model.train()
    history: Dict[str, List[float]] = {"losses": []}
    global_step = 0
    start_time = time.time()

    print(f"Starting Stage 2 VLM prototype training on {target_device}")
    for epoch in range(epochs):
        if max_steps is not None and global_step >= max_steps:
            break
        for batch in dataloader:
            if max_steps is not None and global_step >= max_steps:
                break
            images = batch["images"].to(target_device)
            prompt_ids = batch["prompt_ids"].to(target_device)
            answer_ids = batch["answer_ids"].to(target_device)
            prompt_mask = batch["prompt_mask"].to(target_device)
            answer_mask = batch["answer_mask"].to(target_device)

            optimizer.zero_grad(set_to_none=True)
            loss, _ = model(
                images=images,
                prompt_ids=prompt_ids,
                answer_ids=answer_ids,
                prompt_mask=prompt_mask,
                answer_mask=answer_mask,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            if scheduler is not None:
                scheduler.step()

            global_step += 1
            loss_val = loss.item()
            history["losses"].append(loss_val)

            if global_step % log_interval == 0 or global_step == 1:
                print(f"Epoch [{epoch + 1}/{epochs}] Step [{global_step}] | clm_loss={loss_val:.4f}")

    final_str = f"{history['losses'][-1]:.4f}" if history["losses"] else "n/a"
    print(f"Done in {time.time() - start_time:.2f}s | final_loss={final_str}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OmniDoc-RAG Stage 2 VLM prototype test")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max_steps", type=int, default=10)
    args = parser.parse_args()

    dataset = SyntheticVLMDataset(num_samples=16, img_size=64)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_vlm)
    vlm = OmniDocVLM(
        vis_dim=64, llm_dim=128, patch_size=16, num_latents=8, perceiver_depth=1, heads=2
    )
    opt = AdamW(vlm.parameters(), lr=args.lr)
    train_stage2_vlm(
        vlm, loader, opt, device=torch.device(args.device), epochs=args.epochs, max_steps=args.max_steps
    )
