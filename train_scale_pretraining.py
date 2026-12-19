#!/usr/bin/env python3
"""Scaled contrastive pretraining script for ScaledOmniDocDualEncoder.

Trains the Conv2d patch projection, Perceiver Resampler (with optional 2D-RoPE),
and a pretrained Hugging Face text encoder on DocVQA-style datasets using
mixed precision, gradient accumulation, false-negative masking by doc_id, and
periodic held-out validation.
"""

import argparse
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from datasets import load_dataset
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from data.pdf_processor import PDFProcessor
from evaluate_benchmarks import compute_retrieval_metrics
from models.scaled_omni_encoder import ScaledOmniDocDualEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scaled OmniDoc-RAG pretraining")
    parser.add_argument("--dataset_name", type=str, default="nielsr/docvqa_1200_examples")
    parser.add_argument("--text_backbone", type=str, default="bert-base-uncased")
    parser.add_argument("--arch", type=str, default="resampler_v1", choices=["resampler_v1", "resampler_v2"])
    parser.add_argument("--img_size", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--embed_dim", type=int, default=768)
    parser.add_argument("--num_latents", type=int, default=64)
    parser.add_argument("--patch_size", type=int, default=32)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--head_dim", type=int, default=64)
    parser.add_argument("--perceiver_depth", type=int, default=2)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--val_samples", type=int, default=200)
    parser.add_argument("--output_dir", type=str, default="checkpoints/scaled")
    parser.add_argument("--eval_interval", type=int, default=500)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _extract_query(item: Dict[str, Any], qa_idx: int = -1) -> str:
    if qa_idx >= 0 and isinstance(item.get("qa"), list):
        return str(item["qa"][qa_idx].get("question", ""))
    raw_query = item.get("question", item.get("query", ""))
    if isinstance(raw_query, dict):
        return str(raw_query.get("en", next(iter(raw_query.values()), "")))
    if isinstance(raw_query, list):
        return str(raw_query[0]) if raw_query else ""
    return str(raw_query)


class ScaledDocVQADataset(Dataset):
    """Lazily indexes DocVQA rows (supporting nested 'qa' lists) from HF datasets."""

    def __init__(
        self,
        hf_dataset: Any,
        tokenizer: Any,
        processor: PDFProcessor,
        target_size: Tuple[int, int] = (1024, 1024),
        max_length: int = 64,
    ):
        self.dataset = hf_dataset
        self.tokenizer = tokenizer
        self.processor = processor
        self.target_size = target_size
        self.max_length = max_length

        self.index_map: List[Tuple[int, int]] = []
        for i in range(len(hf_dataset)):
            row = hf_dataset[i]
            qa_list = row.get("qa") if isinstance(row, dict) else None
            if isinstance(qa_list, list) and len(qa_list) > 0:
                for qa_idx in range(len(qa_list)):
                    self.index_map.append((i, qa_idx))
            else:
                self.index_map.append((i, -1))

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row_idx, qa_idx = self.index_map[idx]
        item = self.dataset[row_idx]

        img = item.get("image")
        if not isinstance(img, Image.Image):
            raise ValueError(f"Sample {row_idx} does not contain a PIL Image (got {type(img)})")

        padded_img, _ = self.processor.preprocess_image(img.convert("RGB"), target_size=self.target_size)
        image_tensor = self.processor.image_to_tensor(padded_img)

        query_str = _extract_query(item, qa_idx=qa_idx)
        doc_id = str(item.get("docId", item.get("doc_id", item.get("id", row_idx))))

        tokenized = self.tokenizer(
            query_str,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "image": image_tensor,
            "input_ids": tokenized["input_ids"].squeeze(0),
            "attention_mask": tokenized["attention_mask"].squeeze(0),
            "doc_id": doc_id,
        }


@torch.no_grad()
def evaluate_validation(
    model: ScaledOmniDocDualEncoder,
    val_loader: DataLoader,
    device: str,
) -> Dict[str, float]:
    """Compute held-out Recall@1, Recall@5, Recall@10, MRR, and nDCG@10."""
    was_training = model.training
    model.eval()

    doc_map: Dict[str, torch.Tensor] = {}
    doc_ids_unique: List[str] = []
    doc_id_to_idx: Dict[str, int] = {}
    all_q: List[torch.Tensor] = []
    all_m: List[torch.Tensor] = []
    all_targets: List[int] = []

    for batch in val_loader:
        images = batch["image"].to(device, non_blocking=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        batch_doc_ids = batch["doc_id"]

        d_lat = model.encode_document(images).cpu()
        q_emb = model.encode_query(input_ids, attention_mask=attention_mask).cpu()

        for i, doc_id in enumerate(batch_doc_ids):
            if doc_id not in doc_id_to_idx:
                doc_id_to_idx[doc_id] = len(doc_ids_unique)
                doc_ids_unique.append(doc_id)
                doc_map[doc_id] = d_lat[i]
            all_targets.append(doc_id_to_idx[doc_id])

        all_q.append(q_emb)
        all_m.append(attention_mask.cpu())

    doc_tensor = torch.stack([doc_map[d] for d in doc_ids_unique], dim=0)
    query_tensor = torch.cat(all_q, dim=0)
    mask_tensor = torch.cat(all_m, dim=0)
    target_tensor = torch.tensor(all_targets, dtype=torch.long)

    metrics = compute_retrieval_metrics(
        query_tensor,
        doc_tensor,
        query_masks=mask_tensor,
        target_indices=target_tensor,
        k_values=(1, 5, 10),
    )

    if was_training:
        model.train()
    return metrics


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    use_scaler = use_amp and amp_dtype == torch.float16

    os.makedirs(args.output_dir, exist_ok=True)
    target_size = (args.img_size, args.img_size)

    print(
        f"OmniDoc-RAG scaled pretraining | device={device} amp={amp_dtype if use_amp else 'fp32'} "
        f"arch={args.arch} eff_batch={args.batch_size * args.grad_accum_steps}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.text_backbone)
    processor = PDFProcessor(default_dpi=150, target_size=target_size, normalize=True)

    raw_train = load_dataset(args.dataset_name, split="train")
    if args.max_samples and len(raw_train) > args.max_samples:
        raw_train = raw_train.select(range(args.max_samples))

    # Build a held-out validation split from rows (avoids sharing document images across splits)
    if args.val_samples > 0 and len(raw_train) > args.val_samples + args.batch_size:
        split = raw_train.train_test_split(test_size=args.val_samples, seed=args.seed)
        train_hf, val_hf = split["train"], split["test"]
    else:
        train_hf, val_hf = raw_train, None

    train_dataset = ScaledDocVQADataset(train_hf, tokenizer, processor, target_size=target_size)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2 if device == "cuda" else 0,
        pin_memory=(device == "cuda"),
        drop_last=(len(train_dataset) >= args.batch_size),
    )

    val_loader: Optional[DataLoader] = None
    if val_hf is not None:
        val_dataset = ScaledDocVQADataset(val_hf, tokenizer, processor, target_size=target_size)
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=2 if device == "cuda" else 0,
        )

    model = ScaledOmniDocDualEncoder(
        text_backbone=args.text_backbone,
        embed_dim=args.embed_dim,
        patch_size=args.patch_size,
        num_latents=args.num_latents,
        perceiver_depth=args.perceiver_depth,
        heads=args.heads,
        head_dim=args.head_dim,
        use_rope2d=True,
        arch=args.arch,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum_steps))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(0.08 * total_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    print(
        f"Train pairs: {len(train_dataset):,} | "
        f"Val pairs: {len(val_loader.dataset) if val_loader else 0:,} | "
        f"Total steps: {total_steps:,} (warmup={warmup_steps:,})"
    )

    global_step = 0
    best_mrr = -1.0
    model.train()

    for epoch in range(1, args.epochs + 1):
        epoch_loss = 0.0
        accum_loss = 0.0
        accum_count = 0
        start_time = time.time()
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader):
            images = batch["image"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            doc_ids = batch["doc_id"]

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                loss, metrics = model(
                    images, input_ids, attention_mask=attention_mask, doc_ids=doc_ids
                )
                loss_scaled = loss / args.grad_accum_steps

            scaler.scale(loss_scaled).backward()
            loss_val = loss.item()
            epoch_loss += loss_val
            accum_loss += loss_val
            accum_count += 1

            is_boundary = (step + 1) % args.grad_accum_steps == 0 or (step + 1) == len(train_loader)
            if is_boundary:
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                window_loss = accum_loss / max(1, accum_count)
                accum_loss = 0.0
                accum_count = 0

                if global_step % 20 == 0 or global_step == 1:
                    lr = scheduler.get_last_lr()[0]
                    tau = metrics["temperature"].item()
                    print(
                        f"Epoch [{epoch}/{args.epochs}] Step [{global_step}/{total_steps}] | "
                        f"loss={window_loss:.4f} tau={tau:.4f} lr={lr:.2e}"
                    )

                if val_loader is not None and global_step % args.eval_interval == 0:
                    val_metrics = evaluate_validation(model, val_loader, device)
                    print(f"Validation @ step {global_step}: {val_metrics}")
                    if val_metrics["MRR"] > best_mrr:
                        best_mrr = val_metrics["MRR"]
                        best_path = os.path.join(args.output_dir, "omnidoc_scaled_best.pt")
                        torch.save(
                            {
                                "epoch": epoch,
                                "step": global_step,
                                "model_state_dict": model.state_dict(),
                                "args": vars(args),
                                "loss": window_loss,
                                "val_metrics": val_metrics,
                            },
                            best_path,
                        )

                if args.save_interval > 0 and global_step % args.save_interval == 0:
                    ckpt_path = os.path.join(args.output_dir, f"omnidoc_step_{global_step}.pt")
                    torch.save(
                        {
                            "epoch": epoch,
                            "step": global_step,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "args": vars(args),
                            "loss": window_loss,
                        },
                        ckpt_path,
                    )

        avg_loss = epoch_loss / max(1, len(train_loader))
        print(f"Epoch {epoch} finished in {time.time() - start_time:.1f}s | avg_loss={avg_loss:.4f}")

        epoch_path = os.path.join(args.output_dir, f"omnidoc_scaled_epoch_{epoch}.pt")
        torch.save(
            {
                "epoch": epoch,
                "step": global_step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "args": vars(args),
                "loss": avg_loss,
            },
            epoch_path,
        )

    print("Scaled pretraining complete.")


if __name__ == "__main__":
    main()
