"""Stage 1 local contrastive training script for OmniDocDualEncoder.

Defaults to a tiny synthetic dataset for CPU/MPS smoke tests and debugging.
For real DocVQA pretraining with a pretrained text encoder, use
train_scale_pretraining.py.
"""

import argparse
import math
import os
import time
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from data.docvqa_dataset import OmniDocCollate
from data.pdf_processor import PDFProcessor
from models.omni_encoder import OmniDocDualEncoder


def build_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.01,
) -> LambdaLR:
    """Linear warmup followed by cosine decay down to min_lr_ratio * peak_lr."""
    total = max(1, num_training_steps)

    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, total - num_warmup_steps)
        )
        progress = min(1.0, max(0.0, progress))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(min_lr_ratio, cosine_decay)

    return LambdaLR(optimizer, lr_lambda)


class SyntheticDocumentDataset(Dataset):
    """Solid-color synthetic images paired with templated questions for smoke tests."""

    def __init__(self, num_samples: int = 16, img_size: int = 128):
        self.num_samples = num_samples
        self.img_size = img_size
        self.samples = [
            {
                "image": Image.new(
                    "RGB",
                    (img_size, img_size),
                    color=((i * 15) % 255, (i * 35) % 255, 200),
                ),
                "question": f"What is the financial metric for section {i}?",
                "answers": [f"Value_{i}"],
                "doc_id": f"synthetic_doc_{i}",
            }
            for i in range(num_samples)
        ]
        self.processor = PDFProcessor(target_size=(img_size, img_size))

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]
        padded_img, _ = self.processor.preprocess_image(
            item["image"], target_size=(self.img_size, self.img_size)
        )
        image_tensor = self.processor.image_to_tensor(padded_img)
        return {
            "image": image_tensor,
            "question": item["question"],
            "answers": item["answers"],
            "doc_id": item["doc_id"],
        }


def train_stage1(
    model: OmniDocDualEncoder,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    device: torch.device,
    epochs: int = 1,
    max_steps: Optional[int] = None,
    grad_clip: float = 1.0,
    log_interval: int = 5,
) -> Dict[str, List[float]]:
    """Run the Stage 1 contrastive training loop and return loss/tau history."""
    model.to(device)
    model.train()

    global_step = 0
    total_loss_accum = 0.0
    start_time = time.time()
    history: Dict[str, List[float]] = {"losses": [], "temperatures": []}

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Starting Stage 1 training on {device} ({trainable:,} trainable parameters)")

    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_steps = 0
        for batch in dataloader:
            images = batch["images"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            doc_ids = batch.get("doc_ids")

            optimizer.zero_grad(set_to_none=True)
            loss, metrics = model(
                images=images,
                input_ids=input_ids,
                attention_mask=attention_mask,
                doc_ids=doc_ids,
            )
            loss.backward()

            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()
            scheduler.step()

            global_step += 1
            epoch_steps += 1
            loss_val = loss.item()
            epoch_loss += loss_val
            total_loss_accum += loss_val

            history["losses"].append(loss_val)
            history["temperatures"].append(metrics["temperature"].item())

            if global_step % log_interval == 0 or global_step == 1:
                lr = scheduler.get_last_lr()[0]
                print(
                    f"Epoch [{epoch + 1}/{epochs}] Step [{global_step}] | "
                    f"loss={loss_val:.4f} q2d={metrics['loss_q2d'].item():.4f} "
                    f"d2q={metrics['loss_d2q'].item():.4f} "
                    f"tau={metrics['temperature'].item():.4f} lr={lr:.2e}"
                )

            if max_steps is not None and global_step >= max_steps:
                break

        if epoch_steps > 0:
            print(f"Epoch {epoch + 1} avg loss: {epoch_loss / epoch_steps:.4f}")
        if max_steps is not None and global_step >= max_steps:
            break

    elapsed = time.time() - start_time
    avg_loss = total_loss_accum / max(1, global_step)
    print(f"Done in {elapsed:.2f}s | avg_loss={avg_loss:.4f} | steps={global_step}")
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="OmniDoc-RAG Stage 1 smoke-test training")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--patch_size", type=int, default=32)
    parser.add_argument("--num_latents", type=int, default=32)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default="checkpoints/stage1")
    args = parser.parse_args()

    if args.embed_dim % args.heads != 0 or (args.embed_dim // args.heads) % 4 != 0:
        raise ValueError(
            f"embed_dim ({args.embed_dim}) must be divisible by heads ({args.heads}) "
            f"and head_dim must be divisible by 4 for 2D-RoPE."
        )

    if args.device == "mps" and not torch.backends.mps.is_available():
        print("MPS not available, falling back to CPU")
        device = torch.device("cpu")
    elif args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    dataset = SyntheticDocumentDataset(num_samples=32, img_size=128)
    collate_fn = OmniDocCollate(max_query_len=32)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    model = OmniDocDualEncoder(
        embed_dim=args.embed_dim,
        patch_size=args.patch_size,
        num_latents=args.num_latents,
        perceiver_depth=2,
        heads=args.heads,
        head_dim=args.embed_dim // args.heads,
        use_rope2d=True,
    )

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(dataloader) * args.epochs if args.max_steps is None else args.max_steps
    scheduler = build_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=5, num_training_steps=total_steps
    )

    history = train_stage1(
        model=model,
        dataloader=dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        epochs=args.epochs,
        max_steps=args.max_steps,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    save_path = os.path.join(args.output_dir, "omnidoc_stage1_latest.pt")
    torch.save(
        {
            "step": len(history["losses"]),
            "loss": history["losses"][-1] if history["losses"] else None,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "args": vars(args),
        },
        save_path,
    )
    print(f"Saved checkpoint to {save_path}")


if __name__ == "__main__":
    main()
