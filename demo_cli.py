#!/usr/bin/env python3
"""Command-line demo for scoring PDF pages (or random dummy tensors) with OmniDoc-RAG.

Examples:
    python demo_cli.py --pdf path/to/file.pdf --query "What is the total revenue?"
    python demo_cli.py  # runs a quick shape/scoring smoke test on random tensors
"""

import argparse
import os
import time

import torch
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from transformers import AutoTokenizer

from data.pdf_processor import PDFProcessor
from models.scaled_omni_encoder import ScaledOmniDocDualEncoder

console = Console()


def run_demo(pdf_path: str = "", query_text: str = "What was the annual net revenue?", checkpoint: str = "checkpoints/omnidoc_step_12000.pt") -> None:
    console.print(
        Panel.fit(
            "[bold blue]OmniDoc-RAG CLI Retrieval Demo[/bold blue]\n"
            "[dim]Conv2d Patch Stem + 2D-RoPE + Perceiver Resampler + MaxSim[/dim]",
            border_style="blue",
        )
    )

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    console.print(f"Device: [bold cyan]{device.upper()}[/bold cyan]")

    if os.path.exists(checkpoint):
        encoder, meta = ScaledOmniDocDualEncoder.from_checkpoint(checkpoint, device=device)
        console.print(
            f"Loaded checkpoint [bold]{checkpoint}[/bold] "
            f"(arch={meta['arch']}, step={meta['step']}, loss={meta['loss']})"
        )
    else:
        console.print(f"[yellow]Checkpoint not found at {checkpoint}; using random weights.[/yellow]")
        encoder = ScaledOmniDocDualEncoder(embed_dim=768, patch_size=32, num_latents=64).to(device)

    encoder.eval()
    tokenizer = AutoTokenizer.from_pretrained(encoder.text_backbone)
    processor = PDFProcessor(default_dpi=150, target_size=(1024, 1024), normalize=True)

    if pdf_path:
        import pymupdf

        with pymupdf.open(pdf_path) as doc:
            num_pages = len(doc)
        console.print(f"Rendering {num_pages} pages from {pdf_path}...")
        imgs = [
            processor.image_to_tensor(processor.preprocess_image(processor.render_pdf_page(pdf_path, i))[0])
            for i in range(num_pages)
        ]
        page_images = torch.stack(imgs, dim=0).to(device)
        page_labels = [f"Page {i + 1}" for i in range(num_pages)]
    else:
        console.print("[yellow]No --pdf supplied; running smoke test on 3 synthetic noise tensors.[/yellow]")
        page_images = torch.randn(3, 3, 1024, 1024, device=device)
        page_labels = ["Synthetic Page 1", "Synthetic Page 2", "Synthetic Page 3"]

    t0 = time.perf_counter()
    with torch.no_grad():
        doc_latents = encoder.encode_document(page_images)
        tok = tokenizer(query_text, padding="max_length", truncation=True, max_length=64, return_tensors="pt").to(device)
        query_emb = encoder.encode_query(tok["input_ids"], attention_mask=tok["attention_mask"])
        scores_t = encoder.compute_retrieval_scores(query_emb, doc_latents, query_mask=tok["attention_mask"])[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    results = [(label, scores_t[i].item()) for i, label in enumerate(page_labels)]
    results.sort(key=lambda x: x[1], reverse=True)

    table = Table(title=f"MaxSim Scores for: {query_text}", border_style="blue")
    table.add_column("Rank", justify="center", style="bold")
    table.add_column("Page", justify="left")
    table.add_column("MaxSim Score", justify="right", style="cyan")

    for rank, (label, score) in enumerate(results):
        table.add_row(f"#{rank + 1}", label, f"{score:.4f}")

    console.print(table)
    console.print(
        f"Encoded {len(page_labels)} pages as {tuple(doc_latents.shape)} and scored in {elapsed_ms:.1f} ms"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="OmniDoc-RAG CLI demo")
    parser.add_argument("--pdf", type=str, default="", help="Optional path to a PDF document")
    parser.add_argument("--query", type=str, default="What was the annual net revenue?")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/omnidoc_step_12000.pt")
    args = parser.parse_args()
    run_demo(pdf_path=args.pdf, query_text=args.query, checkpoint=args.checkpoint)


if __name__ == "__main__":
    main()
