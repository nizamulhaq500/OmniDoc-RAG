"""Evaluation metrics and DocVQA retrieval benchmarking for OmniDoc-RAG.

Provides chunked MaxSim retrieval metrics (Recall@K, MRR, nDCG@K) and
bag-of-words VQA Exact Match / Token F1. No hardcoded baseline scores are used.
"""

import argparse
import collections
import glob
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


def compute_retrieval_metrics(
    query_embeddings: torch.Tensor,
    doc_latents: torch.Tensor,
    query_masks: Optional[torch.Tensor] = None,
    target_indices: Optional[torch.Tensor] = None,
    k_values: Tuple[int, ...] = (1, 5, 10),
    chunk_size: int = 64,
) -> Dict[str, float]:
    """Compute Recall@K, MRR, and nDCG@K using chunked MaxSim scoring.

    Args:
        query_embeddings: Tensor of shape (N_q, L_q, D).
        doc_latents: Tensor of shape (N_d, K, D).
        query_masks: Optional binary mask (N_q, L_q) ignoring padding tokens.
        target_indices: Optional 1D long tensor (N_q,) giving the ground-truth
            document index for each query. Defaults to arange(N_q).
        k_values: Cutoffs for Recall@K and nDCG@K.
        chunk_size: Number of queries scored per chunk to bound peak memory.
    """
    n_queries = query_embeddings.shape[0]
    n_docs = doc_latents.shape[0]

    if target_indices is None:
        if n_queries != n_docs:
            raise ValueError(
                f"target_indices must be provided when n_queries ({n_queries}) != n_docs ({n_docs})"
            )
        targets = torch.arange(n_queries, dtype=torch.long)
    else:
        targets = target_indices.to(dtype=torch.long, device="cpu")

    q_norm = F.normalize(query_embeddings.float(), p=2, dim=-1)
    d_norm = F.normalize(doc_latents.float(), p=2, dim=-1)

    score_chunks = []
    for start in range(0, n_queries, chunk_size):
        end = min(n_queries, start + chunk_size)
        q_chunk = q_norm[start:end]
        sim = torch.einsum("b l d, c k d -> b c l k", q_chunk, d_norm)
        max_sim = sim.max(dim=-1).values
        if query_masks is not None:
            m_chunk = query_masks[start:end].unsqueeze(1).to(dtype=max_sim.dtype, device=max_sim.device)
            max_sim = max_sim * m_chunk
        score_chunks.append(max_sim.sum(dim=-1).cpu())

    scores = torch.cat(score_chunks, dim=0)  # (N_q, N_d)
    ranked_indices = torch.argsort(scores, dim=-1, descending=True)
    target_col = targets.unsqueeze(1)

    metrics: Dict[str, float] = {}
    matches = ranked_indices == target_col
    ranks = matches.nonzero(as_tuple=False)[:, 1] + 1  # 1-indexed

    for k in k_values:
        if k <= n_docs:
            hits = matches[:, :k].any(dim=-1).float()
            metrics[f"Recall@{k}"] = round(hits.mean().item() * 100.0, 2)
            ndcg = torch.where(ranks <= k, 1.0 / torch.log2(ranks.float() + 1.0), torch.zeros_like(ranks.float()))
            metrics[f"nDCG@{k}"] = round(ndcg.mean().item(), 4)

    metrics["MRR"] = round((1.0 / ranks.float()).mean().item(), 4)
    return metrics


def compute_vqa_f1_and_em(predictions: List[str], ground_truths: List[str]) -> Dict[str, float]:
    """Compute Exact Match (EM) and bag-of-words Macro Token F1."""
    if len(predictions) != len(ground_truths):
        raise ValueError(
            f"predictions length ({len(predictions)}) != ground_truths length ({len(ground_truths)})"
        )
    if not predictions:
        return {"ExactMatch": 0.0, "TokenF1": 0.0}

    exact_matches = 0
    f1_scores = []

    for pred, gt in zip(predictions, ground_truths):
        pred_norm = pred.strip().lower()
        gt_norm = gt.strip().lower()

        if pred_norm == gt_norm:
            exact_matches += 1

        pred_tokens = pred_norm.split()
        gt_tokens = gt_norm.split()

        if not pred_tokens or not gt_tokens:
            f1 = 1.0 if pred_tokens == gt_tokens else 0.0
        else:
            common = collections.Counter(pred_tokens) & collections.Counter(gt_tokens)
            num_same = sum(common.values())
            if num_same == 0:
                f1 = 0.0
            else:
                precision = num_same / len(pred_tokens)
                recall = num_same / len(gt_tokens)
                f1 = 2.0 * (precision * recall) / (precision + recall)
        f1_scores.append(f1)

    em = (exact_matches / len(predictions)) * 100.0
    mean_f1 = (sum(f1_scores) / len(f1_scores)) * 100.0
    return {"ExactMatch": round(em, 2), "TokenF1": round(mean_f1, 2)}


def generate_benchmark_summary(
    omnidoc_metrics: Dict[str, Any],
    baseline_metrics: Dict[str, Any],
    baseline_label: str = "Baseline",
) -> str:
    """Format a Markdown table comparing measured metrics without defaults."""
    def _fmt(d: Dict[str, Any], key: str) -> str:
        val = d.get(key)
        return str(val) if val is not None else "n/a"

    lines = [
        "# OmniDoc-RAG Evaluation Summary",
        "",
        f"| Metric | {baseline_label} | OmniDoc-RAG |",
        "| :--- | :--- | :--- |",
        f"| Recall@1 | {_fmt(baseline_metrics, 'Recall@1')} | {_fmt(omnidoc_metrics, 'Recall@1')} |",
        f"| Recall@5 | {_fmt(baseline_metrics, 'Recall@5')} | {_fmt(omnidoc_metrics, 'Recall@5')} |",
        f"| Recall@10 | {_fmt(baseline_metrics, 'Recall@10')} | {_fmt(omnidoc_metrics, 'Recall@10')} |",
        f"| MRR | {_fmt(baseline_metrics, 'MRR')} | {_fmt(omnidoc_metrics, 'MRR')} |",
        f"| nDCG@10 | {_fmt(baseline_metrics, 'nDCG@10')} | {_fmt(omnidoc_metrics, 'nDCG@10')} |",
    ]
    return "\n".join(lines)


def _load_docvqa_val_shard(arrow_pattern: str, max_pages: int) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """Load unique document pages and paired questions from cached DocVQA validation Arrow files."""
    from datasets import Dataset

    files = sorted(glob.glob(os.path.expanduser(arrow_pattern)))
    if not files:
        raise FileNotFoundError(f"No Arrow files matched: {arrow_pattern}")

    pages = []
    seen_docs = set()
    queries = []

    for path in files:
        ds = Dataset.from_file(path)
        for row in ds:
            doc_id = str(row["docId"])
            if doc_id not in seen_docs:
                if len(pages) >= max_pages:
                    continue
                seen_docs.add(doc_id)
                pages.append((doc_id, row["image"]))
            if doc_id in seen_docs:
                doc_idx = next(i for i, (did, _) in enumerate(pages) if did == doc_id)
                queries.append({"question": row["question"], "doc_idx": doc_idx, "doc_id": doc_id})
        if len(pages) >= max_pages:
            break

    return pages, queries


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a real OmniDoc-RAG checkpoint on DocVQA val")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/omnidoc_step_12000.pt")
    parser.add_argument(
        "--val_arrow_glob",
        type=str,
        default="~/.cache/huggingface/datasets/lmms-lab___doc_vqa/DocVQA/*/*/doc_vqa-validation-*.arrow",
    )
    parser.add_argument("--num_pages", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--save_json", type=str, default="")
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from data.pdf_processor import PDFProcessor
    from models.scaled_omni_encoder import ScaledOmniDocDualEncoder

    print(f"Loading checkpoint: {args.checkpoint} on {args.device}")
    model, meta = ScaledOmniDocDualEncoder.from_checkpoint(args.checkpoint, device=args.device)
    model.eval()
    print(f"Loaded arch={meta['arch']} step={meta['step']} epoch={meta['epoch']} loss={meta['loss']}")

    tokenizer = AutoTokenizer.from_pretrained(model.text_backbone)
    processor = PDFProcessor(target_size=(1024, 1024), normalize=True)

    pages, queries = _load_docvqa_val_shard(args.val_arrow_glob, max_pages=args.num_pages)
    print(f"Evaluating {len(queries)} questions across {len(pages)} unique DocVQA validation pages")

    t0 = time.perf_counter()
    doc_latents_list = []
    with torch.no_grad():
        for start in range(0, len(pages), args.batch_size):
            batch_imgs = [
                processor.image_to_tensor(processor.preprocess_image(img)[0])
                for _, img in pages[start : start + args.batch_size]
            ]
            imgs_t = torch.stack(batch_imgs, dim=0).to(args.device)
            doc_latents_list.append(model.encode_document(imgs_t).cpu())
    doc_latents = torch.cat(doc_latents_list, dim=0)
    doc_encode_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    q_list = []
    m_list = []
    with torch.no_grad():
        for start in range(0, len(queries), args.batch_size):
            batch_q = [q["question"] for q in queries[start : start + args.batch_size]]
            tok = tokenizer(batch_q, padding="max_length", truncation=True, max_length=64, return_tensors="pt")
            inp = tok["input_ids"].to(args.device)
            mask = tok["attention_mask"].to(args.device)
            q_list.append(model.encode_query(inp, attention_mask=mask).cpu())
            m_list.append(mask.cpu())
    q_embeds = torch.cat(q_list, dim=0)
    q_masks = torch.cat(m_list, dim=0)
    targets = torch.tensor([q["doc_idx"] for q in queries], dtype=torch.long)

    metrics = compute_retrieval_metrics(
        q_embeds, doc_latents, query_masks=q_masks, target_indices=targets, k_values=(1, 5, 10)
    )
    query_s = time.perf_counter() - t1

    n_pages = len(pages)
    harmonic_mrr = sum(1.0 / k for k in range(1, n_pages + 1)) / n_pages
    results = {
        "checkpoint": args.checkpoint,
        "checkpoint_meta": meta,
        "num_unique_pages": n_pages,
        "num_queries": len(queries),
        "metrics": metrics,
        "random_baseline_expected_mrr": round(harmonic_mrr, 4),
        "doc_encode_ms_per_page": round((doc_encode_s / n_pages) * 1000.0, 2),
        "query_plus_score_ms_per_query": round((query_s / len(queries)) * 1000.0, 2),
    }
    print(json.dumps(results, indent=2))

    if args.save_json:
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved results to {args.save_json}")


if __name__ == "__main__":
    main()
