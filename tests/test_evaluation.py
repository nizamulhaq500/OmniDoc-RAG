"""Unit tests for evaluate_benchmarks.py."""

import torch

from evaluate_benchmarks import (
    compute_retrieval_metrics,
    compute_vqa_f1_and_em,
    generate_benchmark_summary,
)


def test_retrieval_metrics_exact_recovery():
    """Recall@1, nDCG@1, and MRR equal perfect scores when pairs align."""
    num_samples = 4
    queries = torch.eye(num_samples, 16).unsqueeze(1).repeat(1, 5, 1)
    docs = torch.eye(num_samples, 16).unsqueeze(1).repeat(1, 4, 1)

    metrics = compute_retrieval_metrics(queries, docs, k_values=(1, 2), chunk_size=2)

    assert metrics["Recall@1"] == 100.0
    assert metrics["Recall@2"] == 100.0
    assert metrics["nDCG@1"] == 1.0
    assert metrics["nDCG@2"] == 1.0
    assert metrics["MRR"] == 1.0


def test_retrieval_metrics_shared_target_indices():
    """Multiple queries can map to the same document index."""
    docs = torch.eye(3, 8).unsqueeze(1).repeat(1, 2, 1)
    queries = torch.stack([docs[0], docs[0], docs[2], docs[1]], dim=0)
    targets = torch.tensor([0, 0, 2, 1], dtype=torch.long)

    metrics = compute_retrieval_metrics(queries, docs, target_indices=targets, k_values=(1, 3))
    assert metrics["Recall@1"] == 100.0
    assert metrics["MRR"] == 1.0


def test_vqa_exact_match_and_token_f1():
    """Bag-of-words Token F1 counts token multiplicities accurately."""
    preds = ["net revenue is $14.2M", "table 3", "April 1998", "wrong answer"]
    gts = ["net revenue is $14.2M", "table 3", "April 1998", "correct answer"]
    results = compute_vqa_f1_and_em(preds, gts)

    assert results["ExactMatch"] == 75.0
    assert results["TokenF1"] > 70.0

    # Duplicate word check: Counter intersection gives 1 match out of 4 pred / 1 gt -> F1 = 0.40
    dup = compute_vqa_f1_and_em(["10 10 10 10"], ["10"])
    assert dup["TokenF1"] == 40.0


def test_benchmark_summary_generation():
    omni = {"Recall@1": "11.2%", "Recall@5": "27.5%", "MRR": "0.1746"}
    base = {"Recall@1": "0.5%", "Recall@5": "2.5%", "MRR": "0.0294"}
    report = generate_benchmark_summary(omni, base, baseline_label="Random / Early")

    assert "OmniDoc-RAG Evaluation Summary" in report
    assert "0.1746" in report
    assert "n/a" in report
