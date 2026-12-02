"""Retrieval evaluation metrics."""

from __future__ import annotations

import math

import numpy as np

from src.eval.schemas import EvalResult


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Compute Recall@K."""
    if not relevant:
        return 0.0
    hits = set(retrieved[:k]) & relevant
    return len(hits) / len(relevant)


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Compute Precision@K."""
    if k <= 0:
        return 0.0
    hits = set(retrieved[:k]) & relevant
    return len(hits) / k


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """Compute reciprocal rank of the first relevant result."""
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Compute binary nDCG@K."""
    dcg = 0.0
    for index, doc_id in enumerate(retrieved[:k], start=1):
        gain = 1.0 if doc_id in relevant else 0.0
        dcg += gain / math.log2(index + 1)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def percentile(values: list[float], fraction: float) -> float:
    """Compute a percentile from millisecond values."""
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=float), fraction * 100))


def aggregate_results(results: list[EvalResult], k_values: tuple[int, ...] = (5, 10)) -> dict:
    """Aggregate metric values over all evaluation results."""
    summary: dict[str, float] = {}
    for k in k_values:
        recalls, precisions, ndcgs = [], [], []
        for result in results:
            relevant = set(result.relevant_doc_ids)
            recalls.append(recall_at_k(result.retrieved_doc_ids, relevant, k))
            precisions.append(precision_at_k(result.retrieved_doc_ids, relevant, k))
            ndcgs.append(ndcg_at_k(result.retrieved_doc_ids, relevant, k))
        summary[f"recall@{k}"] = float(np.mean(recalls))
        summary[f"precision@{k}"] = float(np.mean(precisions))
        summary[f"ndcg@{k}"] = float(np.mean(ndcgs))

    summary["mrr"] = float(
        np.mean(
            [
                reciprocal_rank(result.retrieved_doc_ids, set(result.relevant_doc_ids))
                for result in results
            ]
        )
    )
    retrieval_latencies = [result.retrieval_latency_ms for result in results]
    end_to_end = [result.end_to_end_latency_ms for result in results]
    summary["retrieval_p50_ms"] = percentile(retrieval_latencies, 0.50)
    summary["retrieval_p95_ms"] = percentile(retrieval_latencies, 0.95)
    summary["end_to_end_p50_ms"] = percentile(end_to_end, 0.50)
    summary["end_to_end_p95_ms"] = percentile(end_to_end, 0.95)
    return summary
