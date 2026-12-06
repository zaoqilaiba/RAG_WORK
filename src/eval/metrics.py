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


def precision_at_returned(retrieved: list[str], relevant: set[str]) -> float:
    """Compute precision over the actual number of returned results.

    公平精确率：分母用"实际返回条数"而不是固定 K。
    当系统因动态截断只返回少量结果时，用固定 K 做分母会不公平地拉低分数。
    """
    if not retrieved:
        return 0.0
    hits = set(retrieved) & relevant
    return len(hits) / len(retrieved)


def recall_at_returned(retrieved: list[str], relevant: set[str]) -> float:
    """Compute recall over the actual returned results.

    如实召回率：在"系统实际返回的那批结果"里，覆盖了多少相关文档。
    与固定 Recall@K 区别在于 K 取实际返回长度，随动态截断自适应。
    """
    if not relevant:
        return 0.0
    hits = set(retrieved) & relevant
    return len(hits) / len(relevant)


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


def ndcg_at_returned(retrieved: list[str], relevant: set[str]) -> float:
    """Compute binary nDCG over the actual number of returned results.

    服务口径：K 取实际返回长度，避免用固定 @10 预算惩罚"少而准"的
    动态截断策略；衡量的是返回列表自身的排序质量。
    """
    return ndcg_at_k(retrieved, relevant, len(retrieved))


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

    # 按"实际返回条数"计算的公平口径（针对动态截断场景）。
    # 分母随每次实际返回长度自适应，避免用固定 K 惩罚"少而准"的系统。
    precision_ret, recall_ret, ndcg_ret, returned_counts = [], [], [], []
    for result in results:
        relevant = set(result.relevant_doc_ids)
        precision_ret.append(precision_at_returned(result.retrieved_doc_ids, relevant))
        recall_ret.append(recall_at_returned(result.retrieved_doc_ids, relevant))
        ndcg_ret.append(ndcg_at_returned(result.retrieved_doc_ids, relevant))
        returned_counts.append(len(result.retrieved_doc_ids))
    summary["precision@returned"] = float(np.mean(precision_ret))
    summary["recall@returned"] = float(np.mean(recall_ret))
    summary["ndcg@returned"] = float(np.mean(ndcg_ret))
    summary["avg_returned"] = float(np.mean(returned_counts)) if returned_counts else 0.0

    retrieval_latencies = [result.retrieval_latency_ms for result in results]
    end_to_end = [result.end_to_end_latency_ms for result in results]
    summary["retrieval_p50_ms"] = percentile(retrieval_latencies, 0.50)
    summary["retrieval_p95_ms"] = percentile(retrieval_latencies, 0.95)
    summary["end_to_end_p50_ms"] = percentile(end_to_end, 0.50)
    summary["end_to_end_p95_ms"] = percentile(end_to_end, 0.95)
    return summary
