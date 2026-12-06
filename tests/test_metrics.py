"""Metric calculation tests."""

from src.eval.metrics import (
    ndcg_at_k,
    ndcg_at_returned,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_precision_and_mrr() -> None:
    """Basic metrics should match manual calculation."""
    retrieved = ["DOC-2", "DOC-1", "DOC-3"]
    relevant = {"DOC-1", "DOC-4"}
    assert recall_at_k(retrieved, relevant, 3) == 0.5
    assert precision_at_k(retrieved, relevant, 3) == 1 / 3
    assert reciprocal_rank(retrieved, relevant) == 0.5


def test_ndcg_binary_gains() -> None:
    """nDCG should score earlier relevant hits higher."""
    relevant = {"DOC-1", "DOC-2"}
    assert ndcg_at_k(["DOC-1", "DOC-2"], relevant, 2) == 1.0
    assert ndcg_at_k(["DOC-X", "DOC-1"], relevant, 2) < 1.0


def test_ndcg_at_returned_uses_actual_length() -> None:
    """Returned-length nDCG should not penalize an intentionally short list."""
    full_relevant = {"DOC-1", "DOC-2", "DOC-3"}
    assert ndcg_at_returned(["DOC-1"], full_relevant) == 1.0
    assert ndcg_at_k(["DOC-1"], full_relevant, 3) < 1.0
    assert ndcg_at_returned([], full_relevant) == 0.0
    assert ndcg_at_returned(["DOC-X", "DOC-1"], {"DOC-1"}) < 1.0
