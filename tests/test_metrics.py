"""Metric calculation tests."""

from src.eval.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank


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
