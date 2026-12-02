"""Rank fusion tests."""

from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.schemas import Candidate


def _candidate(doc_id: str, rank: int, source: str = "dense") -> Candidate:
    return Candidate(
        doc_id=doc_id,
        title=doc_id,
        content=doc_id,
        score=1.0 / rank,
        source=source,  # type: ignore[arg-type]
        rank=rank,
    )


def test_rrf_prefers_documents_ranked_high_in_both_lists() -> None:
    """A document high in both lists should outrank single-list hits."""
    dense = [_candidate("A", 1), _candidate("B", 2)]
    sparse = [_candidate("A", 1, "sparse"), _candidate("C", 1, "sparse")]
    fused = reciprocal_rank_fusion([dense, sparse])
    assert fused[0].doc_id == "A"
    assert all(candidate.source == "rrf" for candidate in fused)
    assert [candidate.rank for candidate in fused] == [1, 2, 3]
