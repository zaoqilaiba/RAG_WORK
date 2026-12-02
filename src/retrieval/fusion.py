"""Rank fusion helpers."""

from __future__ import annotations

from src.retrieval.schemas import Candidate


def reciprocal_rank_fusion(
    ranked_lists: list[list[Candidate]],
    k: int = 60,
) -> list[Candidate]:
    """Fuse multiple ranked lists using Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    best: dict[str, Candidate] = {}

    for candidates in ranked_lists:
        for candidate in candidates:
            rank = candidate.rank
            if rank is None:
                rank = 1
            scores[candidate.doc_id] = scores.get(candidate.doc_id, 0.0) + 1.0 / (
                k + rank
            )
            if candidate.doc_id not in best:
                best[candidate.doc_id] = candidate

    fused = []
    for doc_id, score in scores.items():
        base = best[doc_id]
        fused.append(
            Candidate(
                doc_id=doc_id,
                title=base.title,
                content=base.content,
                score=score,
                source="rrf",
            )
        )
    fused.sort(key=lambda item: item.score, reverse=True)
    for rank, candidate in enumerate(fused, start=1):
        candidate.rank = rank
    return fused
