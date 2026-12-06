"""Schemas for the retrieval workflow."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field


def merge_latency(
    left: dict[str, float] | None, right: dict[str, float] | None
) -> dict[str, float]:
    """Merge latency dictionaries emitted by parallel graph nodes."""
    merged: dict[str, float] = {}
    merged.update(left or {})
    merged.update(right or {})
    return merged


def merge_child_metadata(
    left: dict[str, dict] | None, right: dict[str, dict] | None
) -> dict[str, dict]:
    """Merge child metadata emitted by parallel child retrieval nodes."""
    merged: dict[str, dict] = {}
    merged.update(left or {})
    merged.update(right or {})
    return merged


class Candidate(BaseModel):
    """A retrieved document candidate."""

    doc_id: str
    title: str
    content: str
    score: float
    source: Literal["dense", "sparse", "rrf", "rerank"]
    rank: int | None = None


class Evidence(BaseModel):
    """Evidence item returned to API clients."""

    doc_id: str
    title: str = Field(default="")
    score: float


class RetrievalState(TypedDict, total=False):
    """Mutable state passed through the retrieval graph."""

    query: str
    retrieval_query: str
    top_k: int
    ef_search: int | None
    query_embedding: list[float]
    dense_candidates: list[Candidate]
    sparse_candidates: list[Candidate]
    child_dense_candidates: list[Candidate]
    child_sparse_candidates: list[Candidate]
    child_metadata: Annotated[dict[str, dict], merge_child_metadata]
    fused_candidates: list[Candidate]
    fused_children: list[Candidate]
    reranked_children: list[Candidate]
    rerank_topk: int
    rerank_gap: dict[str, Any]
    truncate: bool
    reranked_candidates: list[Candidate]
    llm_answer: str
    generation_mode: Literal["deepseek", "extractive"]
    answer: str
    evidence: list[Evidence]
    latency_ms: Annotated[dict[str, float], merge_latency]
    errors: list[str]
