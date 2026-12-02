"""API request and response schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.retrieval.schemas import Evidence


class SearchRequest(BaseModel):
    """Search request body."""

    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=10)


class LatencyBreakdown(BaseModel):
    """Latency measurements in milliseconds."""

    retrieval: float = 0.0
    rerank: float = 0.0
    generation: float = 0.0
    total: float = 0.0
    detail: dict[str, float] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """Search response body."""

    answer: str
    evidence: list[Evidence]
    generation_mode: str = "extractive"
    latency_ms: LatencyBreakdown
