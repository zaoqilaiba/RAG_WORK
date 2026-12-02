"""Evaluation schemas."""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, Field


class EvalQuery(BaseModel):
    """One benchmark query."""

    query_id: str
    query: str
    relevant_doc_ids: list[str]
    gold_response: str = Field(default="")


@dataclass
class EvalResult:
    """Retrieval result for one query."""

    query_id: str
    retrieved_doc_ids: list[str]
    relevant_doc_ids: list[str]
    retrieval_latency_ms: float = 0.0
    end_to_end_latency_ms: float = 0.0
    metadata: dict = field(default_factory=dict)
