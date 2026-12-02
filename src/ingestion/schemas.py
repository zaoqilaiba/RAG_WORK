"""Schemas for the ingestion workflow."""

from __future__ import annotations

from typing import TypedDict

from pydantic import BaseModel, Field


class KnowledgeDocument(BaseModel):
    """Validated knowledge-base document."""

    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    category: str = Field(min_length=1)
    card_tier: str = Field(min_length=1)
    effective_year: str = Field(min_length=1)
    content: str = Field(min_length=1)


class IngestionState(TypedDict, total=False):
    """Mutable state passed through the ingestion graph."""

    source_path: str
    raw_documents: list[dict]
    validated_documents: list[KnowledgeDocument]
    embeddings: list[list[float]]
    errors: list[str]
    stats: dict
