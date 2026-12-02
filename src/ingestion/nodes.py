"""Nodes for the LangGraph ingestion workflow."""

from __future__ import annotations

import json
from pathlib import Path

from src.db.base import session_scope
from src.db.repository import (
    count_documents,
    ensure_indexes,
    upsert_chunk_children,
    upsert_chunk_parents,
)
from src.db.repository import (
    upsert_documents as repo_upsert_documents,
)
from src.errors import DatasetLoadError, ValidationError
from src.eval.chunking import build_parent_child_chunks
from src.ingestion.schemas import IngestionState, KnowledgeDocument
from src.models.embedding import get_embedding_model


async def load_documents(state: IngestionState) -> dict:
    """Load raw JSON documents from the configured source path."""
    path = Path(state["source_path"])
    try:
        with path.open("r", encoding="utf-8") as handle:
            documents = json.load(handle)
    except Exception as exc:
        msg = f"Failed to load dataset from {path}: {exc}"
        raise DatasetLoadError(msg) from exc

    if not isinstance(documents, list):
        msg = "Dataset root must be a JSON array"
        raise DatasetLoadError(msg)
    return {"raw_documents": documents}


async def validate_documents(state: IngestionState) -> dict:
    """Validate documents and reject duplicate doc IDs."""
    validated: list[KnowledgeDocument] = []
    seen: set[str] = set()
    for index, raw in enumerate(state.get("raw_documents", []), start=1):
        try:
            document = KnowledgeDocument.model_validate(raw)
        except Exception as exc:
            msg = f"Invalid document at index {index}: {exc}"
            raise ValidationError(msg) from exc
        if document.doc_id in seen:
            msg = f"Duplicate doc_id detected: {document.doc_id}"
            raise ValidationError(msg)
        seen.add(document.doc_id)
        validated.append(document)
    return {"validated_documents": validated}


def _document_text(document: KnowledgeDocument) -> str:
    """Build the text passed to the embedding model."""
    return (
        f"{document.title}\n"
        f"Category: {document.category}\n"
        f"Card: {document.card_tier}\n"
        f"Year: {document.effective_year}\n"
        f"{document.content}"
    )


async def embed_documents(state: IngestionState) -> dict:
    """Generate dense embeddings for all validated documents."""
    documents = state.get("validated_documents", [])
    texts = [_document_text(document) for document in documents]
    embeddings = get_embedding_model().encode(texts)
    if len(embeddings) != len(documents):
        msg = "Embedding count does not match document count"
        raise ValidationError(msg)
    return {"embeddings": embeddings}


async def upsert_documents(state: IngestionState) -> dict:
    """Upsert documents and embeddings into PostgreSQL."""
    documents = state.get("validated_documents", [])
    embeddings = state.get("embeddings", [])
    rows = []
    for document, embedding in zip(documents, embeddings, strict=True):
        rows.append(
            {
                "doc_id": document.doc_id,
                "title": document.title,
                "category": document.category,
                "card_tier": document.card_tier,
                "effective_year": document.effective_year,
                "content": document.content,
                "embedding": embedding,
            }
        )

    async with session_scope() as session:
        affected = await repo_upsert_documents(session, rows)
        total = await count_documents(session)
    return {"stats": {"upserted": affected, "total_documents": total}}


async def build_parent_child_chunks_for_ingestion(state: IngestionState) -> dict:
    """Build and persist parent-child chunks for the main retrieval workflow."""
    documents = [document.model_dump() for document in state.get("validated_documents", [])]
    parents, children = build_parent_child_chunks(documents)
    model = get_embedding_model()

    parent_rows = [
        {**parent, "embedding": embedding}
        for parent, embedding in zip(
            parents, model.encode([parent["text"] for parent in parents]), strict=True
        )
    ]
    child_rows = [
        {**child, "embedding": embedding}
        for child, embedding in zip(
            children, model.encode([child["text"] for child in children]), strict=True
        )
    ]

    async with session_scope() as session:
        parent_count = await upsert_chunk_parents(session, parent_rows)
        child_count = await upsert_chunk_children(session, child_rows)

    stats = dict(state.get("stats", {}))
    stats.update({"parent_chunks": parent_count, "child_chunks": child_count})
    return {"stats": stats}


async def create_indexes(state: IngestionState) -> dict:
    """Create HNSW and GIN indexes if needed."""
    from src.config import get_settings

    async with session_scope() as session:
        await ensure_indexes(session, get_settings())
    return {}


async def report_ingestion(state: IngestionState) -> dict:
    """Produce final ingestion statistics."""
    stats = dict(state.get("stats", {}))
    stats["validated"] = len(state.get("validated_documents", []))
    stats["embedded"] = len(state.get("embeddings", []))
    stats["errors"] = list(state.get("errors", []))
    return {"stats": stats}
