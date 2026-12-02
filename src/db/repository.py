"""Database access helpers for documents and chunk variants."""

from __future__ import annotations

from typing import Any

from sqlalchemy import String, func, literal, select, text
from sqlalchemy.dialects.postgresql import insert

from src.config import Settings
from src.db.models import ChunkChild, ChunkParent, ChunkVariant, Document


async def ensure_indexes(session, settings: Settings) -> None:
    """Create pgvector and full-text indexes idempotently."""
    statements = [
        "CREATE EXTENSION IF NOT EXISTS vector",
        (
            "CREATE INDEX IF NOT EXISTS ix_documents_embedding_hnsw "
            "ON documents USING hnsw (embedding vector_cosine_ops) "
            f"WITH (m = {settings.hnsw_m}, ef_construction = {settings.hnsw_ef_construction})"
        ),
        (
            "CREATE INDEX IF NOT EXISTS ix_documents_search_vector_gin "
            "ON documents USING gin (search_vector)"
        ),
        (
            "CREATE INDEX IF NOT EXISTS ix_chunk_variants_embedding_hnsw "
            "ON chunk_variants USING hnsw (embedding vector_cosine_ops) "
            f"WITH (m = {settings.hnsw_m}, ef_construction = {settings.hnsw_ef_construction})"
        ),
        (
            "CREATE INDEX IF NOT EXISTS ix_chunk_variants_search_vector_gin "
            "ON chunk_variants USING gin (search_vector)"
        ),
        (
            "CREATE INDEX IF NOT EXISTS ix_chunk_parents_embedding_hnsw "
            "ON chunk_parents USING hnsw (embedding vector_cosine_ops) "
            f"WITH (m = {settings.hnsw_m}, ef_construction = {settings.hnsw_ef_construction})"
        ),
        (
            "CREATE INDEX IF NOT EXISTS ix_chunk_parents_search_vector_gin "
            "ON chunk_parents USING gin (search_vector)"
        ),
        (
            "CREATE INDEX IF NOT EXISTS ix_chunk_children_embedding_hnsw "
            "ON chunk_children USING hnsw (embedding vector_cosine_ops) "
            f"WITH (m = {settings.hnsw_m}, ef_construction = {settings.hnsw_ef_construction})"
        ),
        (
            "CREATE INDEX IF NOT EXISTS ix_chunk_children_search_vector_gin "
            "ON chunk_children USING gin (search_vector)"
        ),
    ]
    for statement in statements:
        await session.execute(text(statement))


async def set_ef_search(session, ef_search: int) -> None:
    """Set the HNSW ef_search parameter for the current transaction."""
    await session.execute(text(f"SET LOCAL hnsw.ef_search = {int(ef_search)}"))


async def upsert_documents(session, rows: list[dict[str, Any]]) -> int:
    """Insert or update document rows and return the affected count."""
    if not rows:
        return 0

    values = []
    for row in rows:
        search_text = f"{row['title']}\n{row['category']}\n{row['card_tier']}\n{row['content']}"
        values.append(
            {
                "doc_id": row["doc_id"],
                "title": row["title"],
                "category": row["category"],
                "card_tier": row["card_tier"],
                "effective_year": row["effective_year"],
                "content": row["content"],
                "embedding": row["embedding"],
                "search_vector": func.to_tsvector("english", literal(search_text)),
                "metadata": {
                    "category": row["category"],
                    "card_tier": row["card_tier"],
                    "effective_year": row["effective_year"],
                },
            }
        )

    stmt = insert(Document).values(values)
    stmt = stmt.on_conflict_do_update(
        index_elements=["doc_id"],
        set_={
            "title": stmt.excluded.title,
            "category": stmt.excluded.category,
            "card_tier": stmt.excluded.card_tier,
            "effective_year": stmt.excluded.effective_year,
            "content": stmt.excluded.content,
            "embedding": stmt.excluded.embedding,
            "search_vector": stmt.excluded.search_vector,
            "metadata": stmt.excluded["metadata"],
            "updated_at": func.now(),
        },
    )
    await session.execute(stmt)
    return len(values)


async def count_documents(session) -> int:
    """Return the number of documents in the main table."""
    result = await session.execute(select(func.count()).select_from(Document))
    return int(result.scalar_one())


async def get_documents_by_doc_ids(
    session,
    doc_ids: list[str],
) -> dict[str, dict[str, Any]]:
    """Fetch document rows by original document IDs."""
    if not doc_ids:
        return {}
    result = await session.execute(
        select(Document).where(Document.doc_id.in_(doc_ids))
    )
    return {
        row.doc_id: {
            "doc_id": row.doc_id,
            "title": row.title,
            "content": row.content,
        }
        for row in result.scalars().all()
    }


async def dense_search(
    session,
    query_embedding: list[float],
    top_k: int,
    ef_search: int | None = None,
) -> list[dict[str, Any]]:
    """Run pgvector cosine similarity search over documents."""
    if ef_search is not None:
        await set_ef_search(session, ef_search)

    distance = Document.embedding.cosine_distance(query_embedding).label("distance")
    result = await session.execute(
        select(Document, distance).order_by(distance).limit(top_k)
    )
    candidates = []
    for rank, row in enumerate(result.all(), start=1):
        doc = row[0]
        candidates.append(
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "content": doc.content,
                "score": 1.0 - float(row.distance),
                "source": "dense",
                "rank": rank,
            }
        )
    return candidates


async def sparse_search(
    session,
    query: str,
    top_k: int,
) -> list[dict[str, Any]]:
    """Run PostgreSQL full-text search over documents."""
    tsquery = func.plainto_tsquery("english", query)
    score = func.ts_rank(Document.search_vector, tsquery).label("score")
    result = await session.execute(
        select(Document, score)
        .where(Document.search_vector.op("@@")(tsquery))
        .order_by(score.desc())
        .limit(top_k)
    )
    candidates = []
    for rank, row in enumerate(result.all(), start=1):
        doc = row[0]
        candidates.append(
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "content": doc.content,
                "score": float(row.score),
                "source": "sparse",
                "rank": rank,
            }
        )
    return candidates


async def upsert_chunk_variants(session, rows: list[dict[str, Any]]) -> int:
    """Insert or update chunk variants used for comparison."""
    if not rows:
        return 0

    values = []
    for row in rows:
        values.append(
            {
                "variant": row["variant"],
                "chunk_id": row["chunk_id"],
                "source_doc_ids": row["source_doc_ids"],
                "text": row["text"],
                "embedding": row["embedding"],
                "search_vector": func.to_tsvector("english", literal(row["text"])),
                "meta": row.get("meta", {}),
            }
        )

    stmt = insert(ChunkVariant).values(values)
    stmt = stmt.on_conflict_do_update(
        index_elements=["chunk_id"],
        set_={
            "variant": stmt.excluded.variant,
            "source_doc_ids": stmt.excluded.source_doc_ids,
            "text": stmt.excluded.text,
            "embedding": stmt.excluded.embedding,
            "search_vector": stmt.excluded.search_vector,
            "meta": stmt.excluded.meta,
        },
    )
    await session.execute(stmt)
    return len(values)


async def chunk_variant_dense_search(
    session,
    query_embedding: list[float],
    variant: str,
    top_k: int,
    ef_search: int | None = None,
) -> list[dict[str, Any]]:
    """Run dense search over a chunk variant."""
    if ef_search is not None:
        await set_ef_search(session, ef_search)

    distance = ChunkVariant.embedding.cosine_distance(query_embedding).label("distance")
    result = await session.execute(
        select(ChunkVariant, distance)
        .where(ChunkVariant.variant == variant)
        .order_by(distance)
        .limit(top_k)
    )
    hits = []
    for row in result.all():
        chunk = row[0]
        hits.append(
            {
                "chunk_id": chunk.chunk_id,
                "source_doc_ids": list(chunk.source_doc_ids),
                "score": 1.0 - float(row.distance),
            }
        )
    return hits


async def upsert_chunk_parents(session, rows: list[dict[str, Any]]) -> int:
    """Insert or update parent chunks."""
    if not rows:
        return 0

    values = [
        {
            "parent_id": row["parent_id"],
            "group_key": row["group_key"],
            "text": row["text"],
            "embedding": row["embedding"],
            "search_vector": func.to_tsvector("english", literal(row["text"])),
            "source_doc_ids": row["source_doc_ids"],
            "meta": row.get("meta", {}),
        }
        for row in rows
    ]
    stmt = insert(ChunkParent).values(values)
    stmt = stmt.on_conflict_do_update(
        index_elements=["parent_id"],
        set_={
            "group_key": stmt.excluded.group_key,
            "text": stmt.excluded.text,
            "embedding": stmt.excluded.embedding,
            "search_vector": stmt.excluded.search_vector,
            "source_doc_ids": stmt.excluded.source_doc_ids,
            "meta": stmt.excluded.meta,
        },
    )
    await session.execute(stmt)
    return len(values)


async def upsert_chunk_children(session, rows: list[dict[str, Any]]) -> int:
    """Insert or update child chunks."""
    if not rows:
        return 0

    values = [
        {
            "child_id": row["child_id"],
            "parent_id": row["parent_id"],
            "source_doc_ids": row["source_doc_ids"],
            "text": row["text"],
            "embedding": row["embedding"],
            "search_vector": func.to_tsvector("english", literal(row["text"])),
            "section_type": row.get("section_type", "fixed_window"),
            "meta": row.get("meta", {}),
        }
        for row in rows
    ]
    stmt = insert(ChunkChild).values(values)
    stmt = stmt.on_conflict_do_update(
        index_elements=["child_id"],
        set_={
            "parent_id": stmt.excluded.parent_id,
            "source_doc_ids": stmt.excluded.source_doc_ids,
            "text": stmt.excluded.text,
            "embedding": stmt.excluded.embedding,
            "search_vector": stmt.excluded.search_vector,
            "section_type": stmt.excluded.section_type,
            "meta": stmt.excluded.meta,
        },
    )
    await session.execute(stmt)
    return len(values)


async def child_dense_search(
    session,
    query_embedding: list[float],
    top_k: int,
    ef_search: int | None = None,
) -> list[dict[str, Any]]:
    """Run dense search over child chunks."""
    if ef_search is not None:
        await set_ef_search(session, ef_search)

    distance = ChunkChild.embedding.cosine_distance(query_embedding).label("distance")
    result = await session.execute(
        select(ChunkChild, distance).order_by(distance).limit(top_k)
    )
    hits = []
    for row in result.all():
        child = row[0]
        hits.append(
            {
                "child_id": child.child_id,
                "parent_id": child.parent_id,
                "source_doc_ids": list(child.source_doc_ids),
                "text": child.text,
                "score": 1.0 - float(row.distance),
            }
        )
    return hits


async def child_sparse_search(
    session,
    query: str,
    top_k: int,
) -> list[dict[str, Any]]:
    """Run full-text search over child chunks with OR semantics."""
    tsquery = func.to_tsquery(
        "english",
        func.replace(
            func.cast(func.plainto_tsquery("english", query), String),
            "&",
            " | ",
        ),
    )
    score = func.ts_rank(ChunkChild.search_vector, tsquery).label("score")
    result = await session.execute(
        select(ChunkChild, score)
        .where(ChunkChild.search_vector.op("@@")(tsquery))
        .order_by(score.desc())
        .limit(top_k)
    )
    hits = []
    for row in result.all():
        child = row[0]
        hits.append(
            {
                "child_id": child.child_id,
                "parent_id": child.parent_id,
                "source_doc_ids": list(child.source_doc_ids),
                "text": child.text,
                "score": float(row.score),
            }
        )
    return hits


async def get_chunk_parents(
    session,
    parent_ids: list[str],
) -> dict[str, dict[str, Any]]:
    """Fetch parent chunks by ID."""
    if not parent_ids:
        return {}
    result = await session.execute(
        select(ChunkParent).where(ChunkParent.parent_id.in_(parent_ids))
    )
    return {
        row.parent_id: {
            "parent_id": row.parent_id,
            "group_key": row.group_key,
            "text": row.text,
            "source_doc_ids": list(row.source_doc_ids),
            "meta": row.meta or {},
        }
        for row in result.scalars().all()
    }
