"""SQLAlchemy ORM models."""

from __future__ import annotations

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, DateTime, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class Document(Base):
    """Authoritative knowledge-base document with dense and sparse indexes."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(Text, nullable=False)
    card_tier: Mapped[str] = mapped_column(Text, nullable=False)
    effective_year: Mapped[str] = mapped_column(String(8), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(1024), nullable=False)
    search_vector: Mapped[str] = mapped_column(TSVECTOR, nullable=False)
    metadata_: Mapped[dict | None] = mapped_column("metadata", JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class ChunkVariant(Base):
    """Auxiliary chunk used only for chunking-strategy comparison."""

    __tablename__ = "chunk_variants"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    variant: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    chunk_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    source_doc_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(1024), nullable=False)
    search_vector: Mapped[str] = mapped_column(TSVECTOR, nullable=False)
    meta: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class ChunkParent(Base):
    """Parent chunk that groups related source documents."""

    __tablename__ = "chunk_parents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    parent_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    group_key: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(1024), nullable=False)
    search_vector: Mapped[str] = mapped_column(TSVECTOR, nullable=False)
    source_doc_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    meta: Mapped[dict | None] = mapped_column(JSONB, nullable=True)


class ChunkChild(Base):
    """Child chunk used for precise retrieval inside a parent chunk."""

    __tablename__ = "chunk_children"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    child_id: Mapped[str] = mapped_column(String(80), unique=True, nullable=False)
    parent_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    source_doc_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(1024), nullable=False)
    search_vector: Mapped[str] = mapped_column(TSVECTOR, nullable=False)
    section_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    meta: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
