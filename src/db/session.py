"""FastAPI database session dependency."""

from __future__ import annotations

from collections.abc import AsyncIterator

from src.db.base import AsyncSessionLocal


async def get_session() -> AsyncIterator:
    """Yield an async SQLAlchemy session."""
    async with AsyncSessionLocal() as session:
        yield session
