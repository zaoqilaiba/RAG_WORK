"""Ingestion validation tests."""

import pytest

from src.errors import ValidationError as AppValidationError
from src.ingestion.nodes import validate_documents


def _document(doc_id: str) -> dict:
    return {
        "doc_id": doc_id,
        "title": "Title",
        "category": "Fees",
        "card_tier": "Apex Platinum",
        "effective_year": "2024",
        "content": "Policy detail.",
    }


async def test_validation_accepts_unique_documents() -> None:
    """Unique documents should validate successfully."""
    result = await validate_documents({"raw_documents": [_document("DOC-1")]})
    assert result["validated_documents"][0].doc_id == "DOC-1"


async def test_validation_rejects_duplicate_doc_ids() -> None:
    """Duplicate doc IDs should fail validation."""
    with pytest.raises(AppValidationError):
        await validate_documents(
            {"raw_documents": [_document("DOC-1"), _document("DOC-1")]}
        )
