"""API schema tests."""

import pytest
from pydantic import ValidationError

from src.api.schemas import SearchRequest


def test_search_request_defaults() -> None:
    """SearchRequest should default top_k to five."""
    request = SearchRequest(query="balance transfer fee")
    assert request.top_k == 5


def test_search_request_rejects_invalid_top_k() -> None:
    """top_k must be positive."""
    with pytest.raises(ValidationError):
        SearchRequest(query="fee", top_k=0)
