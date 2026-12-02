"""Configuration tests."""

import pytest
from pydantic import ValidationError

from src.config import Settings


def test_default_settings_are_valid() -> None:
    """Default settings should pass validation."""
    settings = Settings(_env_file=None)
    assert settings.final_top_k == 10
    assert settings.database_url.startswith("postgresql+asyncpg://")
    assert settings.deepseek_model == "deepseek-chat"
    assert settings.use_deepseek_answer is True


def test_top_k_hierarchy_is_enforced() -> None:
    """Dense top-k must not be smaller than final top-k."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, dense_top_k=5, final_top_k=10)
