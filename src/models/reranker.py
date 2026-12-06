"""Local cross-encoder reranker wrapper."""

from __future__ import annotations

import os
from functools import lru_cache

from src.config import Settings, get_settings
from src.errors import ModelPathNotFound, RerankError


class RerankerModel:
    """Wrapper around a local BGE reranker model."""

    def __init__(self, settings: Settings | None = None) -> None:
        """Initialize the reranker and validate the model path."""
        self.settings = settings or get_settings()
        if not self.settings.reranker_model_path.exists():
            msg = f"Reranker model not found: {self.settings.reranker_model_path}"
            raise ModelPathNotFound(msg)

        self.device = self._resolve_device(self.settings.reranker_device)
        if self.device == "cpu":
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

        from FlagEmbedding import FlagReranker

        try:
            self._model = FlagReranker(
                str(self.settings.reranker_model_path),
                use_fp16=self.settings.use_fp16 and self.device == "cuda",
                normalize=self.settings.reranker_normalize,
            )
        except Exception as exc:
            msg = f"Failed to load reranker model: {exc}"
            raise RerankError(msg) from exc

    @staticmethod
    def _resolve_device(device: str) -> str:
        """Resolve the effective reranker device."""
        if device == "auto":
            try:
                import torch

                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score query/passage pairs."""
        if not pairs:
            return []
        try:
            scores = self._model.compute_score(
                [[query, passage] for query, passage in pairs]
            )
            if isinstance(scores, (int, float)):
                return [float(scores)]
            return [float(score) for score in scores]
        except Exception as exc:
            msg = f"Reranking failed: {exc}"
            raise RerankError(msg) from exc


@lru_cache(maxsize=1)
def get_reranker_model() -> RerankerModel:
    """Return a cached reranker wrapper."""
    return RerankerModel()
