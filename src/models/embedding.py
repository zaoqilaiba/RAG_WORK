"""Local dense embedding model wrapper."""

from __future__ import annotations

from functools import lru_cache

import torch
from sentence_transformers import SentenceTransformer

from src.config import Settings, get_settings
from src.errors import EmbeddingError, ModelPathNotFound


class EmbeddingModel:
    """Wrapper around a local SentenceTransformer embedding model."""

    def __init__(self, settings: Settings | None = None) -> None:
        """Initialize the wrapper and validate the model path."""
        self.settings = settings or get_settings()
        if not self.settings.embedding_model_path.exists():
            msg = f"Embedding model not found: {self.settings.embedding_model_path}"
            raise ModelPathNotFound(msg)
        self.device = self._resolve_device(self.settings.embedding_device)
        self._model: SentenceTransformer | None = None

    @staticmethod
    def _resolve_device(device: str) -> str:
        """Resolve the effective torch device."""
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return device

    def load(self) -> SentenceTransformer:
        """Load the model lazily."""
        if self._model is None:
            try:
                self._model = SentenceTransformer(
                    str(self.settings.embedding_model_path),
                    device=self.device,
                )
                self._model.max_seq_length = self.settings.max_seq_length
            except Exception as exc:
                msg = f"Failed to load embedding model: {exc}"
                raise EmbeddingError(msg) from exc
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Encode texts into normalized dense vectors."""
        if not texts:
            return []
        try:
            vectors = self.load().encode(
                texts,
                batch_size=self.settings.embedding_batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return [vector.tolist() for vector in vectors]
        except Exception as exc:
            msg = f"Embedding generation failed: {exc}"
            raise EmbeddingError(msg) from exc


@lru_cache(maxsize=1)
def get_embedding_model() -> EmbeddingModel:
    """Return a cached embedding model wrapper."""
    return EmbeddingModel()
