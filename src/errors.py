"""Custom exceptions for the RAG system."""


class RAGError(Exception):
    """Base exception for all project errors."""


class ConfigError(RAGError):
    """Raised when configuration is invalid."""


class DatasetLoadError(RAGError):
    """Raised when a dataset file cannot be loaded."""


class ValidationError(RAGError):
    """Raised when dataset validation fails."""


class ModelPathNotFound(RAGError):
    """Raised when a configured model path does not exist."""


class EmbeddingError(RAGError):
    """Raised when embedding generation fails."""


class RerankError(RAGError):
    """Raised when reranking fails."""


class DatabaseError(RAGError):
    """Raised when database operations fail."""


class RetrievalError(RAGError):
    """Raised when retrieval workflow fails."""
