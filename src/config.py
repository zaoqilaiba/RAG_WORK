"""Central configuration for the RAG system."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: str = Field(default="local", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    db_host: str = Field(default="127.0.0.1", alias="DB_HOST")
    db_port: int = Field(default=5432, alias="DB_PORT")
    db_user: str = Field(default="postgres", alias="DB_USER")
    db_password: str = Field(default="postgres", alias="DB_PASSWORD")
    db_name: str = Field(default="rag_work", alias="DB_NAME")

    data_dir: Path = Field(default=Path("data"), alias="DATA_DIR")
    kb_documents_file: Path = Field(
        default=Path("data/kb_documents.json"), alias="KB_DOCUMENTS_FILE"
    )
    eval_queries_file: Path = Field(
        default=Path("data/eval_queries.json"), alias="EVAL_QUERIES_FILE"
    )
    results_dir: Path = Field(default=Path("reports"), alias="RESULTS_DIR")
    figures_dir: Path = Field(default=Path("reports/figures"), alias="FIGURES_DIR")

    embedding_model_path: Path = Field(
        default=Path("D:/study/model/ai_models/embedding/BAAI/bge-large-en-v1.5"),
        alias="EMBEDDING_MODEL_PATH",
    )
    reranker_model_path: Path = Field(
        default=Path("D:/study/model/ai_models/rerank/BAAI/bge-reranker-v2-m3"),
        alias="RERANKER_MODEL_PATH",
    )
    embedding_device: str = Field(default="auto", alias="EMBEDDING_DEVICE")
    reranker_device: str = Field(default="auto", alias="RERANKER_DEVICE")
    reranker_normalize: bool = Field(default=True, alias="RERANKER_NORMALIZE")
    use_fp16: bool = Field(default=True, alias="USE_FP16")
    embedding_batch_size: int = Field(default=16, alias="EMBEDDING_BATCH_SIZE")
    rerank_batch_size: int = Field(default=16, alias="RERANK_BATCH_SIZE")
    max_seq_length: int = Field(default=512, alias="MAX_SEQ_LENGTH")

    dense_top_k: int = Field(default=50, alias="DENSE_TOP_K")
    sparse_top_k: int = Field(default=50, alias="SPARSE_TOP_K")
    fused_top_k: int = Field(default=15, alias="FUSED_TOP_K")
    final_top_k: int = Field(default=10, alias="FINAL_TOP_K")
    rrf_k: int = Field(default=60, alias="RRF_K")

    rerank_max_topk: int = Field(default=10, alias="RERANK_MAX_TOPK")
    rerank_min_topk: int = Field(default=1, alias="RERANK_MIN_TOPK")
    rerank_gap_ratio: float = Field(default=0.2, alias="RERANK_GAP_RATIO")
    rerank_gap_abs: float = Field(default=0.05, alias="RERANK_GAP_ABS")

    hnsw_m: int = Field(default=16, alias="HNSW_M")
    hnsw_ef_construction: int = Field(default=64, alias="HNSW_EF_CONSTRUCTION")
    ef_search_values: list[int] = Field(
        default_factory=lambda: [40, 80, 120], alias="EF_SEARCH_VALUES"
    )

    use_deepseek_answer: bool = Field(default=True, alias="USE_DEEPSEEK_ANSWER")
    deepseek_api_key: str | None = Field(default=None, alias="DEEPSEEK_API_KEY")
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com/v1", alias="DEEPSEEK_BASE_URL"
    )
    deepseek_model: str = Field(default="deepseek-chat", alias="DEEPSEEK_MODEL")
    deepseek_temperature: float = Field(
        default=0.2, alias="DEEPSEEK_TEMPERATURE"
    )
    deepseek_max_tokens: int = Field(default=2000, alias="DEEPSEEK_MAX_TOKENS")
    deepseek_timeout_seconds: int = Field(
        default=60, alias="DEEPSEEK_TIMEOUT_SECONDS"
    )

    @property
    def database_url(self) -> str:
        """Return the SQLAlchemy async database URL."""
        return (
            f"postgresql+asyncpg://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    @field_validator("embedding_device", "reranker_device")
    @classmethod
    def validate_device(cls, value: str) -> str:
        """Ensure device values are supported."""
        normalized = value.lower()
        if normalized not in {"auto", "cuda", "cpu"}:
            msg = "Device must be one of: auto, cuda, cpu"
            raise ValueError(msg)
        return normalized

    @field_validator(
        "dense_top_k",
        "sparse_top_k",
        "fused_top_k",
        "final_top_k",
        "rrf_k",
        "rerank_max_topk",
        "rerank_min_topk",
        "embedding_batch_size",
        "rerank_batch_size",
        "max_seq_length",
        "deepseek_max_tokens",
        "deepseek_timeout_seconds",
    )
    @classmethod
    def validate_positive(cls, value: int) -> int:
        """Ensure numeric controls are positive."""
        if value <= 0:
            msg = "Numeric controls must be positive"
            raise ValueError(msg)
        return value

    @field_validator("deepseek_temperature")
    @classmethod
    def validate_temperature(cls, value: float) -> float:
        """Ensure DeepSeek temperature is within the supported range."""
        if not 0.0 <= value <= 2.0:
            msg = "DEEPSEEK_TEMPERATURE must be between 0 and 2"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def validate_top_k_hierarchy(self) -> Settings:
        """Ensure candidate limits are ordered correctly."""
        if not (self.dense_top_k >= self.final_top_k):
            msg = "DENSE_TOP_K must be greater than or equal to FINAL_TOP_K"
            raise ValueError(msg)
        if not (self.sparse_top_k >= self.final_top_k):
            msg = "SPARSE_TOP_K must be greater than or equal to FINAL_TOP_K"
            raise ValueError(msg)
        if not (self.fused_top_k >= self.final_top_k):
            msg = "FUSED_TOP_K must be greater than or equal to FINAL_TOP_K"
            raise ValueError(msg)
        if not (self.rerank_max_topk >= self.rerank_min_topk):
            msg = "RERANK_MAX_TOPK must be greater than or equal to RERANK_MIN_TOPK"
            raise ValueError(msg)
        if not (self.fused_top_k >= self.rerank_max_topk):
            msg = "FUSED_TOP_K must be greater than or equal to RERANK_MAX_TOPK"
            raise ValueError(msg)
        if not (0.0 <= self.rerank_gap_ratio <= 1.0):
            msg = "RERANK_GAP_RATIO must be between 0 and 1"
            raise ValueError(msg)
        if self.rerank_gap_abs < 0.0:
            msg = "RERANK_GAP_ABS must be non-negative"
            raise ValueError(msg)
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached settings instance."""
    return Settings()
