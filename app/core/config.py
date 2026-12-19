"""Centralised application configuration.

All settings are read from environment variables (or a `.env` file). Paths are
resolved relative to the project root unless given as absolute paths, so the
application never depends on the current working directory.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed application settings."""

    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    # --- General -----------------------------------------------------------
    app_name: str = "Fathom"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    log_json: bool = False

    # --- Storage -----------------------------------------------------------
    data_dir: Path = Path("data")
    database_url: str | None = None  # defaults to sqlite in data_dir
    upload_dir: Path | None = None
    graph_path: Path | None = None
    sample_documents_dir: Path = Path("data/sample_documents")
    analytics_dataset_path: Path = Path("data/structured/retail_sales.csv")
    evaluation_dataset_path: Path = Path("data/evaluation_dataset/eval_questions.json")
    evaluation_results_dir: Path | None = None

    # --- Ingestion ---------------------------------------------------------
    max_upload_mb: float = 20.0
    # Plain string so ALLOWED_EXTENSIONS=.pdf,.md works: pydantic-settings JSON-decodes tuple fields from env.
    allowed_extensions_csv: str = Field(".pdf,.txt,.md,.markdown", alias="allowed_extensions")
    chunk_size: int = Field(900, ge=200, le=8000, description="Target chunk size in characters")
    chunk_overlap: int = Field(150, ge=0, le=2000)

    # --- Embeddings --------------------------------------------------------
    embedding_provider: Literal["sentence_transformers", "hashing"] = "sentence_transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    embedding_batch_size: int = 32
    embedding_dimension: int = 384  # used by the hashing provider; ST models report their own

    # --- Vector store ------------------------------------------------------
    qdrant_url: str | None = None  # e.g. http://localhost:6333 ; if unset, embedded local mode is used
    qdrant_api_key: SecretStr | None = None
    qdrant_path: Path | None = None  # embedded mode storage; ":memory:" supported via qdrant_in_memory
    qdrant_in_memory: bool = False
    qdrant_collection: str = "knowledge_chunks"

    # --- Retrieval ---------------------------------------------------------
    retrieval_top_k: int = Field(5, ge=1, le=50)
    retrieval_candidate_k: int = Field(20, ge=1, le=200)
    rrf_k: int = 60
    reranker_enabled: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    min_vector_score: float = 0.30
    # ms-marco cross-encoder logit; 0.0 ~ 50% estimated relevance. Below it a passage is treated as unrelated.
    min_rerank_score: float = 0.0
    min_keyword_coverage: float = 0.34
    graph_max_hops: int = Field(2, ge=1, le=4)
    warmup_models: bool = True
    auto_ingest_samples: bool = False  # index data/sample_documents at startup if the knowledge base is empty

    # --- LLM ---------------------------------------------------------------
    llm_provider: Literal["none", "openai", "ollama"] = "none"
    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 700
    llm_timeout_seconds: float = 60.0

    # --- Orchestration -----------------------------------------------------
    router_use_llm: bool = False
    agent_max_steps: int = Field(6, ge=1, le=8)
    history_turns: int = Field(4, ge=0, le=20)

    # --- API -----------------------------------------------------------------
    # Comma-separated browser origins allowed to call the API. Empty = no CORS: the Streamlit UI
    # calls the API server-side, so only a separate browser frontend would need this.
    cors_origins: str = ""

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def allowed_extensions(self) -> tuple[str, ...]:
        return tuple(ext.strip().lower() for ext in self.allowed_extensions_csv.split(",") if ext.strip())

    # --- Derived paths -----------------------------------------------------
    def resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def data_path(self) -> Path:
        return self.resolve(self.data_dir)

    @property
    def upload_path(self) -> Path:
        return self.resolve(self.upload_dir) if self.upload_dir else self.data_path / "uploads"

    @property
    def graph_file(self) -> Path:
        return self.resolve(self.graph_path) if self.graph_path else self.data_path / "graph" / "knowledge_graph.json"

    @property
    def qdrant_storage_path(self) -> Path:
        return self.resolve(self.qdrant_path) if self.qdrant_path else self.data_path / "qdrant"

    @property
    def evaluation_results_path(self) -> Path:
        if self.evaluation_results_dir:
            return self.resolve(self.evaluation_results_dir)
        return self.data_path / "evaluation_results"

    @property
    def sqlalchemy_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{self.data_path / 'app.db'}"

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    def ensure_directories(self) -> None:
        for path in (self.data_path, self.upload_path, self.graph_file.parent, self.evaluation_results_path):
            path.mkdir(parents=True, exist_ok=True)
        if not self.qdrant_url and not self.qdrant_in_memory:
            self.qdrant_storage_path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings instance."""
    return Settings()
