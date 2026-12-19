"""!
@file conftest.py
@brief Shared pytest fixtures and test data builders.
@details
Tests run fully offline: deterministic hashing embeddings, in-memory Qdrant, a temporary
SQLite database and a mock LLM. No model downloads or paid API calls are required.
@author nitya
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import AppContainer
from app.core.config import PROJECT_ROOT, Settings
from app.core.models import Chunk, RetrievedChunk
from app.embeddings.provider import HashingEmbeddingProvider
from app.generation.llm_provider import MockLLMProvider
from app.main import create_app
from app.retrieval.reranker import LexicalOverlapReranker
from app.services.document_service import DocumentService

SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_documents"


def make_settings(tmp_path: Path, **overrides) -> Settings:
    """!
    @brief Build offline test Settings rooted at tmp_path (hashing embeddings, in-memory Qdrant, no LLM); keyword
           overrides win.
    """
    values = {
        "_env_file": None,
        "app_env": "test",
        "log_level": "WARNING",
        "data_dir": tmp_path,
        "qdrant_in_memory": True,
        "embedding_provider": "hashing",
        "reranker_enabled": False,
        "llm_provider": "none",
        "warmup_models": False,
        "min_vector_score": 0.22,  # hashing embeddings: unrelated text scores ~0.15
        "min_rerank_score": -2.0,
        "analytics_dataset_path": PROJECT_ROOT / "data" / "structured" / "retail_sales.csv",
        "evaluation_dataset_path": PROJECT_ROOT / "data" / "evaluation_dataset" / "eval_questions.json",
    }
    values.update(overrides)
    return Settings(**values)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """! @brief Offline test settings with a per-test temporary data directory."""
    return make_settings(tmp_path)


@pytest.fixture
def mock_llm() -> MockLLMProvider:
    """! @brief Mock LLM provider that records calls and returns a canned or custom response."""
    return MockLLMProvider()


@pytest.fixture
def container(settings: Settings, mock_llm: MockLLMProvider) -> Iterator[AppContainer]:
    """!
    @brief Empty AppContainer wired with hashing embeddings, the mock LLM and the lexical reranker; closed after the
           test.
    """
    c = AppContainer(
        settings, embedding_provider=HashingEmbeddingProvider(384), llm=mock_llm, reranker=LexicalOverlapReranker()
    )
    yield c
    c.close()


@pytest.fixture
def loaded_container(container: AppContainer) -> AppContainer:
    """! @brief Container with all synthetic sample documents ingested (sub-folder name = category)."""
    for path, category in DocumentService.folder_files(SAMPLE_DIR, container.settings.allowed_extensions):
        container.document_service.ingest_path(path, category=category)
    return container


@pytest.fixture
def client(loaded_container: AppContainer) -> Iterator[TestClient]:
    """! @brief FastAPI TestClient over an app built on the loaded container."""
    app = create_app(container=loaded_container)
    with TestClient(app) as test_client:
        yield test_client


def make_chunk(
    text: str,
    chunk_id: str = "c1",
    document_id: str = "doc_1",
    name: str = "doc.md",
    index: int = 0,
    section: str | None = None,
    page: int | None = None,
) -> Chunk:
    """! @brief Build a Chunk with test defaults; only the text is required."""
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_name=name,
        source_file=name,
        chunk_index=index,
        text=text,
        page_number=page,
        section=section,
        document_type="markdown",
        uploaded_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def make_retrieved(text: str, chunk_id: str = "c1", score: float = 1.0, **scores: float) -> RetrievedChunk:
    """! @brief Wrap make_chunk() in a RetrievedChunk; extra keyword scores replace the default {'vector': score}."""
    return RetrievedChunk(chunk=make_chunk(text, chunk_id=chunk_id), score=score, scores=scores or {"vector": score})
