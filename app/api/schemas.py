"""Pydantic request/response models for the REST API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.analytics.engine import AnalyticsQuery
from app.services.chat_service import ChatOptions


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    components: dict[str, Any]


# --- documents -------------------------------------------------------------
class DocumentInfo(BaseModel):
    document_id: str
    name: str
    document_type: str
    status: str
    error: str | None = None
    category: str | None = None
    tags: list[str] = Field(default_factory=list)
    size_bytes: int
    page_count: int | None = None
    chunk_count: int
    entity_count: int
    uploaded_at: str | None = None
    indexed_at: str | None = None


class DocumentDetail(DocumentInfo):
    vector_count: int
    chunks: list[dict] | None = None


class UploadResult(BaseModel):
    document_id: str
    name: str
    status: str
    chunks: int
    entities: int
    pages: int | None = None
    message: str
    replaced_document_ids: list[str] = Field(default_factory=list)
    duration_ms: float


class UploadResponse(BaseModel):
    results: list[UploadResult]
    errors: list[dict] = Field(default_factory=list)


class ReindexRequest(BaseModel):
    document_ids: list[str] | None = None
    recreate_collection: bool = False
    rechunk: bool = False


class ReindexResponse(BaseModel):
    reindexed: list[str]
    failed: list[dict]
    recreated_collection: bool
    duration_ms: float


# --- chat ------------------------------------------------------------------
class ChatRequest(ChatOptions):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field("default", min_length=1, max_length=64, pattern=r"^[\w\-]+$")


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    mode: str
    generator: str
    notice: str | None = None
    insufficient_evidence: bool
    route: dict | None = None
    strategy: str
    retrieval_query: str
    reranker: str
    planner: str | None = None
    citations: list[dict]
    contexts: list[dict]
    graph_facts: list[dict]
    graph_paths: list[list[str]] = Field(default_factory=list)
    analytics: list[dict]
    reasoning: list[dict]
    agent_trace: list[dict]
    evidence: dict | None = None
    validation: dict | None = None
    analysis: dict | None = Field(None, description="Expected answer structure, compared items and question parts.")
    coverage: dict | None = Field(None, description="Which parts of the question the retrieved evidence covers.")
    quality: dict | None = Field(None, description="Faithfulness and completeness, reported separately.")
    generation: dict | None = Field(None, description="How the answer text was produced (LLM or extractive).")
    sources: list[dict] = Field(default_factory=list)
    fallback_used: bool = False
    timings_ms: dict[str, float]


class ChatHistoryResponse(BaseModel):
    session_id: str
    messages: list[dict]


# --- retrieval ---------------------------------------------------------------
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    strategy: Literal["semantic", "keyword", "hybrid", "graph"] = "hybrid"
    top_k: int = Field(5, ge=1, le=50)
    candidate_k: int | None = Field(None, ge=1, le=200)
    use_reranker: bool = True
    document_ids: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    query: str
    strategy: str
    reranker: str
    candidates: int
    timings_ms: dict[str, float]
    evidence: dict
    results: list[dict]


class GraphSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    max_hops: int = Field(2, ge=1, le=4)
    max_facts: int = Field(15, ge=1, le=100)
    top_k: int = Field(5, ge=1, le=20)


class GraphSearchResponse(BaseModel):
    query: str
    entities: list[dict]
    facts: list[dict]
    paths: list[list[str]]
    chunks: list[dict]
    graph_stats: dict


# --- analytics -----------------------------------------------------------------
class AnalyticsRequest(BaseModel):
    question: str | None = Field(None, max_length=1000)
    query: AnalyticsQuery | None = None


class AnalyticsResponse(BaseModel):
    operation: str
    summary: str
    calculation: str
    value: float | None
    table: list[dict]
    rows_used: int
    filters: dict
    chart: dict | None
    query: dict
    dataset: dict


# --- evaluation ------------------------------------------------------------------
class EvaluationRequest(BaseModel):
    k: int = Field(5, ge=1, le=20)
    include_answers: bool = True
    retrieval_configs: list[str] | None = None
    answer_configs: list[str] | None = None
    llm_judge: bool = False
    limit: int | None = Field(None, ge=1, le=500)
    categories: list[str] | None = None
