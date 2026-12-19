"""!
@file schemas.py
@brief Pydantic request/response models for the REST API.
@details Docstrings are deliberately not used on these models: FastAPI would publish them in
the OpenAPI schema. Doxygen comments are written as ## blocks instead.
@author nitya
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.analytics.engine import AnalyticsQuery
from app.services.chat_service import ChatOptions


## @brief Response of GET /health: overall status, version and per-component details.
class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    components: dict[str, Any]


# --- documents -------------------------------------------------------------
## @brief Summary of one indexed document (metadata, counts, timestamps).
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


## @brief DocumentInfo plus the vector count and, optionally, the document's chunks.
class DocumentDetail(DocumentInfo):
    vector_count: int
    chunks: list[dict] | None = None


## @brief Outcome of indexing one uploaded file, including ids of documents it replaced.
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


## @brief Response of the upload endpoint: per-file results and per-file errors.
class UploadResponse(BaseModel):
    results: list[UploadResult]
    errors: list[dict] = Field(default_factory=list)


## @brief Reindex options: which documents (None = all), recreate the collection, re-chunk the text.
class ReindexRequest(BaseModel):
    document_ids: list[str] | None = None
    recreate_collection: bool = False
    rechunk: bool = False


## @brief Outcome of a reindex run: reindexed ids, failures and duration.
class ReindexResponse(BaseModel):
    reindexed: list[str]
    failed: list[dict]
    recreated_collection: bool
    duration_ms: float


# --- chat ------------------------------------------------------------------
## @brief Chat request: the question, the session id and the ChatOptions it inherits.
class ChatRequest(ChatOptions):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field("default", min_length=1, max_length=64, pattern=r"^[\w\-]+$")


## @brief Full chat answer: text, citations, contexts, graph facts, analytics, reasoning trace,
#  evidence/validation/quality reports and per-stage timings.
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


## @brief Stored messages of one chat session.
class ChatHistoryResponse(BaseModel):
    session_id: str
    messages: list[dict]


# --- retrieval ---------------------------------------------------------------
## @brief Retrieval-only search request: query, strategy, top_k/candidate_k, reranking and filters.
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    strategy: Literal["semantic", "keyword", "hybrid", "graph"] = "hybrid"
    top_k: int = Field(5, ge=1, le=50)
    candidate_k: int | None = Field(None, ge=1, le=200)
    use_reranker: bool = True
    document_ids: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)


## @brief Search results with strategy, reranker used, candidate count, evidence report and timings.
class SearchResponse(BaseModel):
    query: str
    strategy: str
    reranker: str
    candidates: int
    timings_ms: dict[str, float]
    evidence: dict
    results: list[dict]


## @brief Knowledge graph search request: query, hop limit, fact limit and chunk count.
class GraphSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    max_hops: int = Field(2, ge=1, le=4)
    max_facts: int = Field(15, ge=1, le=100)
    top_k: int = Field(5, ge=1, le=20)


## @brief Graph search results: matched entities, facts, connecting paths, supporting chunks, graph stats.
class GraphSearchResponse(BaseModel):
    query: str
    entities: list[dict]
    facts: list[dict]
    paths: list[list[str]]
    chunks: list[dict]
    graph_stats: dict


# --- analytics -----------------------------------------------------------------
## @brief Analytics request: either a natural-language question or a structured AnalyticsQuery.
class AnalyticsRequest(BaseModel):
    question: str | None = Field(None, max_length=1000)
    query: AnalyticsQuery | None = None


## @brief Analytics result: summary, calculation, value, table, filters, chart spec and dataset info.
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
## @brief Evaluation run options: k, answer evaluation, configs to compare, LLM judge, limit, categories.
class EvaluationRequest(BaseModel):
    k: int = Field(5, ge=1, le=20)
    include_answers: bool = True
    retrieval_configs: list[str] | None = None
    answer_configs: list[str] | None = None
    llm_judge: bool = False
    limit: int | None = Field(None, ge=1, le=500)
    categories: list[str] | None = None
