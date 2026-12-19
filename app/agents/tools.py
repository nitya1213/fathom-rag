"""Controlled tool layer for the agent.

Every tool has an explicit Pydantic argument schema; arguments are validated before
execution and every tool is a fixed Python function. There is deliberately no shell,
SQL or code-execution tool - the agent can only search, inspect and run whitelisted
analytics.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from app.analytics.engine import AnalyticsQuery, AnalyticsResult
from app.core.exceptions import AppError
from app.core.models import GraphFact, RetrievedChunk
from app.core.text_utils import content_terms, extract_numbers
from app.graph.graph_retriever import GraphRetriever
from app.persistence.repositories import DocumentRepository
from app.retrieval.vector_store import SearchFilter
from app.services.analytics_service import AnalyticsService
from app.services.document_service import document_to_dict
from app.services.retrieval_service import RetrievalService


# ---------------------------------------------------------------- schemas
class SearchDocumentsArgs(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    strategy: Literal["semantic", "keyword", "hybrid", "graph"] = "hybrid"
    top_k: int = Field(5, ge=1, le=10)
    rerank: bool = True


class SearchGraphArgs(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    max_hops: int = Field(2, ge=1, le=3)


class DocumentMetadataArgs(BaseModel):
    name_contains: str | None = Field(None, max_length=200)


class ComparePassagesArgs(BaseModel):
    chunk_ids: list[str] = Field(..., min_length=2, max_length=6)


class RunAnalyticsArgs(BaseModel):
    question: str | None = Field(None, max_length=500)
    query: AnalyticsQuery | None = None


class DatasetInfoArgs(BaseModel):
    pass


@dataclass
class ToolContext:
    """Per-request settings that tools must respect (user filters, retrieval options)."""

    search_filter: SearchFilter | None = None
    use_reranker: bool = True
    top_k: int | None = None
    candidate_k: int | None = None


@dataclass
class ToolResult:
    tool: str
    ok: bool
    summary: str
    arguments: dict = field(default_factory=dict)
    data: dict = field(default_factory=dict)
    evidence: list[RetrievedChunk] = field(default_factory=list)
    graph_facts: list[GraphFact] = field(default_factory=list)
    analytics: AnalyticsResult | None = None
    duration_ms: float = 0.0

    def trace(self) -> dict:
        return {
            "tool": self.tool,
            "ok": self.ok,
            "arguments": self.arguments,
            "summary": self.summary,
            "duration_ms": self.duration_ms,
        }


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    func: Callable[[BaseModel, ToolContext], ToolResult]

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.args_model.model_json_schema()}


class ToolRegistry:
    """The only tools the agent can call: ``execute`` validates arguments against each tool's schema first."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[dict]:
        return [tool.spec() for tool in self._tools.values()]

    def describe(self) -> str:
        return "\n".join(
            f"- {t.name}: {t.description} | {json.dumps(t.args_model.model_json_schema().get('properties', {}))}"
            for t in self._tools.values()
        )

    def execute(self, name: str, arguments: dict | None, context: ToolContext | None = None) -> ToolResult:
        """Validate and run a tool. Never raises: failures are returned as ``ok=False`` results."""
        started = time.perf_counter()
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                name, False, f"Unknown tool '{name}'. Allowed: {', '.join(self._tools)}.", arguments or {}
            )
        try:
            args = tool.args_model.model_validate(arguments or {})
        except ValidationError as exc:
            errors = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            return ToolResult(name, False, f"Invalid arguments: {errors}", arguments or {})
        try:
            result = tool.func(args, context or ToolContext())
        except AppError as exc:
            result = ToolResult(name, False, exc.message)
        except Exception as exc:  # tool bugs must not crash the agent loop
            result = ToolResult(name, False, f"Tool failed: {type(exc).__name__}: {exc}")
        result.arguments = args.model_dump(mode="json", exclude_none=True)
        result.duration_ms = round((time.perf_counter() - started) * 1000, 1)
        return result


# ------------------------------------------------------------- factories
def build_tool_registry(
    retrieval: RetrievalService,
    graph: GraphRetriever,
    documents: DocumentRepository,
    analytics: AnalyticsService,
    graph_max_hops: int = 2,
) -> ToolRegistry:
    registry = ToolRegistry()

    def search_documents(args: SearchDocumentsArgs, ctx: ToolContext) -> ToolResult:
        outcome = retrieval.search(
            args.query,
            args.strategy,
            top_k=ctx.top_k or args.top_k,
            candidate_k=ctx.candidate_k,
            use_reranker=args.rerank and ctx.use_reranker,
            search_filter=ctx.search_filter,
        )
        docs = sorted({r.chunk.document_name for r in outcome.results})
        return ToolResult(
            "search_documents",
            True,
            f"{len(outcome.results)} passages from {len(docs)} document(s) via {outcome.strategy}"
            f"{' + rerank' if outcome.reranked else ''}: {', '.join(docs) or 'none'}.",
            data={"reranker": outcome.reranker_status},
            evidence=outcome.results,
        )

    def search_graph(args: SearchGraphArgs, ctx: ToolContext) -> ToolResult:
        result = graph.search(
            args.query, max_hops=min(args.max_hops, graph_max_hops + 1), search_filter=ctx.search_filter
        )
        names = ", ".join(e["label"] for e in result.entities) or "none"
        return ToolResult(
            "search_knowledge_graph",
            True,
            f"Linked entities: {names}; {len(result.facts)} facts, {len(result.chunks)} supporting passages.",
            data={"entities": result.entities, "paths": result.paths},
            evidence=result.chunks,
            graph_facts=result.facts,
        )

    def document_metadata(args: DocumentMetadataArgs, _: ToolContext) -> ToolResult:
        rows = documents.list_documents()
        if args.name_contains:
            rows = [r for r in rows if args.name_contains.lower() in r.name.lower()]
        items = [document_to_dict(r) for r in rows]
        return ToolResult(
            "get_document_metadata", True, f"{len(items)} document(s) matched.", data={"documents": items}
        )

    def compare_passages(args: ComparePassagesArgs, _: ToolContext) -> ToolResult:
        chunks = documents.get_chunks(args.chunk_ids)
        if len(chunks) < 2:
            return ToolResult("compare_passages", False, "Need at least two existing chunk IDs to compare.")
        term_sets = [set(content_terms(c.text)) for c in chunks]
        shared = set.intersection(*term_sets)
        comparison = [
            {
                "chunk_id": c.chunk_id,
                "document": c.document_name,
                "section": c.section,
                "unique_terms": sorted(terms - shared)[:12],
                "numbers": sorted(extract_numbers(c.text))[:12],
            }
            for c, terms in zip(chunks, term_sets, strict=True)
        ]
        return ToolResult(
            "compare_passages",
            True,
            f"Compared {len(chunks)} passages from {len({c.document_name for c in chunks})} document(s); "
            f"{len(shared)} shared key terms.",
            data={"shared_terms": sorted(shared)[:20], "passages": comparison},
        )

    def run_analytics(args: RunAnalyticsArgs, _: ToolContext) -> ToolResult:
        if args.query is not None:
            result = analytics.run(args.query)
        elif args.question:
            result = analytics.ask(args.question)
        else:
            return ToolResult("run_analytics", False, "Provide either 'question' or a structured 'query'.")
        return ToolResult("run_analytics", True, result.summary, data=result.to_dict(), analytics=result)

    def dataset_info(_: DatasetInfoArgs, __: ToolContext) -> ToolResult:
        info = analytics.dataset_info()
        return ToolResult(
            "get_dataset_info",
            True,
            f"{info['name']}: {info['rows']} rows, columns {', '.join(info['columns'])}.",
            data=info,
        )

    registry.register(
        Tool(
            "search_documents",
            "Search the document knowledge base for passages.",
            SearchDocumentsArgs,
            search_documents,
        )
    )
    registry.register(
        Tool(
            "search_knowledge_graph",
            "Find entities and relationships (multi-hop) in the knowledge graph.",
            SearchGraphArgs,
            search_graph,
        )
    )
    registry.register(
        Tool(
            "get_document_metadata",
            "List indexed documents and their metadata.",
            DocumentMetadataArgs,
            document_metadata,
        )
    )
    registry.register(
        Tool(
            "compare_passages",
            "Compare retrieved passages (shared/unique terms, numbers).",
            ComparePassagesArgs,
            compare_passages,
        )
    )
    registry.register(
        Tool(
            "run_analytics",
            "Run a validated calculation (aggregate, rank, share, trend, period comparison) on the structured dataset.",
            RunAnalyticsArgs,
            run_analytics,
        )
    )
    registry.register(
        Tool(
            "get_dataset_info",
            "Describe the structured dataset (columns, rows, date range).",
            DatasetInfoArgs,
            dataset_info,
        )
    )
    return registry
