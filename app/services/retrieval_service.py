"""Retrieval use-case: one entry point for every retrieval strategy.

semantic -> dense vector search
keyword  -> BM25
hybrid   -> dense + BM25 fused with RRF
graph    -> knowledge-graph passages fused (RRF) with hybrid results
Each strategy optionally reranks its candidate pool with the cross-encoder.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from app.core.logging import get_logger
from app.core.models import RetrievalStrategy, RetrievedChunk
from app.graph.graph_retriever import GraphRetriever, GraphSearchResult
from app.retrieval.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from app.retrieval.keyword_retriever import KeywordRetriever
from app.retrieval.reranker import Reranker
from app.retrieval.vector_retriever import VectorRetriever
from app.retrieval.vector_store import SearchFilter

logger = get_logger(__name__)


@dataclass
class RetrievalOutcome:
    query: str
    strategy: str
    results: list[RetrievedChunk]
    reranker_status: str  # applied | disabled | unavailable
    candidates: int
    timings_ms: dict[str, float] = field(default_factory=dict)
    graph: GraphSearchResult | None = None

    @property
    def reranked(self) -> bool:
        return self.reranker_status == "applied"


class RetrievalService:
    """Single entry point for every retrieval strategy, with optional cross-encoder reranking; entry point ``search``."""

    def __init__(
        self,
        vector: VectorRetriever,
        keyword: KeywordRetriever,
        hybrid: HybridRetriever,
        graph: GraphRetriever,
        reranker: Reranker | None,
        default_top_k: int = 5,
        default_candidate_k: int = 20,
        graph_max_hops: int = 2,
        rrf_k: int = 60,
    ) -> None:
        self.vector = vector
        self.keyword = keyword
        self.hybrid = hybrid
        self.graph = graph
        self.reranker = reranker
        self.default_top_k = default_top_k
        self.default_candidate_k = default_candidate_k
        self.graph_max_hops = graph_max_hops
        self.rrf_k = rrf_k

    @property
    def reranker_available(self) -> bool:
        return self.reranker is not None and self.reranker.available

    def score_relevance(self, query: str, items: list[RetrievedChunk]) -> list[float] | None:
        """Cross-encoder relevance of ``items`` to ``query`` (input order), or ``None`` without a reranker."""
        if not items or not self.reranker_available:
            return None
        scored = {r.chunk_id: r.scores["rerank"] for r in self.reranker.rerank(query, items, len(items))}
        return [scored[item.chunk_id] for item in items]

    def search(
        self,
        query: str,
        strategy: RetrievalStrategy | str = RetrievalStrategy.HYBRID,
        *,
        top_k: int | None = None,
        candidate_k: int | None = None,
        use_reranker: bool = True,
        search_filter: SearchFilter | None = None,
    ) -> RetrievalOutcome:
        strategy = RetrievalStrategy(strategy)
        top_k = top_k or self.default_top_k
        candidate_k = max(candidate_k or self.default_candidate_k, top_k)
        rerank = use_reranker and self.reranker_available
        pool = candidate_k if rerank else top_k
        timings: dict[str, float] = {}
        graph_result: GraphSearchResult | None = None

        t0 = time.perf_counter()
        if strategy is RetrievalStrategy.SEMANTIC:
            candidates = self.vector.retrieve(query, pool, search_filter)
        elif strategy is RetrievalStrategy.KEYWORD:
            candidates = self.keyword.retrieve(query, pool, search_filter)
        elif strategy is RetrievalStrategy.HYBRID:
            candidates = self.hybrid.retrieve(query, pool, search_filter, candidate_k=candidate_k)
        else:
            graph_result = self.graph.search(
                query, max_hops=self.graph_max_hops, top_k=candidate_k, search_filter=search_filter
            )
            hybrid = self.hybrid.retrieve(query, candidate_k, search_filter, candidate_k=candidate_k)
            candidates = reciprocal_rank_fusion({"graph": graph_result.chunks, "hybrid": hybrid}, k=self.rrf_k)
            candidates = candidates[:pool]
        timings["retrieval"] = round((time.perf_counter() - t0) * 1000, 1)

        status = "disabled" if not use_reranker else "unavailable" if not rerank else "applied"
        if rerank and candidates:
            t1 = time.perf_counter()
            results = self.reranker.rerank(query, candidates, top_k)
            timings["rerank"] = round((time.perf_counter() - t1) * 1000, 1)
        else:
            results = candidates[:top_k]
        logger.info(
            "Retrieval",
            extra={
                "data": {
                    "strategy": strategy.value,
                    "candidates": len(candidates),
                    "returned": len(results),
                    "reranker": status,
                    **timings,
                }
            },
        )
        return RetrievalOutcome(query, strategy.value, results, status, len(candidates), timings, graph_result)
