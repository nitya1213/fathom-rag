"""!
@file hybrid_retriever.py
@brief Hybrid retrieval: dense + BM25 results merged with Reciprocal Rank Fusion (RRF).
@details
RRF score for a document d over ranked lists L:

    rrf(d) = sum_{l in L} w_l / (k + rank_l(d))

It uses ranks rather than raw scores, so cosine similarities (0..1) and BM25 scores
(unbounded) can be combined without fragile score normalisation. ``k`` (default 60)
dampens the influence of top ranks so a document ranked well by both retrievers beats
one ranked first by only one of them.
@author nitya
"""

from __future__ import annotations

from app.core.models import RetrievedChunk
from app.retrieval.keyword_retriever import KeywordRetriever
from app.retrieval.vector_retriever import VectorRetriever
from app.retrieval.vector_store import SearchFilter


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[RetrievedChunk]],
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[RetrievedChunk]:
    """!
    @brief Fuse several ranked lists. Per-retriever scores and ranks are preserved in ``scores``.
    @param ranked_lists Results per retriever name (e.g. "vector", "bm25"), best first.
    @param k RRF damping constant.
    @param weights Weight per retriever name; missing names default to 1.0.
    @return Deep copies of the results ordered by RRF score; ``score`` and ``scores["rrf"]`` hold the
    fused score, ``scores["<name>_rank"]`` the rank in each list, and ``retriever`` is "hybrid" when
    more than one list was fused.
    """
    weights = weights or {}
    fused: dict[str, RetrievedChunk] = {}
    rrf_scores: dict[str, float] = {}
    for name, results in ranked_lists.items():
        weight = weights.get(name, 1.0)
        for rank, item in enumerate(results, start=1):
            cid = item.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + weight / (k + rank)
            if cid not in fused:
                fused[cid] = item.model_copy(deep=True)
                fused[cid].scores = {}
            fused[cid].scores.update(item.scores)
            fused[cid].scores[f"{name}_rank"] = float(rank)
    ordered = sorted(fused.values(), key=lambda r: rrf_scores[r.chunk_id], reverse=True)
    for item in ordered:
        item.score = rrf_scores[item.chunk_id]
        item.scores["rrf"] = item.score
        item.retriever = "hybrid" if len(ranked_lists) > 1 else next(iter(ranked_lists))
    return ordered


class HybridRetriever:
    """!
    @brief Runs dense and BM25 retrieval and fuses the two lists with RRF.
    """

    name = "hybrid"

    def __init__(
        self,
        vector: VectorRetriever,
        keyword: KeywordRetriever,
        rrf_k: int = 60,
        weights: dict[str, float] | None = None,
    ) -> None:
        """!
        @brief Combine a dense and a keyword retriever.
        @param vector Dense retriever.
        @param keyword BM25 retriever.
        @param rrf_k RRF damping constant.
        @param weights Weights for "vector" and "bm25"; both 1.0 when None.
        """
        self.vector = vector
        self.keyword = keyword
        self.rrf_k = rrf_k
        self.weights = weights or {"vector": 1.0, "bm25": 1.0}

    def retrieve(
        self,
        query: str,
        top_k: int,
        search_filter: SearchFilter | None = None,
        candidate_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """!
        @brief Retrieve with both retrievers and fuse.
        @param query Search query.
        @param top_k Number of fused results to return.
        @param search_filter Optional metadata filter applied by both retrievers.
        @param candidate_k Results fetched from each retriever before fusion; defaults to 3 * top_k
        and is never less than top_k.
        @return The top_k fused results.
        """
        candidate_k = max(candidate_k or top_k * 3, top_k)
        dense = self.vector.retrieve(query, candidate_k, search_filter)
        sparse = self.keyword.retrieve(query, candidate_k, search_filter)
        fused = reciprocal_rank_fusion({"vector": dense, "bm25": sparse}, k=self.rrf_k, weights=self.weights)
        return fused[:top_k]
