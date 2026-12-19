"""!
@file retrieval.py
@brief Retrieval routes: inspect search results and the knowledge graph without generating an answer.
@author nitya
"""

from fastapi import APIRouter, Depends

from app.api.dependencies import AppContainer, get_container
from app.api.schemas import GraphSearchRequest, GraphSearchResponse, SearchRequest, SearchResponse
from app.core.models import RetrievedChunk
from app.retrieval.vector_store import SearchFilter

router = APIRouter(prefix="/retrieval", tags=["retrieval"])


## @brief Run one retrieval strategy (semantic/keyword/hybrid/graph) and assess the evidence.
#  @param request Query, strategy, top_k/candidate_k, reranker flag and document/category filters.
#  @param container Dependency container (injected).
#  @return Ranked results with per-stage scores, evidence report and timings.
@router.post("/search", response_model=SearchResponse, summary="Inspect retrieval (semantic/keyword/hybrid/graph)")
def search(request: SearchRequest, container: AppContainer = Depends(get_container)) -> SearchResponse:
    search_filter = SearchFilter(document_ids=request.document_ids, categories=request.categories)
    outcome = container.retrieval.search(
        request.query,
        request.strategy,
        top_k=request.top_k,
        candidate_k=request.candidate_k,
        use_reranker=request.use_reranker,
        search_filter=None if search_filter.is_empty() else search_filter,
    )
    evidence = container.gate.assess(request.query, outcome.results)
    results = [_result_row(i, r) for i, r in enumerate(outcome.results, 1)]
    return SearchResponse(
        query=request.query,
        strategy=outcome.strategy,
        reranker=outcome.reranker_status,
        candidates=outcome.candidates,
        timings_ms=outcome.timings_ms,
        evidence=evidence.to_dict(),
        results=results,
    )


## @brief Search the knowledge graph for entities, relation facts and connecting paths.
#  @param request Query, hop limit, fact limit and number of supporting chunks.
#  @param container Dependency container (injected).
#  @return Entities, facts, paths, supporting chunks and graph stats.
@router.post("/graph-search", response_model=GraphSearchResponse, summary="Knowledge-graph entity/relation search")
def graph_search(request: GraphSearchRequest, container: AppContainer = Depends(get_container)) -> GraphSearchResponse:
    result = container.graph_retriever.search(
        request.query, max_hops=request.max_hops, max_facts=request.max_facts, top_k=request.top_k
    )
    data = result.to_dict()
    data["chunks"] = [_result_row(i, r) for i, r in enumerate(result.chunks, 1)]
    return GraphSearchResponse(**data, graph_stats=container.graph.stats())


## @brief Most connected knowledge-graph entities.
#  @param limit Number of entities, clamped to 1-200.
#  @param container Dependency container (injected).
#  @return Dict with graph stats and the entities.
@router.get("/graph/entities", summary="Most connected knowledge-graph entities")
def graph_entities(limit: int = 25, container: AppContainer = Depends(get_container)) -> dict:
    return {"stats": container.graph.stats(), "entities": container.graph.top_entities(min(max(limit, 1), 200))}


def _result_row(rank: int, r: RetrievedChunk) -> dict:
    """!
    @brief Flatten a retrieved chunk into a JSON row for the API.
    @param rank 1-based rank.
    @param r The retrieved chunk.
    @return Dict with chunk metadata, text and scores rounded to 4 decimals.
    """
    return {
        "rank": rank,
        "chunk_id": r.chunk_id,
        "document_id": r.chunk.document_id,
        "document_name": r.chunk.document_name,
        "page_number": r.chunk.page_number,
        "section": r.chunk.section,
        "text": r.chunk.text,
        "score": round(r.score, 4),
        "scores": {k: round(v, 4) for k, v in r.scores.items()},
        "retriever": r.retriever,
    }
