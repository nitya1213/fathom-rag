"""!
@file test_retrieval_components.py
@brief Unit tests for embeddings, BM25, rank fusion, reranking and the evidence gate.
@author nitya
"""

from __future__ import annotations

import numpy as np
import pytest

from app.core.exceptions import EmbeddingError
from app.embeddings.embedding_service import EmbeddingService
from app.embeddings.provider import EmbeddingProvider, HashingEmbeddingProvider
from app.retrieval.evidence import EvidenceGate
from app.retrieval.hybrid_retriever import reciprocal_rank_fusion
from app.retrieval.keyword_retriever import KeywordRetriever
from app.retrieval.reranker import CrossEncoderReranker, LexicalOverlapReranker
from app.retrieval.vector_store import SearchFilter
from tests.conftest import make_chunk, make_retrieved


# --- embeddings ---------------------------------------------------------------
def test_hashing_embeddings_are_normalised_and_deterministic():
    """! @brief Hashing embeddings have the requested dimension, unit norm and are deterministic."""
    provider = HashingEmbeddingProvider(64)
    a = provider.embed(["customer churn rate"])
    b = provider.embed(["customer churn rate"])
    assert a.shape == (1, 64)
    assert np.allclose(a, b)
    assert np.isclose(np.linalg.norm(a[0]), 1.0)


def test_hashing_embeddings_capture_lexical_similarity():
    """! @brief Texts sharing words are closer than unrelated texts under hashing embeddings."""
    provider = HashingEmbeddingProvider(384)
    q, near, far = provider.embed(["customer churn rate", "the churn rate of customers", "weather in paris"])
    assert float(q @ near) > float(q @ far)


class CountingProvider(EmbeddingProvider):
    """! @brief Fake embedding provider that records batch sizes and can return a wrong dimension."""

    name, dimension = "counting", 8

    def __init__(self, bad_shape: bool = False) -> None:
        """!
        @brief Create the provider.
        @param bad_shape Return 4-dimensional vectors instead of 8 when True.
        """
        self.calls: list[int] = []
        self.bad_shape = bad_shape

    def embed(self, texts, *, is_query=False):
        """!
        @brief Record the batch size and return constant unit vectors.
        @param texts Texts to embed.
        @param is_query Unused query flag.
        @return Array of shape (len(texts), dim).
        """
        self.calls.append(len(texts))
        dim = 4 if self.bad_shape else self.dimension
        return np.ones((len(texts), dim), dtype=np.float32) / np.sqrt(dim)


def test_embedding_service_batches_and_caches():
    """! @brief The embedding service batches requests and serves repeated texts from its cache."""
    provider = CountingProvider()
    service = EmbeddingService(provider, batch_size=2)
    service.embed_documents(["a", "b", "c"])
    assert provider.calls == [2, 1]
    service.embed_documents(["a", "b", "c"])
    assert provider.calls == [2, 1]  # served from cache
    assert service.cache_hits == 3


def test_embedding_service_validates_dimension_and_empty_query():
    """! @brief A wrong vector dimension or a blank query raises EmbeddingError."""
    with pytest.raises(EmbeddingError):
        EmbeddingService(CountingProvider(bad_shape=True)).embed_documents(["x"])
    with pytest.raises(EmbeddingError):
        EmbeddingService(CountingProvider()).embed_query("   ")


# --- BM25 ---------------------------------------------------------------------
def _keyword_retriever(chunks):
    """!
    @brief Build a BM25 retriever over a fixed chunk list.
    @param chunks Chunks to index.
    @return The keyword retriever.
    """
    return KeywordRetriever(lambda: chunks, lambda: len(chunks))


def test_bm25_ranks_exact_identifier_first():
    """! @brief BM25 ranks the chunk with the exact identifier first and drops chunks with no term overlap."""
    chunks = [
        make_chunk("DQ-004 checks referential integrity of customer_id.", "c1"),
        make_chunk("Churn is measured monthly for active customers.", "c2"),
        make_chunk("DQ-005 checks freshness of the fact table.", "c3"),
    ]
    results = _keyword_retriever(chunks).retrieve("What does DQ-004 check?", top_k=3)
    assert results[0].chunk_id == "c1"
    assert "bm25" in results[0].scores
    assert all(r.chunk_id != "c2" for r in results)  # no query-term overlap -> not returned


def test_bm25_applies_metadata_filter():
    """! @brief BM25 results respect the document id filter."""
    chunks = [
        make_chunk("churn rate formula", "c1", document_id="d1"),
        make_chunk("churn rate target", "c2", document_id="d2"),
    ]
    results = _keyword_retriever(chunks).retrieve("churn rate", 5, SearchFilter(document_ids=["d2"]))
    assert [r.chunk_id for r in results] == ["c2"]


def test_bm25_index_rebuilds_when_fingerprint_changes():
    """! @brief The BM25 index is cached until the corpus fingerprint changes."""
    chunks = [make_chunk("alpha beta", "c1")]
    version = {"v": 1}
    retriever = KeywordRetriever(lambda: list(chunks), lambda: version["v"])
    assert retriever.size == 1
    chunks.append(make_chunk("gamma delta", "c2"))
    assert retriever.size == 1  # unchanged fingerprint -> cached index
    version["v"] = 2
    assert retriever.size == 2


# --- fusion -------------------------------------------------------------------
def test_rrf_rewards_agreement_between_retrievers():
    """! @brief Reciprocal rank fusion puts chunks found by both retrievers first, score 1/(k+rank) summed."""
    vector = [make_retrieved("a", "A"), make_retrieved("b", "B"), make_retrieved("c", "C")]
    bm25 = [make_retrieved("b", "B", bm25=3.0), make_retrieved("d", "D", bm25=2.0)]
    fused = reciprocal_rank_fusion({"vector": vector, "bm25": bm25}, k=60)
    assert fused[0].chunk_id == "B"  # ranked by both
    assert fused[0].scores["vector_rank"] == 2 and fused[0].scores["bm25_rank"] == 1
    assert fused[0].retriever == "hybrid"
    expected = 1 / 62 + 1 / 61
    assert fused[0].score == pytest.approx(expected)
    assert {r.chunk_id for r in fused} == {"A", "B", "C", "D"}


def test_rrf_weights_shift_ranking():
    """! @brief Retriever weights in RRF change which result ranks first."""
    vector = [make_retrieved("a", "A")]
    bm25 = [make_retrieved("b", "B")]
    fused = reciprocal_rank_fusion({"vector": vector, "bm25": bm25}, weights={"bm25": 2.0})
    assert fused[0].chunk_id == "B"


# --- reranking ----------------------------------------------------------------
def test_lexical_reranker_reorders_and_records_scores():
    """! @brief The lexical reranker reorders by term overlap and keeps the pre-rerank score."""
    candidates = [make_retrieved("weather report", "W", 0.9), make_retrieved("customer churn rate formula", "C", 0.5)]
    reranked = LexicalOverlapReranker().rerank("churn rate formula", candidates, top_k=2)
    assert reranked[0].chunk_id == "C"
    assert reranked[0].scores["pre_rerank"] == 0.5 and "rerank" in reranked[0].scores


def test_cross_encoder_is_pass_through_when_model_unavailable():
    """! @brief A cross-encoder whose model cannot load passes candidates through and reports the error."""
    reranker = CrossEncoderReranker("this-model/does-not-exist-xyz")
    candidates = [make_retrieved("a", "A"), make_retrieved("b", "B")]
    assert reranker.rerank("q", candidates, top_k=1) == candidates[:1]
    assert reranker.available is False and reranker.load_error


# --- evidence gate --------------------------------------------------------------
def test_evidence_gate_uses_rerank_score_when_present():
    """! @brief The evidence gate decides on the rerank score when present, overriding the vector score."""
    gate = EvidenceGate(min_vector_score=0.3, min_rerank_score=0.0, min_keyword_coverage=0.34)
    good = [make_retrieved("churn rate", "c", 1.0, vector=0.2, rerank=3.0)]
    bad = [make_retrieved("churn rate", "c", 1.0, vector=0.9, rerank=-5.0)]
    assert gate.assess("churn rate", good).sufficient
    assessment = gate.assess("churn rate", bad)
    assert not assessment.sufficient and assessment.signal == "rerank"


def test_evidence_gate_vector_and_keyword_signals():
    """! @brief Without rerank scores the gate falls back to vector score and keyword coverage."""
    gate = EvidenceGate(0.3, 0.0, 0.5)
    assert gate.assess("churn rate", [make_retrieved("churn rate", "c", 0.5, vector=0.5)]).sufficient
    assert not gate.assess("weather paris", [make_retrieved("churn rate", "c", 0.1, vector=0.1)]).sufficient
    assert gate.assess("churn rate", [make_retrieved("the churn rate", "c", 2.0, bm25=2.0)]).sufficient
    assert not gate.assess("anything", []).sufficient


def test_filter_context_drops_irrelevant_reranked_passages():
    """! @brief filter_context drops passages whose rerank score is below the threshold."""
    gate = EvidenceGate(0.3, 0.0, 0.5)
    results = [make_retrieved("a", "A", 2, rerank=2.0), make_retrieved("b", "B", -3, rerank=-3.0)]
    assert [r.chunk_id for r in gate.filter_context(results)] == ["A"]
