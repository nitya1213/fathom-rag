"""!
@file keyword_retriever.py
@brief Sparse keyword retrieval with BM25 (Okapi scoring, Lucene IDF).
@details
The index is built in memory from the chunk table in SQLite and rebuilt lazily
whenever the corpus fingerprint changes. This is ideal for small-to-medium corpora;
for millions of chunks a dedicated sparse index (Qdrant sparse vectors, Elasticsearch,
OpenSearch) would replace it behind the same interface.
@author nitya
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable

from rank_bm25 import BM25Okapi

from app.core.models import Chunk, RetrievedChunk
from app.core.text_utils import content_terms
from app.retrieval.vector_store import SearchFilter


class _LuceneBM25(BM25Okapi):
    """!
    @brief BM25 with the Lucene IDF ``log(1 + (N - n + 0.5) / (n + 0.5))``.
    @details Okapi's original IDF turns negative for terms present in more than half of the
    documents, so tiny knowledge bases (one or two documents) would return no keyword hits.
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        """!
        @brief Compute the Lucene IDF for every term (overrides the Okapi formula).
        @param nd Document frequency per term.
        """
        self.idf = {word: math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5)) for word, freq in nd.items()}


class KeywordRetriever:
    """!
    @brief BM25 retriever over all indexed chunks, with a lazily rebuilt in-memory index.
    """

    name = "bm25"

    def __init__(
        self,
        load_chunks: Callable[[], list[Chunk]],
        fingerprint: Callable[[], object],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        """!
        @brief Configure the corpus source and BM25 parameters; the index is built on first use.
        @param load_chunks Returns all chunks to index.
        @param fingerprint Returns a value that changes whenever the corpus changes.
        @param k1 BM25 term-frequency saturation.
        @param b BM25 length normalisation.
        """
        self._load_chunks = load_chunks
        self._fingerprint = fingerprint
        self.k1 = k1
        self.b = b
        self._lock = threading.Lock()
        self._index_fingerprint: object = None
        self._bm25: _LuceneBM25 | None = None
        self._chunks: list[Chunk] = []

    def _ensure_index(self) -> tuple[_LuceneBM25 | None, list[Chunk]]:
        """!
        @brief Rebuild if the corpus changed; returns a consistent (index, chunks) snapshot.
        @return (BM25 index or None for an empty corpus, the indexed chunks).
        """
        fingerprint = self._fingerprint()
        with self._lock:
            if fingerprint != self._index_fingerprint:
                chunks = self._load_chunks()
                corpus = [content_terms(chunk.searchable_text) for chunk in chunks]
                self._chunks = chunks
                self._bm25 = _LuceneBM25(corpus, k1=self.k1, b=self.b) if chunks else None
                self._index_fingerprint = fingerprint
            return self._bm25, self._chunks

    @property
    def size(self) -> int:
        """! @brief Number of indexed chunks (rebuilds the index if needed)."""
        return len(self._ensure_index()[1])

    def retrieve(self, query: str, top_k: int, search_filter: SearchFilter | None = None) -> list[RetrievedChunk]:
        """!
        @brief Rank chunks by BM25 score for the query's content terms.
        @param query Search query.
        @param top_k Maximum number of results.
        @param search_filter Optional metadata filter.
        @return Results with a positive score, best first; empty if the corpus or query has no terms.
        """
        bm25, chunks = self._ensure_index()
        terms = content_terms(query)
        if bm25 is None or not terms:
            return []
        scores = bm25.get_scores(terms)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results: list[RetrievedChunk] = []
        for i in ranked:
            if scores[i] <= 0:
                break
            chunk = chunks[i]
            if search_filter and not search_filter.matches(chunk):
                continue
            results.append(
                RetrievedChunk(chunk=chunk, score=float(scores[i]), scores={"bm25": float(scores[i])}, retriever="bm25")
            )
            if len(results) >= top_k:
                break
        return results
