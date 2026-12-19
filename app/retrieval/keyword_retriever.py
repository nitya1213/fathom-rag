"""Sparse keyword retrieval with BM25 (Okapi scoring, Lucene IDF).

The index is built in memory from the chunk table in SQLite and rebuilt lazily
whenever the corpus fingerprint changes. This is ideal for small-to-medium corpora;
for millions of chunks a dedicated sparse index (Qdrant sparse vectors, Elasticsearch,
OpenSearch) would replace it behind the same interface.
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
    """BM25 with the Lucene IDF ``log(1 + (N - n + 0.5) / (n + 0.5))``.

    Okapi's original IDF turns negative for terms present in more than half of the
    documents, so tiny knowledge bases (one or two documents) would return no keyword hits.
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        self.idf = {word: math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5)) for word, freq in nd.items()}


class KeywordRetriever:
    name = "bm25"

    def __init__(
        self,
        load_chunks: Callable[[], list[Chunk]],
        fingerprint: Callable[[], object],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._load_chunks = load_chunks
        self._fingerprint = fingerprint
        self.k1 = k1
        self.b = b
        self._lock = threading.Lock()
        self._index_fingerprint: object = None
        self._bm25: _LuceneBM25 | None = None
        self._chunks: list[Chunk] = []

    def _ensure_index(self) -> tuple[_LuceneBM25 | None, list[Chunk]]:
        """Rebuild if the corpus changed; returns a consistent (index, chunks) snapshot."""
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
        return len(self._ensure_index()[1])

    def retrieve(self, query: str, top_k: int, search_filter: SearchFilter | None = None) -> list[RetrievedChunk]:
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
