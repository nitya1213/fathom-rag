"""!
@file embedding_service.py
@brief Embedding service: batching, caching and dimension validation on top of a provider.
@author nitya
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict

import numpy as np

from app.core.exceptions import EmbeddingError
from app.embeddings.provider import EmbeddingProvider


class EmbeddingService:
    """!
    @brief Wraps an EmbeddingProvider with batching, an LRU cache and output validation.
    @details
    - Batches document embeddings (``batch_size`` texts per provider call).
    - Keeps an LRU cache keyed by text hash so repeated queries and re-ingested
      identical chunks are not re-embedded.
    - Validates that every vector has the expected dimension and is finite.
    """

    def __init__(self, provider: EmbeddingProvider, batch_size: int = 32, cache_size: int = 4096) -> None:
        """!
        @brief Create the service around a provider.
        @param provider The embedding provider that produces the vectors.
        @param batch_size Maximum number of texts sent to the provider in one call.
        @param cache_size Maximum number of vectors kept in the LRU cache.
        """
        self.provider = provider
        self.batch_size = batch_size
        self.cache_size = cache_size
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self.cache_hits = 0
        self.cache_misses = 0

    @property
    def dimension(self) -> int:
        """! @brief Vector dimension of the underlying provider."""
        return self.provider.dimension

    @property
    def model_name(self) -> str:
        """! @brief Name of the underlying embedding model."""
        return self.provider.name

    @staticmethod
    def _key(text: str, is_query: bool) -> str:
        """!
        @brief Build the cache key for a text.
        @param text The text to embed.
        @param is_query True for queries, False for documents (they get separate key prefixes).
        @return ``"q:"`` or ``"d:"`` followed by the SHA-1 hex digest of the text.
        """
        return ("q:" if is_query else "d:") + hashlib.sha1(text.encode("utf-8")).hexdigest()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """!
        @brief Embed a list of document texts.
        @param texts The document texts.
        @return An (n, dimension) float32 array, one row per text.
        """
        return self._embed(texts, is_query=False)

    def embed_query(self, text: str) -> np.ndarray:
        """!
        @brief Embed a single query.
        @param text The query text.
        @return A 1-D float32 vector of length ``dimension``.
        @throws EmbeddingError If the query is empty or whitespace only.
        """
        if not text.strip():
            raise EmbeddingError("Cannot embed an empty query.")
        return self._embed([text], is_query=True)[0]

    def _embed(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        """!
        @brief Embed texts, serving cached vectors and calling the provider in batches for the rest.
        @param texts The texts to embed.
        @param is_query Whether the texts are queries (passed to the provider and used in the cache key).
        @return An (n, dimension) float32 array in the same order as ``texts``.
        @throws EmbeddingError If the provider fails or returns vectors of the wrong shape or non-finite values.
        """
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        keys = [self._key(t, is_query) for t in texts]
        results: list[np.ndarray | None] = [None] * len(texts)
        missing: list[int] = []
        with self._lock:
            for i, key in enumerate(keys):
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    results[i] = cached
                    self.cache_hits += 1
                else:
                    missing.append(i)
                    self.cache_misses += 1
        for start in range(0, len(missing), self.batch_size):
            batch_idx = missing[start : start + self.batch_size]
            try:
                vectors = self.provider.embed([texts[i] for i in batch_idx], is_query=is_query)
            except EmbeddingError:
                raise
            except Exception as exc:
                raise EmbeddingError(f"Embedding generation failed: {exc}") from exc
            self._validate(vectors, len(batch_idx))
            with self._lock:
                for i, vector in zip(batch_idx, vectors, strict=True):
                    results[i] = vector
                    self._cache[keys[i]] = vector
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
        return np.vstack(results).astype(np.float32)

    def _validate(self, vectors: np.ndarray, expected_rows: int) -> None:
        """!
        @brief Check that a provider batch has the expected shape and only finite values.
        @param vectors The array returned by the provider.
        @param expected_rows Number of texts that were sent in the batch.
        @throws EmbeddingError If the shape is wrong or any value is NaN or infinite.
        """
        if vectors.ndim != 2 or vectors.shape != (expected_rows, self.dimension):
            raise EmbeddingError(
                f"Embedding shape {vectors.shape} does not match expected ({expected_rows}, {self.dimension})."
            )
        if not np.all(np.isfinite(vectors)):
            raise EmbeddingError("Embedding contains NaN or infinite values.")
