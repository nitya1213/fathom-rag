"""Embedding service: batching, caching and dimension validation on top of a provider."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict

import numpy as np

from app.core.exceptions import EmbeddingError
from app.embeddings.provider import EmbeddingProvider


class EmbeddingService:
    """Wraps an :class:`EmbeddingProvider`.

    * Batches document embeddings (``batch_size`` texts per provider call).
    * Keeps an LRU cache keyed by text hash so repeated queries and re-ingested
      identical chunks are not re-embedded.
    * Validates that every vector has the expected dimension and is finite.
    """

    def __init__(self, provider: EmbeddingProvider, batch_size: int = 32, cache_size: int = 4096) -> None:
        self.provider = provider
        self.batch_size = batch_size
        self.cache_size = cache_size
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self.cache_hits = 0
        self.cache_misses = 0

    @property
    def dimension(self) -> int:
        return self.provider.dimension

    @property
    def model_name(self) -> str:
        return self.provider.name

    @staticmethod
    def _key(text: str, is_query: bool) -> str:
        return ("q:" if is_query else "d:") + hashlib.sha1(text.encode("utf-8")).hexdigest()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, is_query=False)

    def embed_query(self, text: str) -> np.ndarray:
        if not text.strip():
            raise EmbeddingError("Cannot embed an empty query.")
        return self._embed([text], is_query=True)[0]

    def _embed(self, texts: list[str], *, is_query: bool) -> np.ndarray:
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
        if vectors.ndim != 2 or vectors.shape != (expected_rows, self.dimension):
            raise EmbeddingError(
                f"Embedding shape {vectors.shape} does not match expected ({expected_rows}, {self.dimension})."
            )
        if not np.all(np.isfinite(vectors)):
            raise EmbeddingError("Embedding contains NaN or infinite values.")
