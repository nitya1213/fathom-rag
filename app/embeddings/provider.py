"""Embedding providers.

* ``SentenceTransformerProvider`` - the default, runs a local Sentence Transformers model.
* ``HashingEmbeddingProvider`` - deterministic feature-hashing embeddings with no model
  download. Used in tests and as an offline fallback; it captures lexical overlap only,
  not semantics.
"""

from __future__ import annotations

import hashlib
import math
from abc import ABC, abstractmethod

import numpy as np

from app.core.exceptions import EmbeddingError
from app.core.logging import get_logger
from app.core.text_utils import content_terms

logger = get_logger(__name__)


class EmbeddingProvider(ABC):
    name: str
    dimension: int

    @abstractmethod
    def embed(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        """Return an (n, dimension) float32 array of L2-normalised vectors."""


class SentenceTransformerProvider(EmbeddingProvider):
    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32) -> None:
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(model_name, device=device)
        except Exception as exc:
            raise EmbeddingError(
                f"Could not load embedding model '{model_name}'. Check network access for the first "
                f"download or set EMBEDDING_PROVIDER=hashing for offline mode. ({exc})"
            ) from exc
        self.name = model_name
        self.batch_size = batch_size
        dim = self._model.get_sentence_embedding_dimension()
        if not dim:
            raise EmbeddingError(f"Model '{model_name}' did not report an embedding dimension.")
        self.dimension = int(dim)
        logger.info("Loaded embedding model", extra={"data": {"model": model_name, "dim": self.dimension}})

    def embed(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class HashingEmbeddingProvider(EmbeddingProvider):
    """Signed feature hashing over unigrams and bigrams of content terms."""

    def __init__(self, dimension: int = 384) -> None:
        self.name = f"hashing-{dimension}"
        self.dimension = dimension

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.md5(feature.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % self.dimension
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        return index, sign

    def embed(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            terms = content_terms(text)
            features = terms + [f"{a}_{b}" for a, b in zip(terms, terms[1:], strict=False)]
            for feature in features:
                index, sign = self._bucket(feature)
                matrix[row, index] += sign
            norm = math.sqrt(float(np.dot(matrix[row], matrix[row])))
            if norm > 0:
                matrix[row] /= norm
        return matrix


def create_embedding_provider(provider: str, model_name: str, device: str, batch_size: int, dimension: int):
    if provider == "hashing":
        return HashingEmbeddingProvider(dimension)
    if provider == "sentence_transformers":
        return SentenceTransformerProvider(model_name, device=device, batch_size=batch_size)
    raise EmbeddingError(f"Unknown embedding provider '{provider}'.")
