"""!
@file provider.py
@brief Embedding providers.
@details
- ``SentenceTransformerProvider`` - the default, runs a local Sentence Transformers model.
- ``HashingEmbeddingProvider`` - deterministic feature-hashing embeddings with no model
  download. Used in tests and as an offline fallback; it captures lexical overlap only,
  not semantics.
@author nitya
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
    """!
    @brief Interface for anything that turns texts into fixed-size vectors.
    @par Fields
    - name: Model or provider name, recorded with the index.
    - dimension: Length of every vector the provider returns.
    """

    name: str
    dimension: int

    @abstractmethod
    def embed(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        """!
        @brief Embed a batch of texts.
        @param texts The texts to embed.
        @param is_query True when the texts are search queries rather than documents.
        @return An (n, dimension) float32 array of L2-normalised vectors.
        """


class SentenceTransformerProvider(EmbeddingProvider):
    """! @brief Runs a local Sentence Transformers model (the default provider)."""

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32) -> None:
        """!
        @brief Load the model (downloads it on first use).
        @param model_name Sentence Transformers model name or path.
        @param device Torch device to run on, e.g. ``"cpu"`` or ``"cuda"``.
        @param batch_size Batch size passed to ``encode``.
        @throws EmbeddingError If the model cannot be loaded or does not report its dimension.
        """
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
        """!
        @brief Encode texts with the model, normalising the output vectors.
        @param texts The texts to embed.
        @param is_query Unused here; the same encoding is used for queries and documents.
        @return An (n, dimension) float32 array of L2-normalised vectors.
        """
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class HashingEmbeddingProvider(EmbeddingProvider):
    """! @brief Signed feature hashing over unigrams and bigrams of content terms."""

    def __init__(self, dimension: int = 384) -> None:
        """!
        @brief Create a hashing provider.
        @param dimension Number of hash buckets, i.e. the vector length.
        """
        self.name = f"hashing-{dimension}"
        self.dimension = dimension

    def _bucket(self, feature: str) -> tuple[int, float]:
        """!
        @brief Map a feature to a bucket index and a sign using its MD5 digest.
        @param feature A unigram or ``a_b`` bigram.
        @return ``(index, sign)`` where sign is +1.0 or -1.0.
        """
        digest = hashlib.md5(feature.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % self.dimension
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        return index, sign

    def embed(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        """!
        @brief Embed texts by hashing their content-term unigrams and bigrams.
        @param texts The texts to embed.
        @param is_query Unused; queries and documents are hashed the same way.
        @return An (n, dimension) float32 array; rows are L2-normalised (texts with no terms stay all zeros).
        """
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
    """!
    @brief Build the embedding provider selected in the settings.
    @param provider ``"hashing"`` or ``"sentence_transformers"``.
    @param model_name Sentence Transformers model name (ignored for hashing).
    @param device Torch device for Sentence Transformers (ignored for hashing).
    @param batch_size Encode batch size for Sentence Transformers (ignored for hashing).
    @param dimension Vector length for the hashing provider (ignored for Sentence Transformers).
    @return The provider instance.
    @throws EmbeddingError If the provider name is unknown.
    """
    if provider == "hashing":
        return HashingEmbeddingProvider(dimension)
    if provider == "sentence_transformers":
        return SentenceTransformerProvider(model_name, device=device, batch_size=batch_size)
    raise EmbeddingError(f"Unknown embedding provider '{provider}'.")
