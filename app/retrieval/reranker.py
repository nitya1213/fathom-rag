"""!
@file reranker.py
@brief Cross-encoder reranking.
@details
Bi-encoders (used for retrieval) embed query and passage independently, which is fast
but loses fine-grained interaction. A cross-encoder reads ``[query, passage]`` jointly
and outputs a relevance logit, which is far more accurate but too slow to run over the
whole corpus - so it is applied only to the top candidates from first-stage retrieval.
@author nitya
"""

from __future__ import annotations

import threading
from typing import Protocol

from app.core.logging import get_logger
from app.core.models import RetrievedChunk
from app.core.text_utils import term_coverage

logger = get_logger(__name__)


class Reranker(Protocol):
    """!
    @brief Interface shared by all rerankers.
    @par Fields
    - name: Reranker (model) name shown in responses.
    """

    name: str

    @property
    def available(self) -> bool:
        """! @brief True when the reranker can score passages."""
        ...

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """!
        @brief Reorder candidates by relevance to the query.
        @param query Search query.
        @param candidates First-stage results.
        @param top_k Number of results to keep.
        @return The top_k candidates, best first.
        """
        ...


class CrossEncoderReranker:
    """!
    @brief Lazy-loading Sentence Transformers cross-encoder.
    @details If the model cannot be loaded (offline, missing weights) the reranker marks itself
    unavailable and becomes a pass-through instead of failing the request.
    """

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32) -> None:
        """!
        @brief Configure the model; it is loaded on first use.
        @param model_name Sentence Transformers cross-encoder name or path.
        @param device Torch device, e.g. "cpu" or "cuda".
        @param batch_size Prediction batch size.
        """
        self.name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._load_error: str | None = None
        self._lock = threading.Lock()

    def _load(self) -> None:
        """!
        @brief Load the model once (thread-safe); a failure is remembered and not retried.
        """
        if self._model is not None or self._load_error is not None:
            return
        with self._lock:
            if self._model is not None or self._load_error is not None:
                return
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.name, device=self.device)
                logger.info("Loaded cross-encoder", extra={"data": {"model": self.name}})
            except Exception as exc:
                self._load_error = str(exc)
                logger.warning(
                    "Cross-encoder unavailable; reranking disabled",
                    extra={"data": {"model": self.name, "error": str(exc)}},
                )

    @property
    def available(self) -> bool:
        """! @brief True when the model is loaded (triggers loading on first access)."""
        self._load()
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        """! @brief Error message of a failed model load, or None."""
        return self._load_error

    def score(self, query: str, passages: list[str]) -> list[float]:
        """!
        @brief Cross-encoder relevance logits for (query, passage) pairs.
        @param query Search query.
        @param passages Passage texts.
        @return One score per passage, in input order.
        @throws RuntimeError If the model is unavailable.
        """
        self._load()
        if self._model is None:
            raise RuntimeError(f"Reranker unavailable: {self._load_error}")
        scores = self._model.predict(
            [(query, p) for p in passages], batch_size=self.batch_size, show_progress_bar=False
        )
        return [float(s) for s in scores]

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """!
        @brief Rerank candidates with the cross-encoder.
        @param query Search query.
        @param candidates First-stage results.
        @param top_k Number of results to keep.
        @return The top_k reranked results; if the model is unavailable, the first top_k candidates unchanged.
        """
        if not candidates:
            return []
        if not self.available:
            return candidates[:top_k]
        scores = self.score(query, [c.chunk.searchable_text for c in candidates])
        return apply_rerank_scores(candidates, scores, top_k)


class LexicalOverlapReranker:
    """!
    @brief Deterministic reranker scoring query-term coverage. Used in tests and as a documented baseline.
    @details Scores are coverage * 10 - 5, i.e. in [-5, 5] like cross-encoder logits.
    """

    name = "lexical-overlap"
    available = True

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """!
        @brief Rerank candidates by query-term coverage.
        @param query Search query.
        @param candidates First-stage results.
        @param top_k Number of results to keep.
        @return The top_k results, best first.
        """
        scores = [term_coverage(query, c.chunk.searchable_text) * 10 - 5 for c in candidates]
        return apply_rerank_scores(candidates, scores, top_k)


def apply_rerank_scores(candidates: list[RetrievedChunk], scores: list[float], top_k: int) -> list[RetrievedChunk]:
    """!
    @brief Attach rerank scores to copies of the candidates and sort by them.
    @details The previous score is kept in ``scores["pre_rerank"]``.
    @param candidates First-stage results.
    @param scores One rerank score per candidate.
    @param top_k Number of results to keep.
    @return The top_k candidates by rerank score.
    """
    reranked = []
    for candidate, score in zip(candidates, scores, strict=True):
        item = candidate.model_copy(deep=True)
        item.scores["pre_rerank"] = candidate.score
        item.scores["rerank"] = score
        item.score = score
        reranked.append(item)
    reranked.sort(key=lambda r: r.score, reverse=True)
    return reranked[:top_k]
