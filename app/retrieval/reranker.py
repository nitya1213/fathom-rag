"""Cross-encoder reranking.

Bi-encoders (used for retrieval) embed query and passage independently, which is fast
but loses fine-grained interaction. A cross-encoder reads ``[query, passage]`` jointly
and outputs a relevance logit, which is far more accurate but too slow to run over the
whole corpus - so it is applied only to the top candidates from first-stage retrieval.
"""

from __future__ import annotations

import threading
from typing import Protocol

from app.core.logging import get_logger
from app.core.models import RetrievedChunk
from app.core.text_utils import term_coverage

logger = get_logger(__name__)


class Reranker(Protocol):
    name: str

    @property
    def available(self) -> bool: ...

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    """Lazy-loading Sentence Transformers cross-encoder.

    If the model cannot be loaded (offline, missing weights) the reranker marks itself
    unavailable and becomes a pass-through instead of failing the request.
    """

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32) -> None:
        self.name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._load_error: str | None = None
        self._lock = threading.Lock()

    def _load(self) -> None:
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
        self._load()
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def score(self, query: str, passages: list[str]) -> list[float]:
        self._load()
        if self._model is None:
            raise RuntimeError(f"Reranker unavailable: {self._load_error}")
        scores = self._model.predict(
            [(query, p) for p in passages], batch_size=self.batch_size, show_progress_bar=False
        )
        return [float(s) for s in scores]

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        if not candidates:
            return []
        if not self.available:
            return candidates[:top_k]
        scores = self.score(query, [c.chunk.searchable_text for c in candidates])
        return apply_rerank_scores(candidates, scores, top_k)


class LexicalOverlapReranker:
    """Deterministic reranker scoring query-term coverage. Used in tests and as a documented baseline."""

    name = "lexical-overlap"
    available = True

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        scores = [term_coverage(query, c.chunk.searchable_text) * 10 - 5 for c in candidates]
        return apply_rerank_scores(candidates, scores, top_k)


def apply_rerank_scores(candidates: list[RetrievedChunk], scores: list[float], top_k: int) -> list[RetrievedChunk]:
    reranked = []
    for candidate, score in zip(candidates, scores, strict=True):
        item = candidate.model_copy(deep=True)
        item.scores["pre_rerank"] = candidate.score
        item.scores["rerank"] = score
        item.score = score
        reranked.append(item)
    reranked.sort(key=lambda r: r.score, reverse=True)
    return reranked[:top_k]
