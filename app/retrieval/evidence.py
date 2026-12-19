"""Minimum-evidence gate: decide whether retrieved context is strong enough to answer.

The strongest available relevance signal is used:
1. cross-encoder score (if the candidates were reranked),
2. otherwise dense cosine similarity and/or BM25 query-term coverage.

The gate runs *before* generation, so the LLM is never asked to answer from irrelevant
context - the cheapest and most reliable hallucination control in the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.core.models import RetrievedChunk
from app.core.text_utils import term_coverage


@dataclass
class EvidenceAssessment:
    sufficient: bool
    reason: str
    signal: str
    top_score: float | None
    keyword_coverage: float

    def to_dict(self) -> dict:
        return {
            "sufficient": self.sufficient,
            "reason": self.reason,
            "signal": self.signal,
            "top_score": None if self.top_score is None else round(self.top_score, 4),
            "keyword_coverage": round(self.keyword_coverage, 3),
        }


class EvidenceGate:
    """Decides whether the retrieved passages are relevant enough to answer at all; ``assess`` then ``filter_context``."""

    def __init__(self, min_vector_score: float, min_rerank_score: float, min_keyword_coverage: float) -> None:
        self.min_vector_score = min_vector_score
        self.min_rerank_score = min_rerank_score
        self.min_keyword_coverage = min_keyword_coverage

    def assess(self, query: str, results: list[RetrievedChunk]) -> EvidenceAssessment:
        if not results:
            return EvidenceAssessment(False, "No passages were retrieved.", "none", None, 0.0)
        coverage = max(term_coverage(query, r.chunk.searchable_text) for r in results)

        rerank_scores = [r.scores["rerank"] for r in results if "rerank" in r.scores]
        if rerank_scores:
            top = max(rerank_scores)
            ok = top >= self.min_rerank_score
            reason = (
                f"Best cross-encoder score {top:.2f} "
                f"{'meets' if ok else 'is below'} the threshold {self.min_rerank_score:.2f}."
            )
            return EvidenceAssessment(ok, reason, "rerank", top, coverage)

        vector_scores = [r.scores["vector"] for r in results if "vector" in r.scores]
        top_vector = max(vector_scores) if vector_scores else None
        vector_ok = top_vector is not None and top_vector >= self.min_vector_score
        keyword_ok = any("bm25" in r.scores for r in results) and coverage >= self.min_keyword_coverage
        graph_ok = any("graph" in r.scores for r in results) and coverage >= self.min_keyword_coverage

        if vector_ok or keyword_ok or graph_ok:
            signals = [name for name, ok in (("vector", vector_ok), ("keyword", keyword_ok), ("graph", graph_ok)) if ok]
            return EvidenceAssessment(
                True,
                f"Relevant evidence found via {', '.join(signals)} signal(s).",
                "+".join(signals),
                top_vector,
                coverage,
            )
        detail = f"best cosine {top_vector:.2f} < {self.min_vector_score:.2f}" if top_vector is not None else ""
        reason = f"Retrieved passages look unrelated ({detail}; query-term coverage {coverage:.0%})".replace("(; ", "(")
        return EvidenceAssessment(
            False, reason + ".", "vector" if top_vector is not None else "keyword", top_vector, coverage
        )

    def filter_context(self, results: list[RetrievedChunk], keep_min: int = 1) -> list[RetrievedChunk]:
        """Drop reranked passages that fall clearly below the relevance threshold (context relevance check)."""
        if not results or not all("rerank" in r.scores for r in results):
            return results
        kept = [r for r in results if r.scores["rerank"] >= self.min_rerank_score]
        return kept if len(kept) >= keep_min else results[:keep_min]
