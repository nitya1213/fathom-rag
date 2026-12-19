"""!
@file coverage.py
@brief Context sufficiency per question part, and answer completeness.
@details
The evidence gate answers "is anything relevant?". This module answers "is *every part*
covered?": each aspect from the query analysis (each compared item, each sub-question)
needs at least one passage that

1. is relevant to the aspect's own query - cross-encoder score above the gate threshold
   (or query-term coverage when no reranker is available), and
2. actually mentions the aspect (lexical check on its distinctive terms), so a passage
   about one side of a comparison cannot count for the other side.

Answer completeness is measured afterwards: the share of aspects the answer addresses
with a claim that cites one of the aspect's covering passages.
@author nitya
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from app.agents.query_analysis import Aspect, QueryAnalysis, term_set
from app.core.models import RetrievedChunk
from app.core.text_utils import content_terms, split_sentences, term_coverage

COMPLETENESS_EXPLANATION = (
    "Share of the question's parts (each compared item, each sub-question or topic) that the answer "
    "addresses with a claim citing a passage that covers that part. It is measured separately from "
    "faithfulness: an answer can be fully supported yet incomplete."
)
SINGLE_PART_NOTE = (
    "Not calculated: single-part question. Completeness is measured for comparison, multi-part and "
    "multi-topic questions, which are split into checkable parts."
)

# score(query, passages) -> relevance scores, or None when no cross-encoder is available
RelevanceScorer = Callable[[str, list[RetrievedChunk]], list[float] | None]


@dataclass
class AspectCoverage:
    """!
    @brief Coverage result for one aspect (question part), as shown in the response.
    @par Fields
    - kind: Aspect kind from the query analysis (e.g. compared item, sub-question, topic).
    - covered: True when at least one covering passage made it into the final context, or analytics answered it.
    - markers: 1-based positions of the covering passages in the final context list.
    - sources: Document names of the covering passages.
    - best_score: Best relevance score among the covering passages in the final context.
    - signal: Relevance signal used: "rerank", "lexical" or "analytics".
    - additional_retrieval: True when a retry retrieval was run for this aspect.
    - analytics: True when the aspect was answered by the analytics tool.
    """

    label: str
    kind: str
    covered: bool
    markers: list[int] = field(default_factory=list)  # 1-based positions in the final context list
    sources: list[str] = field(default_factory=list)
    best_score: float | None = None
    signal: str = "rerank"
    additional_retrieval: bool = False
    analytics: bool = False

    def to_dict(self) -> dict:
        """!
        @brief JSON-ready form of the aspect coverage.
        @return All fields as a dict, best_score rounded to 3 decimals.
        """
        return {
            "label": self.label,
            "kind": self.kind,
            "covered": self.covered,
            "markers": self.markers,
            "sources": self.sources,
            "best_score": None if self.best_score is None else round(self.best_score, 3),
            "signal": self.signal,
            "additional_retrieval": self.additional_retrieval,
            "analytics": self.analytics,
        }


@dataclass
class CoverageReport:
    """!
    @brief Coverage of all aspects of a question by the final context.
    @par Fields
    - checked: False for single-part questions (only the evidence gate applies).
    - unmatched_terms: Content terms of the question that appear in none of the context passages.
    """

    aspects: list[AspectCoverage]
    checked: bool  # False for single-part questions (only the evidence gate applies)
    unmatched_terms: list[str] = field(default_factory=list)

    @property
    def covered(self) -> int:
        """! @brief Number of covered aspects."""
        return sum(a.covered for a in self.aspects)

    @property
    def missing(self) -> list[str]:
        """! @brief Labels of the aspects without coverage."""
        return [a.label for a in self.aspects if not a.covered]

    @property
    def ratio(self) -> float | None:
        """! @brief Covered share of aspects, or None when not checked or there are no aspects."""
        return self.covered / len(self.aspects) if self.checked and self.aspects else None

    def to_dict(self) -> dict:
        """!
        @brief JSON-ready form of the report.
        @return checked, covered, total, ratio (rounded), missing, per-aspect dicts and unmatched_terms.
        """
        return {
            "checked": self.checked,
            "covered": self.covered,
            "total": len(self.aspects),
            "ratio": None if self.ratio is None else round(self.ratio, 3),
            "missing": self.missing,
            "aspects": [a.to_dict() for a in self.aspects],
            "unmatched_terms": self.unmatched_terms,
        }


@dataclass
class AspectEvidence:
    """!
    @brief Passages that support one aspect, before the final context is selected.
    @par Fields
    - passages: (passage, score) pairs that pass the threshold and mention the aspect, best first.
    - signal: "rerank" when cross-encoder scores were used, "lexical" for query-term coverage.
    - analytics: True when the aspect is answered by the analytics tool instead of passages.
    - additional_retrieval: True when a retry retrieval was run for this aspect.
    """

    aspect: Aspect
    passages: list[tuple[RetrievedChunk, float]] = field(default_factory=list)  # passing, best first
    signal: str = "rerank"
    analytics: bool = False
    additional_retrieval: bool = False


class CoverageChecker:
    """!
    @brief Checks that every part of a multi-part question has supporting passages.
    @details ``evidence`` finds the passages per aspect; ``report`` says which parts are covered.
    """

    def __init__(self, scorer: RelevanceScorer, min_rerank_score: float, min_keyword_coverage: float) -> None:
        """!
        @brief Configure scorer and thresholds.
        @param scorer Cross-encoder relevance scorer; returns None when no reranker is available.
        @param min_rerank_score Minimum cross-encoder score for a passage to count.
        @param min_keyword_coverage Minimum query-term coverage when falling back to the lexical signal.
        """
        self.scorer = scorer
        self.min_rerank_score = min_rerank_score
        self.min_keyword_coverage = min_keyword_coverage

    def evidence(
        self,
        aspect: Aspect,
        pool: list[RetrievedChunk],
        use_reranker: bool = True,
        extra_queries: list[str] | None = None,
    ) -> AspectEvidence:
        """!
        @brief Passages in ``pool`` that are relevant to ``aspect`` and mention it, best first.
        @details Each passage gets its best score over the aspect query, the aspect label and any
        extra queries. The cross-encoder is used when enabled and available for all queries,
        otherwise query-term coverage (lexical signal) with its own threshold.
        @param aspect The question part to check.
        @param pool Candidate passages.
        @param use_reranker Use the cross-encoder scorer if it is available.
        @param extra_queries Additional queries to score against (e.g. bridge terms from a previous part).
        @return The aspect's evidence (empty when the pool is empty).
        """
        if not pool:
            return AspectEvidence(aspect)
        # The plain item name ("tuple") is often a clearer cross-encoder query than the full sub-query.
        queries = list(dict.fromkeys([aspect.query, aspect.label, *(extra_queries or [])]))
        scores = None
        if use_reranker:
            per_query = [self.scorer(q, pool) for q in queries]
            if all(s is not None for s in per_query):
                scores = [max(values) for values in zip(*per_query, strict=True)]
        signal = "rerank" if scores is not None else "lexical"
        if scores is None:
            scores = [max(term_coverage(q, item.chunk.searchable_text) for q in queries) for item in pool]
        threshold = self.min_rerank_score if signal == "rerank" else self.min_keyword_coverage
        passing = [
            (item, score)
            for item, score in zip(pool, scores, strict=True)
            if score >= threshold and aspect.matches(term_set(item.chunk.searchable_text))
        ]
        passing.sort(key=lambda pair: pair[1], reverse=True)
        return AspectEvidence(aspect, passing, signal)

    @staticmethod
    def report(
        analysis: QueryAnalysis, evidence: list[AspectEvidence], contexts: list[RetrievedChunk], checked: bool = True
    ) -> CoverageReport:
        """!
        @brief Build the coverage report against the final context list.
        @details An aspect counts as covered only if one of its passages made it into contexts (or it was
        answered by analytics).
        @param analysis Query analysis (its question is used for the unmatched-terms list).
        @param evidence Evidence per aspect, in aspect order.
        @param contexts Final context passages sent to the LLM; markers are their 1-based positions.
        @param checked False for single-part questions, so no ratio is reported.
        @return The coverage report.
        """
        position = {c.chunk_id: i for i, c in enumerate(contexts, 1)}
        aspects = []
        for ev in evidence:
            markers = sorted({position[item.chunk_id] for item, _ in ev.passages if item.chunk_id in position})
            covered = ev.analytics or bool(markers)
            sources = sorted({contexts[m - 1].chunk.document_name for m in markers})
            best = max((s for item, s in ev.passages if item.chunk_id in position), default=None)
            aspects.append(
                AspectCoverage(
                    ev.aspect.label,
                    ev.aspect.kind,
                    covered,
                    markers,
                    sources,
                    best,
                    "analytics" if ev.analytics else ev.signal,
                    ev.additional_retrieval,
                    ev.analytics,
                )
            )
        context_terms = set().union(*(term_set(c.chunk.searchable_text) for c in contexts)) if contexts else set()
        unmatched = [t for t in dict.fromkeys(content_terms(analysis.question)) if t not in context_terms]
        return CoverageReport(aspects, checked, unmatched)


def bridge_terms(previous: AspectEvidence, max_terms: int = 6) -> str:
    """!
    @brief Key terms of the sentence that answers the previous part, for a part that refers back to it.
    @details "to whom is it escalated, and how often does that body meet?" - the second part can only be
    searched once the first is resolved, so its retry query borrows the terms of the best
    sentence for the first part ("... escalation to the project steering committee ...").
    @param previous Evidence of the previous part; its passages are searched best first.
    @param max_terms Number of terms taken after the matched term.
    @return Up to two terms before the match, the matched term and max_terms terms after it, or ""
    when no sentence mentions the previous part.
    """
    for item, _ in previous.passages:
        units = [s for line in item.chunk.text.splitlines() for s in split_sentences(line.strip(" |")) if s.strip()]
        for unit in units:
            terms = content_terms(unit)
            hit = next((i for i, t in enumerate(terms) if previous.aspect.matches({t}, own_only=True)), None)
            if hit is not None:
                # The answer to "to whom is it escalated" follows the matched word ("escalation to ... committee").
                return " ".join(dict.fromkeys(terms[max(0, hit - 2) : hit + 1 + max_terms]))
    return ""


def select_contexts(
    evidence: list[AspectEvidence],
    holistic: list[RetrievedChunk],
    fallback: list[RetrievedChunk],
    budget: int,
    min_rerank_score: float,
) -> list[RetrievedChunk]:
    """!
    @brief Pick passages so every covered aspect keeps its best evidence, then fill with the rest.
    @details Order: best passage per aspect (round-robin, so no side crowds out another), the top
    passages for the whole question, then the remaining fused results above the threshold.
    Up to 2 passages per aspect when there are at most 3 aspects, otherwise 1.
    @param evidence Evidence per aspect.
    @param holistic Results for the whole question; the top 2 are added.
    @param fallback Remaining fused results used to fill the budget.
    @param budget Maximum number of passages.
    @param min_rerank_score Reranked passages below this score are not used as holistic/fallback fill.
    @return Selected passages without duplicates, at most budget.
    """
    per_aspect = 2 if len(evidence) <= 3 else 1
    selected: list[RetrievedChunk] = []
    seen: set[str] = set()

    def add(item: RetrievedChunk) -> None:
        """!
        @brief Append a passage unless it is already selected or the budget is full.
        @param item Passage to add.
        """
        if item.chunk_id not in seen and len(selected) < budget:
            selected.append(item)
            seen.add(item.chunk_id)

    for depth in range(per_aspect):
        for ev in evidence:
            if depth < len(ev.passages):
                add(ev.passages[depth][0])
    for item in holistic[:2]:
        if "rerank" not in item.scores or item.scores["rerank"] >= min_rerank_score:
            add(item)
    for item in fallback:
        if "rerank" not in item.scores or item.scores["rerank"] >= min_rerank_score:
            add(item)
    return selected


def answer_completeness(analysis: QueryAnalysis, coverage: CoverageReport, claims: list[dict]) -> dict:
    """!
    @brief Which aspects the answer addresses: a cited claim that mentions the aspect and cites its evidence.
    @details A claim also counts when it sits under a heading that names the aspect. For analytics
    aspects, any claim citing an analytics marker ("A...") counts.
    @param analysis Query analysis with the aspects.
    @param coverage Coverage report (same aspect order as analysis.aspects).
    @param claims Claims of the answer, each with "claim", "citations" and optionally "section".
    @return Dict with "calculated", "value" (share addressed, rounded), "addressed", "missing" and
    "explanation"; not calculated for single-part questions.
    """
    if not coverage.checked:
        return {"calculated": False, "value": None, "addressed": [], "missing": [], "explanation": SINGLE_PART_NOTE}
    addressed, missing = [], []
    for aspect, cov in zip(analysis.aspects, coverage.aspects, strict=True):
        evidence_markers = {str(m) for m in cov.markers}
        ok = False
        for claim in claims:
            cited = set(claim.get("citations") or [])
            if cov.analytics and any(c.startswith("A") for c in cited):
                ok = True
            elif cited & evidence_markers:
                # The claim names the item / touches the part, or sits under that part's heading.
                heading = claim.get("section") or ""
                under_heading = bool(heading) and aspect.matches(term_set(heading))
                ok = aspect.matches(term_set(claim["claim"])) or under_heading
            if ok:
                break
        (addressed if ok else missing).append(aspect.label)
    value = len(addressed) / len(analysis.aspects) if analysis.aspects else None
    return {
        "calculated": True,
        "value": None if value is None else round(value, 3),
        "addressed": addressed,
        "missing": missing,
        "explanation": COMPLETENESS_EXPLANATION,
    }
