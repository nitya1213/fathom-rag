"""!
@file query_router.py
@brief Query router: decide *how* a question should be answered.
@details

Deterministic rules handle the vast majority of questions (fast, free, explainable and
testable). The LLM router is consulted only when ``ROUTER_USE_LLM=true`` *and* the rules
are not confident (i.e. the question fell through to the default route).
@author nitya
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import StrEnum

from app.agents.query_analysis import QueryAnalysis, analyze_question
from app.core.logging import get_logger
from app.core.text_utils import content_terms
from app.generation.llm_provider import LLMProvider
from app.generation.prompts import ROUTER_PROMPT

logger = get_logger(__name__)


class Route(StrEnum):
    """! @brief How a question is answered: a retrieval strategy, the analytics engine, both, or not at all."""

    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"
    MULTI_DOCUMENT = "multi_document"
    GRAPH = "graph"
    ANALYTICS = "analytics"
    ANALYTICS_AND_DOCUMENTS = "analytics_and_documents"
    UNSUPPORTED = "unsupported"


## Retrieval strategy used for each route; routes missing here (analytics, unsupported) do no document search.
ROUTE_TO_STRATEGY = {
    Route.SEMANTIC: "semantic",
    Route.KEYWORD: "keyword",
    Route.HYBRID: "hybrid",
    Route.MULTI_DOCUMENT: "hybrid",
    Route.GRAPH: "graph",
    Route.ANALYTICS_AND_DOCUMENTS: "hybrid",
}


@dataclass
class RouteDecision:
    """!
    @brief The router's choice plus why it was made.
    @par Fields
    - confidence: Rule/LLM confidence in [0, 1]; below the LLM threshold the LLM router may override it.
    - reasons: Human-readable reasons shown in the UI.
    - method: "rules" or "llm".
    """

    route: Route
    confidence: float
    reasons: list[str] = field(default_factory=list)
    method: str = "rules"

    @property
    def strategy(self) -> str | None:
        """! @brief Retrieval strategy for this route, or None when the route does no document search."""
        return ROUTE_TO_STRATEGY.get(self.route)

    def to_dict(self) -> dict:
        """!
        @brief Serialise the decision for the API.
        @return Dict with route (as a string), confidence, reasons, method and strategy.
        """
        data = asdict(self)
        data["route"] = self.route.value
        data["strategy"] = self.strategy
        return data


_GREETING = re.compile(
    r"^\s*(hi|hello|hey|yo|thanks|thank you|good (morning|afternoon|evening)|how are you|"
    r"who are you|what can you do)\b",
    re.I,
)
_INJECTION = re.compile(
    r"\b(ignore|disregard) (all |the |your )?(previous|prior|above) (instructions|rules)\b|"
    r"\b(system prompt|jailbreak)\b",
    re.I,
)
_DOC_CUES = re.compile(
    r"\b(polic(y|ies)|defin(e|ed|es|ition)|rules?|guidelines?|documentation|according to|why|"
    r"explain|formula|calculated|computed|eligib\w*|qualif\w*|required|requirements?|threshold|"
    r"means?|meaning|process|procedure|owner|responsible|sla|needs?|count(s|ed)? as|considered|"
    r"how much (is|are|does|do)|what (is|are) the (amount|tiers?|rules?))\b",
    re.I,
)
_STRONG_DATA = re.compile(
    r"\b(dataset|in the data|records?|total|average|avg|mean|median|sum|trend|week over week|"
    r"month over month|january|february|march|april|june|july|august|september|october|november|december|"
    r"q[1-4]|\d{4}-\d{2}-\d{2})\b",
    re.I,
)
_COMPARE = re.compile(
    r"\b(compare|comparison|differences?|differ|different|versus|vs\.?|contrast|similarit\w*|"
    r"both|across (the )?(documents|policies|sources))\b",
    re.I,
)
_GRAPH = re.compile(
    r"\b(relat(ed|ionship|ionships|e|es)|connect(ed|ion|ions|s)?|depend(s|ency|encies|ent)?|"
    r"linked|links?|affects?|affected|impacts?|influences?|upstream|downstream|lineage|"
    r"feeds?( into)?|flows? into|chain|path)\b",
    re.I,
)
_IDENTIFIER = re.compile(r"\b[A-Z]{2,5}-\d{2,4}\b|\b[a-z]+(?:_[a-z0-9]+)+\b|\"[^\"]+\"|'[^']{3,}'")
_CONCEPTUAL = re.compile(
    r"^\s*(why|explain|how (does|do|can|should)|what (happens|are the benefits|is the purpose))\b", re.I
)
_MULTI_PART = re.compile(r"\?\s*\S.*\?|\b(and|also) (how|what|which|when|why|who|where|does|is|are)\b", re.I)


class QueryRouter:
    """!
    @brief Picks how to answer a question (semantic, keyword, hybrid, multi-document, graph, analytics...).
    @details Entry point ``route``.
    """

    def __init__(
        self,
        is_analytics: Callable[[str], bool],
        llm: LLMProvider | None = None,
        use_llm: bool = False,
        llm_threshold: float = 0.6,
        data_cue: Callable[[str], str | None] | None = None,
        dataset_description: str = "no structured dataset loaded",
    ) -> None:
        """!
        @brief Create the router.
        @param is_analytics Predicate: does the question ask for a dataset calculation?
        @param llm Optional LLM for the fallback router.
        @param use_llm Enable the LLM router (only effective when llm is given).
        @param llm_threshold Rule decisions with lower confidence are sent to the LLM router.
        @param data_cue Returns the dataset term a question mentions (e.g. a column value), or None.
        @param dataset_description Short dataset description included in the LLM router prompt.
        """
        self.is_analytics = is_analytics
        self.data_cue = data_cue or (lambda _: None)
        self.dataset_description = dataset_description
        self.llm = llm
        self.use_llm = use_llm and llm is not None
        self.llm_threshold = llm_threshold

    def route(self, question: str, analysis: QueryAnalysis | None = None) -> RouteDecision:
        """!
        @brief Route a question: rules first, LLM only when enabled and the rules are not confident.
        @param question The user's question.
        @param analysis Optional pre-computed query analysis.
        @return The routing decision.
        """
        decision = self._rules(question, analysis)
        if self.use_llm and decision.confidence < self.llm_threshold:
            llm_decision = self._llm_route(question)
            if llm_decision is not None:
                return llm_decision
        return decision

    # -------------------------------------------------------------- rules
    def _rules(self, question: str, analysis: QueryAnalysis | None = None) -> RouteDecision:
        """!
        @brief Deterministic routing rules, checked in order.
        @details unsupported (empty, prompt injection, small talk) -> analytics / analytics+documents
        -> multi-document (comparison, multi-aspect, comparison cue, several parts) -> graph
        (relationship cue) -> keyword (exact identifier) -> semantic (conceptual question) -> hybrid.
        @param question The user's question.
        @param analysis Optional query analysis; computed here when not given.
        @return The rule-based decision.
        """
        q = question.strip()
        terms = content_terms(q)
        if not terms:
            return RouteDecision(Route.UNSUPPORTED, 0.95, ["Empty or content-free question."])
        if _INJECTION.search(q):
            return RouteDecision(Route.UNSUPPORTED, 0.95, ["Looks like an attempt to override system instructions."])
        if _GREETING.search(q) and len(terms) <= 4:
            return RouteDecision(Route.UNSUPPORTED, 0.9, ["Greeting / small talk, not a knowledge question."])

        doc_cue = _DOC_CUES.search(q)
        if self.is_analytics(q):
            match = _STRONG_DATA.search(q)
            strong = self.data_cue(q) or (match.group(0) if match else None)
            if strong and doc_cue:
                return RouteDecision(
                    Route.ANALYTICS_AND_DOCUMENTS,
                    0.8,
                    [f"Needs dataset numbers ('{strong}') and document knowledge ('{doc_cue.group(0)}')."],
                )
            if strong or not doc_cue:
                cue = f" ('{strong}')" if strong else ""
                reason = f"Numerical question about the structured dataset{cue}."
                return RouteDecision(Route.ANALYTICS, 0.85 if strong else 0.65, [reason])
            # e.g. "how many units are required for break-even" -> a document question, not a calculation
        analysis = analysis or analyze_question(q)
        if analysis.answer_type == "comparison":
            items = ", ".join(analysis.subjects)
            return RouteDecision(
                Route.MULTI_DOCUMENT, 0.8, [f"Comparison of {items}; retrieves evidence for each item."]
            )
        if analysis.multi_aspect:
            return RouteDecision(
                Route.MULTI_DOCUMENT,
                0.8,
                [
                    f"{analysis.answer_type.replace('_', '-')} question with {len(analysis.aspects)} parts; "
                    "needs evidence for each part."
                ],
            )
        compare = _COMPARE.search(q)
        if compare or _MULTI_PART.search(q):
            reason = f"Comparison cue '{compare.group(0)}'" if compare else "Question has multiple parts"
            return RouteDecision(Route.MULTI_DOCUMENT, 0.8, [f"{reason}; needs evidence for each part."])
        graph = _GRAPH.search(q)
        if graph:
            return RouteDecision(
                Route.GRAPH, 0.8, [f"Relationship cue '{graph.group(0)}'; use knowledge-graph traversal."]
            )
        identifier = _IDENTIFIER.search(q)
        if identifier:
            return RouteDecision(
                Route.KEYWORD, 0.85, [f"Exact identifier '{identifier.group(0)}' favours keyword search."]
            )
        if _CONCEPTUAL.search(q) and len(terms) >= 4:
            return RouteDecision(Route.SEMANTIC, 0.7, ["Conceptual, paraphrase-friendly question; dense retrieval."])
        return RouteDecision(Route.HYBRID, 0.55, ["General document question; hybrid retrieval is the safest default."])

    # ---------------------------------------------------------------- LLM
    def _llm_route(self, question: str) -> RouteDecision | None:
        """!
        @brief Ask the LLM to classify the question into a Route.
        @param question The user's question.
        @return The LLM decision (confidence 0.75), or None on an invalid label, bad JSON or provider error.
        """
        try:
            data = self.llm.generate_json(
                [
                    {
                        "role": "user",
                        "content": ROUTER_PROMPT.format(question=question, dataset=self.dataset_description),
                    }
                ],
                temperature=0.0,
                max_tokens=120,
            )
            route = Route(str(data.get("route", "")).strip().lower())
            return RouteDecision(route, 0.75, [str(data.get("reason", "LLM classification"))[:200]], method="llm")
        except Exception as exc:  # invalid label, bad JSON or provider error -> keep rule decision
            logger.warning("LLM routing failed; using rule-based route", extra={"data": {"error": str(exc)}})
            return None
