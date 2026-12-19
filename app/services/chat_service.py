"""!
@file chat_service.py
@brief Chat use case: the end-to-end question answering workflow.
@details
Version 1 (``mode="v1"``) - foundational RAG:
    question -> query embedding -> vector top-k -> evidence gate -> grounded generation
    -> validation -> citations

Version 2 (``mode="v2"``) - advanced RAG:
    question -> query analysis (answer type, compared items, parts) -> router
    -> agent tool plan (hybrid / graph / one search per item or part / analytics)
    -> per-part sufficiency check (+ one additional retrieval per uncovered part)
    -> coverage-aware evidence selection -> evidence gate -> structured grounded generation
    -> claim-level validation -> citations, faithfulness and completeness
    If the advanced workflow fails, it falls back to standard hybrid RAG.
@author nitya
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from app.agents.orchestrator import AgentOrchestrator, AgentRun
from app.agents.query_analysis import Aspect, QueryAnalysis, analyze_question, refers_back
from app.agents.query_router import QueryRouter, Route, RouteDecision
from app.agents.tools import ToolContext
from app.analytics.engine import AnalyticsResult
from app.core.logging import get_logger
from app.core.models import GraphFact, RetrievedChunk
from app.core.text_utils import content_terms
from app.generation.answer_generator import AnswerGenerator, GeneratedAnswer, generation_info
from app.generation.llm_provider import LLMProvider
from app.generation.prompts import QUERY_REWRITE_PROMPT
from app.generation.validator import FAITHFULNESS_EXPLANATION, is_refusal, parse_citations, refusal_report
from app.persistence.repositories import ChatRepository
from app.retrieval.coverage import (
    AspectEvidence,
    CoverageChecker,
    CoverageReport,
    answer_completeness,
    bridge_terms,
    select_contexts,
)
from app.retrieval.evidence import EvidenceAssessment, EvidenceGate
from app.retrieval.hybrid_retriever import reciprocal_rank_fusion
from app.retrieval.vector_store import SearchFilter
from app.services.retrieval_service import RetrievalService

logger = get_logger(__name__)

OUT_OF_SCOPE_MESSAGE = (
    "I answer questions about the documents in the knowledge base and the structured dataset. "
    "Please ask a question about those."
)
_FOLLOW_UP = re.compile(
    r"\b(it|its|this|that|these|those|they|them|the same|above|previous|former|latter)\b|"
    r"^\s*(and|what about|how about|also)\b",
    re.I,
)
_STRATEGY_TO_ROUTE = {
    "semantic": Route.SEMANTIC,
    "keyword": Route.KEYWORD,
    "hybrid": Route.HYBRID,
    "graph": Route.GRAPH,
}


## @brief Per-request chat options (part of the chat API request body).
#  @details mode selects the V1 or V2 workflow; strategy "auto" lets the router decide;
#  top_k / candidate_k override the configured result and rerank pool sizes; use_agent enables the
#  LLM tool planner; document_ids / categories restrict retrieval to those documents.
class ChatOptions(BaseModel):
    mode: Literal["v1", "v2"] = "v2"
    strategy: Literal["auto", "semantic", "keyword", "hybrid", "graph"] = "auto"
    top_k: int | None = Field(None, ge=1, le=20)
    candidate_k: int | None = Field(None, ge=1, le=100)
    use_reranker: bool = True
    use_agent: bool = Field(False, description="Use the LLM tool-planning agent (requires an LLM provider).")
    document_ids: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)

    def search_filter(self) -> SearchFilter | None:
        """!
        @brief Metadata filter built from document_ids and categories.
        @return The filter, or None when neither is set.
        """
        f = SearchFilter(document_ids=self.document_ids, categories=self.categories)
        return None if f.is_empty() else f


@dataclass
class PreparedTurn:
    """!
    @brief Everything gathered for one question before the answer is generated.
    @par Fields
    - retrieval_query: Standalone query used for retrieval (follow-ups are rewritten with history).
    - strategy: Retrieval strategy actually used.
    - route: Router decision (V2 only).
    - contexts: Final passages given to the generator; their 1-based positions are the citation markers.
    - analytics: Analytics results; cited as [A1], [A2], ...
    - reasoning: Human-readable steps shown in the UI.
    - trace: Agent tool call trace.
    - planner: Which planner produced the tool plan.
    - direct: A ready answer that skips generation (out of scope, analytics-only).
    - reranker_status: "applied", "disabled" or "unavailable".
    - focus_questions: Per-step questions passed to the generator when several searches were run.
    - timings: Milliseconds per stage.
    - fallback_used: True when the V2 workflow failed and standard hybrid RAG was used.
    """

    question: str
    retrieval_query: str
    options: ChatOptions
    strategy: str
    route: RouteDecision | None = None
    contexts: list[RetrievedChunk] = field(default_factory=list)
    graph_facts: list[GraphFact] = field(default_factory=list)
    graph_paths: list[list[str]] = field(default_factory=list)
    analytics: list[AnalyticsResult] = field(default_factory=list)
    reasoning: list[dict] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    planner: str | None = None
    evidence: EvidenceAssessment | None = None
    direct: GeneratedAnswer | None = None
    reranker_status: str = "disabled"
    focus_questions: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    fallback_used: bool = False
    analysis: QueryAnalysis | None = None
    coverage: CoverageReport | None = None

    @property
    def answerable(self) -> bool:
        """! @brief True when there are analytics results or the evidence gate passed."""
        return bool(self.analytics) or (self.evidence is not None and self.evidence.sufficient)


class ChatService:
    """!
    @brief Answers a question end to end (V1 or V2 workflow) and stores the turn.
    @details Entry points: ``ask`` or ``stream``.
    """

    def __init__(
        self,
        retrieval: RetrievalService,
        router: QueryRouter,
        orchestrator: AgentOrchestrator,
        generator: AnswerGenerator,
        gate: EvidenceGate,
        chats: ChatRepository,
        llm: LLMProvider | None = None,
        history_turns: int = 4,
        default_top_k: int = 5,
    ) -> None:
        """!
        @brief Wire the chat workflow.
        @param retrieval Retrieval service.
        @param router Query router (V2).
        @param orchestrator Agent orchestrator that runs the tool plan (V2).
        @param generator Grounded answer generator.
        @param gate Evidence gate; its thresholds are also used by the coverage checker.
        @param chats Chat history repository.
        @param llm LLM provider used to rewrite follow-up questions; None to skip rewriting.
        @param history_turns Number of previous turns (user + assistant) loaded as history; 0 disables history.
        @param default_top_k Number of passages when the request does not set top_k.
        """
        self.retrieval = retrieval
        self.router = router
        self.orchestrator = orchestrator
        self.generator = generator
        self.gate = gate
        self.chats = chats
        self.llm = llm
        self.history_turns = history_turns
        self.default_top_k = default_top_k
        self.coverage = CoverageChecker(retrieval.score_relevance, gate.min_rerank_score, gate.min_keyword_coverage)

    # ================================================================ public
    def ask(
        self, question: str, session_id: str = "default", options: ChatOptions | None = None, persist: bool = True
    ) -> dict:
        """!
        @brief Answer a question and persist the turn.
        @param question The user's question.
        @param session_id Conversation id used to load and store history.
        @param options Chat options; defaults when None.
        @param persist Store the question and answer in the chat history.
        @return The chat response as a dict (answer, citations, contexts, quality, reasoning, timings, ...).
        """
        options = options or ChatOptions()
        started = time.perf_counter()
        history = self._history(session_id)
        turn = self.prepare(question, options, history)
        t0 = time.perf_counter()
        answer = turn.direct or self._generate(turn, history)
        turn.timings["generation"] = round((time.perf_counter() - t0) * 1000, 1)
        turn.timings["total"] = round((time.perf_counter() - started) * 1000, 1)
        response = self._response(turn, answer, session_id)
        if persist:
            self._persist(session_id, question, response)
        return response

    def stream(
        self, question: str, session_id: str = "default", options: ChatOptions | None = None, persist: bool = True
    ) -> Iterator[dict]:
        """!
        @brief Yield NDJSON-ready events: ``start`` (retrieval results), ``token``..., ``end`` (validated answer).
        @param question The user's question.
        @param session_id Conversation id used to load and store history.
        @param options Chat options; defaults when None.
        @param persist Store the question and answer in the chat history.
        @return An iterator of event dicts; the ``end`` event carries the same fields as ask().
        """
        options = options or ChatOptions()
        started = time.perf_counter()
        history = self._history(session_id)
        turn = self.prepare(question, options, history)
        yield {"type": "start", **self._retrieval_payload(turn)}
        t0 = time.perf_counter()
        if turn.direct is not None:
            final = turn.direct
            yield {"type": "token", "content": final.answer}
        elif not turn.answerable:
            final = self.generator.insufficient(question)
            yield {"type": "token", "content": final.answer}
        else:
            final = None
            for item in self.generator.stream(**self._generation_args(turn, history)):
                if isinstance(item, GeneratedAnswer):
                    final = item
                else:
                    yield {"type": "token", "content": item}
        turn.timings["generation"] = round((time.perf_counter() - t0) * 1000, 1)
        turn.timings["total"] = round((time.perf_counter() - started) * 1000, 1)
        response = self._response(turn, final, session_id)
        if persist:
            self._persist(session_id, question, response)
        yield {"type": "end", **response}

    def history(self, session_id: str) -> list[dict]:
        """!
        @brief Full stored history of a conversation.
        @param session_id Conversation id.
        @return Messages (role, content, payload, created_at) oldest first.
        """
        return [
            {
                "role": row.role,
                "content": row.content,
                "payload": row.payload,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in self.chats.history(session_id)
        ]

    def clear(self, session_id: str) -> int:
        """!
        @brief Delete a conversation's history.
        @param session_id Conversation id.
        @return Number of deleted messages.
        """
        return self.chats.clear(session_id)

    # ============================================================== prepare
    def prepare(self, question: str, options: ChatOptions, history: list[dict] | None = None) -> PreparedTurn:
        """!
        @brief Run everything before generation: contextualise, analyse, retrieve, check evidence.
        @details V2 errors are logged and answered with standard hybrid RAG instead (fallback_used).
        @param question The user's question.
        @param options Chat options (mode decides V1 or V2).
        @param history Recent messages, used to rewrite follow-up questions.
        @return The prepared turn.
        """
        question = question.strip()
        retrieval_query = self._contextualize(question, history or [])
        top_k = options.top_k or self.default_top_k
        # A follow-up prefixed with the previous question is analysed on its own wording.
        concatenated = retrieval_query != question and retrieval_query.endswith(question)
        analysis = analyze_question(question if concatenated else retrieval_query)
        if options.mode == "v1":
            turn = self._prepare_v1(question, retrieval_query, options, top_k)
            turn.analysis = analysis
            self._report_coverage(turn, use_reranker=False)
            return turn
        try:
            return self._prepare_v2(question, retrieval_query, options, top_k, analysis)
        except Exception as exc:
            logger.exception("Advanced workflow failed; falling back to standard RAG")
            turn = self._prepare_standard(question, retrieval_query, options, top_k, "hybrid")
            turn.analysis = analysis
            self._report_coverage(turn, use_reranker=False)
            turn.fallback_used = True
            turn.reasoning.insert(
                0,
                {
                    "step": "Fallback",
                    "detail": f"Advanced workflow failed ({type(exc).__name__}); used standard hybrid RAG.",
                },
            )
            return turn

    def _prepare_v1(self, question: str, rq: str, options: ChatOptions, top_k: int) -> PreparedTurn:
        """!
        @brief Foundational RAG: dense retrieval only, no reranking, routing, graph or agents.
        @param question The user's question.
        @param rq Retrieval query.
        @param options Chat options (only the metadata filter is used).
        @param top_k Number of passages.
        @return The prepared turn with the evidence assessment.
        """
        t0 = time.perf_counter()
        outcome = self.retrieval.search(
            rq, "semantic", top_k=top_k, use_reranker=False, search_filter=options.search_filter()
        )
        turn = PreparedTurn(question, rq, options, "semantic", contexts=outcome.results, reranker_status="disabled")
        turn.timings["retrieval"] = round((time.perf_counter() - t0) * 1000, 1)
        turn.evidence = self.gate.assess(rq, turn.contexts)
        turn.reasoning.append(
            {"step": "Semantic retrieval", "detail": f"Top {len(turn.contexts)} chunks by cosine similarity."}
        )
        return turn

    def _prepare_standard(
        self, question: str, rq: str, options: ChatOptions, top_k: int, strategy: str
    ) -> PreparedTurn:
        """!
        @brief Single-strategy RAG with reranking and context filtering (used as the V2 fallback).
        @param question The user's question.
        @param rq Retrieval query.
        @param options Chat options (candidate_k, reranker, filter).
        @param top_k Number of passages.
        @param strategy Retrieval strategy name.
        @return The prepared turn with the evidence assessment.
        """
        outcome = self.retrieval.search(
            rq,
            strategy,
            top_k=top_k,
            candidate_k=options.candidate_k,
            use_reranker=options.use_reranker,
            search_filter=options.search_filter(),
        )
        turn = PreparedTurn(
            question, rq, options, strategy, contexts=outcome.results, reranker_status=outcome.reranker_status
        )
        turn.contexts = self.gate.filter_context(turn.contexts)
        turn.evidence = self.gate.assess(rq, turn.contexts)
        return turn

    def _prepare_v2(
        self, question: str, rq: str, options: ChatOptions, top_k: int, analysis: QueryAnalysis
    ) -> PreparedTurn:
        """!
        @brief Advanced RAG: route, run the agent tool plan, check coverage per part, gate the evidence.
        @details Broad (summary) questions keep more passages: min(10, max(top_k + 3, 8)).
        Out-of-scope questions get a direct refusal; analytics questions are answered directly from
        the analytics result, or fall back to hybrid document search when the dataset cannot answer.
        @param question The user's question.
        @param rq Retrieval query.
        @param options Chat options.
        @param top_k Number of passages.
        @param analysis Query analysis of the question.
        @return The prepared turn.
        """
        t0 = time.perf_counter()
        if options.strategy != "auto":
            decision = RouteDecision(
                _STRATEGY_TO_ROUTE[options.strategy], 1.0, ["Strategy selected by the user."], method="user"
            )
        else:
            decision = self.router.route(question, analysis)
        turn = PreparedTurn(question, rq, options, decision.strategy or decision.route.value, route=decision)
        turn.analysis = analysis
        turn.timings["routing"] = round((time.perf_counter() - t0) * 1000, 1)
        turn.reasoning.append({"step": "Query analysis", "detail": _describe_analysis(analysis)})
        if analysis.breadth == "broad":
            top_k = min(10, max(top_k + 3, 8))
            turn.reasoning.append(
                {"step": "Broader retrieval", "detail": f"Summary request: up to {top_k} passages are kept."}
            )
        turn.reasoning.append(
            {
                "step": "Routing",
                "detail": f"{decision.route.value} ({decision.method}, "
                f"confidence {decision.confidence:.2f}): "
                f"{' '.join(decision.reasons)}",
            }
        )
        if decision.route is Route.UNSUPPORTED:
            report = refusal_report("Not calculated: the question was declined as out of scope.")
            turn.direct = GeneratedAnswer(OUT_OF_SCOPE_MESSAGE, "router", [], True, report)
            return turn

        t1 = time.perf_counter()
        ctx = ToolContext(options.search_filter(), options.use_reranker, top_k, options.candidate_k)
        run = self.orchestrator.run(rq, decision, ctx, use_llm_planner=options.use_agent, analysis=analysis)
        turn.timings["agent"] = round((time.perf_counter() - t1) * 1000, 1)
        self._absorb_run(turn, run, top_k)

        if decision.route is Route.ANALYTICS:
            if turn.analytics:
                result = turn.analytics[0]
                turn.direct = self.generator.finalize(
                    f"{result.summary} [A1]", [], turn.analytics, "analytics_engine", None
                )
                return turn
            # The question was not computable; treat it as a document question instead.
            turn.reasoning.append(
                {
                    "step": "Analytics fallback",
                    "detail": "The dataset could not answer this; searching documents instead.",
                }
            )
            run = self.orchestrator.run(rq, RouteDecision(Route.HYBRID, 0.5), ctx, analysis=analysis)
            turn.strategy = "hybrid"
            self._absorb_run(turn, run, top_k)

        t2 = time.perf_counter()
        if analysis.multi_aspect:
            self._ensure_coverage(turn, run, ctx, top_k)
        else:
            turn.contexts = self.gate.filter_context(turn.contexts)
            self._verify_sub_questions(turn, run)
        turn.evidence = self.gate.assess(rq, turn.contexts)
        if not analysis.multi_aspect:
            self._report_coverage(turn, use_reranker=options.use_reranker)
        elif turn.coverage and turn.coverage.covered == 0 and not turn.analytics:
            turn.evidence = EvidenceAssessment(
                False, "No part of the question is covered by a relevant passage.", "coverage", None, 0.0
            )
        elif turn.coverage and turn.coverage.covered and not turn.evidence.sufficient:
            # A long multi-part question rarely scores well against any single passage; each part
            # was already checked against its own evidence, so partial coverage is answerable.
            turn.evidence = EvidenceAssessment(
                True,
                f"{turn.coverage.covered} of {len(turn.coverage.aspects)} parts have a passage that passes "
                f"the relevance threshold for that part; the whole question scored lower "
                f"({turn.evidence.reason})",
                "coverage",
                turn.evidence.top_score,
                turn.evidence.keyword_coverage,
            )
        turn.timings["coverage"] = round((time.perf_counter() - t2) * 1000, 1)
        turn.reasoning.append({"step": "Evidence check", "detail": turn.evidence.reason})
        return turn

    # ============================================================ coverage
    def _ensure_coverage(self, turn: PreparedTurn, run: AgentRun, ctx: ToolContext, top_k: int) -> None:
        """!
        @brief Every part of the question needs its own evidence; search again once for parts that lack it.
        @details At most 3 parts get an additional retrieval (wider pool of at least 40 candidates). A part
        that refers back to the previous one borrows that part's bridge terms. The final context is then
        selected per part with a budget of min(10, max(top_k, 2 * parts + 2)).
        @param turn Turn being prepared; contexts, coverage, trace and reasoning are updated.
        @param run Agent run whose step results form the candidate pool.
        @param ctx Tool context of the run (filter, reranker, candidate_k).
        @param top_k Number of passages requested.
        """
        analysis = turn.analysis
        use_reranker = turn.options.use_reranker
        pool = list({r.chunk_id: r for step in run.steps for r in step.results}.values())
        evidence: list[AspectEvidence] = []
        for aspect in analysis.aspects:
            if turn.analytics and self.orchestrator.is_analytics(aspect.label):
                evidence.append(AspectEvidence(aspect, signal="analytics", analytics=True))
            else:
                evidence.append(self.coverage.evidence(aspect, pool, use_reranker))

        wider = ToolContext(ctx.search_filter, ctx.use_reranker, None, max(40, ctx.candidate_k or 0))
        for ev in [e for e in evidence if not e.passages and not e.analytics][:3]:
            query = _retry_query(ev.aspect)
            index = evidence.index(ev)
            bridge = ""
            if ev.aspect.kind != "subject" and index and refers_back(ev.aspect.label):
                bridge = bridge_terms(evidence[index - 1])
            extra = [f"{ev.aspect.label} {bridge}"] if bridge else None
            if bridge:
                query = f"{ev.aspect.label} {bridge}"
            result = self.orchestrator.tools.execute(
                "search_documents", {"query": query, "strategy": "hybrid", "top_k": 5}, wider
            )
            turn.trace.append(result.trace())
            found = self.coverage.evidence(ev.aspect, result.evidence, use_reranker, extra)
            ev.passages, ev.signal, ev.additional_retrieval = found.passages, found.signal, True
            docs = ", ".join(sorted({item.chunk.document_name for item, _ in found.passages})) or "none"
            outcome = f"found evidence in {docs}" if found.passages else "still no relevant passage"
            turn.reasoning.append(
                {
                    "step": f"Additional retrieval: {ev.aspect.label}",
                    "detail": f"No retrieved passage covered this part; searched again for '{query}' - {outcome}.",
                }
            )

        holistic = next((s.results for s in run.steps if s.question == turn.retrieval_query), [])
        budget = min(10, max(top_k, 2 * len(evidence) + 2))
        turn.contexts = select_contexts(evidence, holistic, turn.contexts, budget, self.gate.min_rerank_score)
        turn.coverage = self.coverage.report(analysis, evidence, turn.contexts)
        for cov in turn.coverage.aspects:
            if cov.analytics:
                detail = "covered by the analytics result [A1]."
            elif cov.covered:
                where = ", ".join(f"[{m}]" for m in cov.markers)
                detail = f"covered by {', '.join(cov.sources)} (passages {where})."
            else:
                detail = "NOT covered by any relevant passage; the answer states this limitation."
            turn.reasoning.append({"step": f"Coverage: {cov.label}", "detail": detail})

    def _report_coverage(self, turn: PreparedTurn, use_reranker: bool) -> None:
        """!
        @brief Coverage without additional retrieval (V1, single-part questions, fallback).
        @details For a single-part question the report is not "checked": the evidence gate alone decides.
        @param turn Turn with analysis, contexts and evidence; its coverage is set.
        @param use_reranker Use the cross-encoder for per-part relevance.
        """
        analysis = turn.analysis
        if analysis is None:
            return
        if analysis.multi_aspect:
            evidence = [self.coverage.evidence(a, turn.contexts, use_reranker) for a in analysis.aspects]
            turn.coverage = self.coverage.report(analysis, evidence, turn.contexts)
            return
        sufficient = turn.evidence is not None and turn.evidence.sufficient
        passages = [(c, c.score) for c in turn.contexts] if sufficient else []
        evidence = [AspectEvidence(analysis.aspects[0], passages, turn.evidence.signal if turn.evidence else "none")]
        turn.coverage = self.coverage.report(analysis, evidence, turn.contexts, checked=False)

    def _absorb_run(self, turn: PreparedTurn, run: AgentRun, top_k: int) -> None:
        """!
        @brief Copy an agent run's results into the turn (trace, graph facts, analytics, contexts, reasoning).
        @param turn Turn to update.
        @param run Finished agent run.
        @param top_k Number of passages to keep from the fused tool results.
        """
        turn.planner = run.planner
        turn.trace.extend(run.trace)
        turn.graph_facts = run.graph_facts[:12]
        turn.graph_paths = run.graph_paths
        turn.analytics = run.analytics
        statuses = [t for t in run.trace if t["tool"] == "search_documents"]
        if statuses:
            turn.reranker_status = (
                "applied"
                if any("rerank" in r.scores for s in run.steps for r in s.results)
                else ("disabled" if not turn.options.use_reranker else "unavailable")
            )
        for tool in run.trace:
            turn.reasoning.append({"step": f"Tool: {tool['tool']}", "detail": tool["summary"]})
        if run.errors:
            turn.reasoning.append({"step": "Tool errors", "detail": "; ".join(run.errors)})
        turn.contexts = self._fuse_steps(run, top_k)
        if len(run.steps) > 1 or (run.analytics and run.steps):
            turn.focus_questions = [step.question for step in run.steps]

    @staticmethod
    def _fuse_steps(run: AgentRun, top_k: int) -> list[RetrievedChunk]:
        """!
        @brief Combine evidence from several tool calls. Multi-part questions interleave parts for coverage.
        @details Results are interleaved round-robin across steps (limit min(top_k + 2, 8)). If that is
        too many, the first `limit` interleaved results plus the top 2 by RRF across steps are kept.
        @param run Agent run.
        @param top_k Number of passages requested.
        @return The combined passages.
        """
        steps = [s for s in run.steps if s.results]
        if not steps:
            return []
        if len(steps) == 1:
            return steps[0].results[:top_k]
        merged: list[RetrievedChunk] = []
        seen: set[str] = set()
        limit = min(top_k + 2, 8)
        for depth in range(max(len(s.results) for s in steps)):
            for step in steps:
                if depth < len(step.results) and step.results[depth].chunk_id not in seen:
                    merged.append(step.results[depth])
                    seen.add(step.results[depth].chunk_id)
        if len(merged) <= limit:
            return merged
        fused = reciprocal_rank_fusion({f"step{i}": s.results for i, s in enumerate(steps)})
        keep = {r.chunk_id for r in merged[:limit]} | {r.chunk_id for r in fused[:2]}
        return [r for r in merged if r.chunk_id in keep][:limit]

    def _verify_sub_questions(self, turn: PreparedTurn, run: AgentRun) -> None:
        """!
        @brief Add a reasoning step per sub-question saying whether its own results pass the evidence gate.
        @param turn Turn whose reasoning is extended.
        @param run Agent run; nothing is added when it has fewer than 2 sub-questions.
        """
        if len(run.sub_questions) < 2:
            return
        for step in run.steps:
            assessment = self.gate.assess(step.question, step.results)
            status = "evidence found" if assessment.sufficient else "NO sufficient evidence"
            docs = ", ".join(sorted({r.chunk.document_name for r in step.results[:3]})) or "none"
            turn.reasoning.append({"step": f"Sub-question: {step.question}", "detail": f"{status} ({docs})."})

    # ============================================================ generate
    def _generate(self, turn: PreparedTurn, history: list[dict]) -> GeneratedAnswer:
        """!
        @brief Generate the grounded answer, or the insufficient-evidence answer if not answerable.
        @param turn Prepared turn.
        @param history Recent messages.
        @return The generated answer.
        """
        if not turn.answerable:
            return self.generator.insufficient(turn.question)
        return self.generator.generate(**self._generation_args(turn, history))

    @staticmethod
    def _generation_args(turn: PreparedTurn, history: list[dict]) -> dict:
        """!
        @brief Keyword arguments for the generator, shared by ask() and stream() so both paths always
        produce the same answer.
        @details Contexts are only passed when the evidence is sufficient.
        @param turn Prepared turn.
        @param history Recent messages.
        @return Generator keyword arguments.
        """
        args = {
            "question": turn.question,
            "contexts": turn.contexts if (turn.evidence and turn.evidence.sufficient) else [],
            "history": history,
            "graph_facts": turn.graph_facts,
            "analytics": turn.analytics,
            "focus_questions": turn.focus_questions or None,
        }
        if turn.options.mode == "v2":  # V2 follows the analysed structure; V1 stays the unstructured baseline
            args.update(analysis=turn.analysis, coverage=turn.coverage)
        return args

    # ============================================================= helpers
    def _contextualize(self, question: str, history: list[dict]) -> str:
        """!
        @brief Turn a follow-up ("what about its threshold?") into a standalone retrieval query.
        @details Only questions of at most 14 words with a follow-up cue (pronoun, "what about", ...) are
        rewritten. The LLM rewrite is used when it looks usable; otherwise the previous user question is
        prepended.
        @param question The user's question.
        @param history Recent messages.
        @return The retrieval query (the question itself when it is not a follow-up).
        """
        previous = [m["content"] for m in history if m["role"] == "user"]
        if not previous or not _FOLLOW_UP.search(question) or len(question.split()) > 14:
            return question
        if self.llm is not None:
            convo = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-4:])
            try:
                rewritten = (
                    self.llm.generate(
                        [{"role": "user", "content": QUERY_REWRITE_PROMPT.format(history=convo, question=question)}],
                        temperature=0.0,
                        max_tokens=80,
                    )
                    .strip()
                    .strip('"')
                )
                usable = (
                    len(rewritten) <= 300
                    and len(content_terms(rewritten)) >= 2
                    and not is_refusal(rewritten)
                    and not parse_citations(rewritten)
                )
                if usable:
                    return rewritten
            except Exception as exc:
                logger.warning("Query rewrite failed", extra={"data": {"error": str(exc)}})
        return f"{previous[-1]} {question}"

    def _history(self, session_id: str) -> list[dict]:
        """!
        @brief Recent messages of a conversation for prompting.
        @param session_id Conversation id.
        @return Up to 2 * history_turns messages as {"role", "content"} dicts, oldest first.
        """
        if self.history_turns <= 0:
            return []
        rows = self.chats.history(session_id, limit=self.history_turns * 2)
        return [{"role": r.role, "content": r.content} for r in rows]

    def _persist(self, session_id: str, question: str, response: dict) -> None:
        """!
        @brief Store the question and the answer (with a subset of the response as payload).
        @details Failures are logged and never fail the request.
        @param session_id Conversation id.
        @param question The user's question.
        @param response The full chat response.
        """
        try:
            self.chats.add_message(session_id, "user", question)
            payload = {
                k: response[k]
                for k in (
                    "route",
                    "strategy",
                    "citations",
                    "validation",
                    "generator",
                    "insufficient_evidence",
                    "analytics",
                    "mode",
                    "contexts",
                    "reasoning",
                    "graph_facts",
                    "analysis",
                    "coverage",
                    "quality",
                    "generation",
                    "sources",
                    "agent_trace",
                    "evidence",
                    "reranker",
                    "timings_ms",
                )
            }
            self.chats.add_message(session_id, "assistant", response["answer"], payload)
        except Exception:
            logger.exception("Failed to persist chat history")

    @staticmethod
    def _context_dict(i: int, item: RetrievedChunk) -> dict:
        """!
        @brief JSON-ready form of one context passage.
        @param i 1-based citation marker of the passage.
        @param item The passage.
        @return Passage fields with rounded scores.
        """
        c = item.chunk
        return {
            "marker": str(i),
            "chunk_id": c.chunk_id,
            "document_id": c.document_id,
            "document_name": c.document_name,
            "page_number": c.page_number,
            "section": c.section,
            "chunk_index": c.chunk_index,
            "text": c.text,
            "score": round(item.score, 4),
            "scores": {k: round(v, 4) for k, v in item.scores.items()},
            "retriever": item.retriever,
        }

    def _retrieval_payload(self, turn: PreparedTurn) -> dict:
        """!
        @brief Response fields known before generation (sent in the stream's ``start`` event).
        @param turn Prepared turn.
        @return Mode, route, strategy, contexts, graph facts, analytics, reasoning, evidence, coverage, ...
        """
        return {
            "mode": turn.options.mode,
            "route": turn.route.to_dict() if turn.route else None,
            "strategy": turn.strategy,
            "retrieval_query": turn.retrieval_query,
            "reranker": turn.reranker_status,
            "planner": turn.planner,
            "contexts": [self._context_dict(i, c) for i, c in enumerate(turn.contexts, 1)],
            "graph_facts": [f.model_dump() for f in turn.graph_facts],
            "graph_paths": turn.graph_paths,
            "analytics": [a.to_dict() for a in turn.analytics],
            "reasoning": turn.reasoning,
            "agent_trace": turn.trace,
            "evidence": turn.evidence.to_dict() if turn.evidence else None,
            "fallback_used": turn.fallback_used,
            "analysis": turn.analysis.to_dict() if turn.analysis else None,
            "coverage": turn.coverage.to_dict() if turn.coverage else None,
        }

    def _response(self, turn: PreparedTurn, answer: GeneratedAnswer, session_id: str) -> dict:
        """!
        @brief Full chat response: the retrieval payload plus answer, citations, validation and quality.
        @param turn Prepared turn.
        @param answer Generated answer.
        @param session_id Conversation id.
        @return The response dict.
        """
        payload = self._retrieval_payload(turn)
        payload.update(
            {
                "answer": answer.answer,
                "session_id": session_id,
                "generator": answer.generator,
                "notice": answer.notice,
                "insufficient_evidence": answer.insufficient_evidence,
                "citations": [c.to_dict() for c in answer.citations],
                "validation": answer.validation.to_dict() if answer.validation else None,
                "quality": self._quality(turn, answer),
                "generation": generation_info(answer.generator, answer.notice),
                "sources": self._sources(turn, answer),
                "timings_ms": turn.timings,
            }
        )
        return payload

    @staticmethod
    def _quality(turn: PreparedTurn, answer: GeneratedAnswer) -> dict:
        """!
        @brief Faithfulness (support) and completeness (coverage of the question's parts), kept separate.
        @param turn Prepared turn (analysis and coverage).
        @param answer Generated answer with its validation report.
        @return Dict with "faithfulness", "completeness", "evidence_coverage" and "citations" counts.
        """
        report = answer.validation.to_dict() if answer.validation else {}
        claims = report.get("claims", [])
        if answer.insufficient_evidence:
            completeness = {
                "calculated": False,
                "value": None,
                "addressed": [],
                "missing": [],
                "explanation": "Not calculated: no answer was given.",
            }
        elif turn.analysis is not None and turn.coverage is not None:
            completeness = answer_completeness(turn.analysis, turn.coverage, claims)
        else:
            completeness = {"calculated": False, "value": None, "addressed": [], "missing": [], "explanation": ""}
        coverage = turn.coverage
        return {
            "faithfulness": {
                "value": report.get("faithfulness"),
                "calculated": bool(report.get("faithfulness_calculated")),
                "basis": report.get("faithfulness_basis"),
                "explanation": FAITHFULNESS_EXPLANATION,
            },
            "completeness": completeness,
            "evidence_coverage": {
                "calculated": bool(coverage and coverage.checked),
                "value": coverage.ratio if coverage else None,
                "covered": coverage.covered if coverage else 0,
                "total": len(coverage.aspects) if coverage else 0,
                "missing": coverage.missing if coverage and coverage.checked else [],
            },
            "citations": {
                "claims": len(claims),
                "cited_claims": sum(1 for c in claims if c["citations"]),
                "uncited_claims": len(report.get("uncited_claims", [])),
            },
        }

    @staticmethod
    def _sources(turn: PreparedTurn, answer: GeneratedAnswer) -> list[dict]:
        """!
        @brief Context passages grouped by document.
        @param turn Prepared turn.
        @param answer Generated answer (its citations mark which passages were cited).
        @return One entry per document with its markers, cited markers and best (rerank) score.
        """
        cited = {c.chunk_id for c in answer.citations}
        by_doc: dict[str, dict] = {}
        for i, item in enumerate(turn.contexts, 1):
            c = item.chunk
            entry = by_doc.setdefault(
                c.document_id,
                {"document_name": c.document_name, "document_id": c.document_id, "markers": [], "cited_markers": []},
            )
            entry["markers"].append(i)
            if c.chunk_id in cited:
                entry["cited_markers"].append(i)
            score = item.scores.get("rerank", item.score)
            entry["best_score"] = round(max(entry.get("best_score", score), score), 4)
        return list(by_doc.values())


def _retry_query(aspect: Aspect) -> str:
    """!
    @brief A broader query for a part that had no evidence: the bare item name, or the part itself.
    @param aspect The uncovered part.
    @return The retry query.
    """
    return aspect.label if aspect.kind == "subject" else aspect.query


def _describe_analysis(analysis: QueryAnalysis) -> str:
    """!
    @brief One-line summary of the query analysis for the reasoning panel.
    @param analysis Query analysis.
    @return Answer type, compared items, dimensions, number of parts and answer structure.
    """
    text = analysis.answer_type.replace("_", "-")
    if analysis.subjects:
        text += f" of {', '.join(analysis.subjects)}"
        if analysis.dimensions_from_question:
            text += f"; dimensions: {'; '.join(analysis.dimensions)}"
    if analysis.multi_aspect:
        text += f"; {len(analysis.aspects)} parts must each be covered by evidence"
    return text + f"; answer structure: {analysis.structure}."
