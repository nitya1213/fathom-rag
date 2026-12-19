"""!
@file orchestrator.py
@brief Controlled agent orchestration.
@details
Two planners produce the same output (an AgentRun with evidence + a tool trace):

* **Deterministic planner** (default) - a fixed tool plan per route. Predictable,
  zero LLM cost, easy to test.
* **LLM planner** (opt-in, requires an LLM) - a bounded JSON tool-calling loop. Every
  call is schema-validated, the number of steps is capped, repeated identical calls are
  refused, and any failure falls back to the deterministic plan.

The agent only *gathers evidence*. The final answer is always produced by the grounded
answer generator and checked by the validator.
@author nitya
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field

from app.agents.query_analysis import QueryAnalysis
from app.agents.query_router import Route, RouteDecision
from app.agents.reasoning import decompose_question
from app.agents.tools import ToolContext, ToolRegistry, ToolResult
from app.analytics.engine import AnalyticsResult
from app.core.logging import get_logger
from app.core.models import GraphFact, RetrievedChunk
from app.generation.llm_provider import LLMProvider
from app.generation.prompts import AGENT_SYSTEM_PROMPT

logger = get_logger(__name__)


@dataclass
class EvidenceStep:
    """! @brief Evidence gathered for one (sub-)question."""

    question: str
    results: list[RetrievedChunk] = field(default_factory=list)


@dataclass
class AgentRun:
    """!
    @brief Everything one agent run gathered: evidence per step, graph facts, analytics results and a tool trace.
    @par Fields
    - planner: "deterministic" or "llm".
    - trace: One entry per tool call (see ToolResult.trace()).
    - sub_questions: Sub-questions the run searched separately (empty for single-part questions).
    - errors: Failed tool calls and planner errors, as "tool: message" strings.
    """

    planner: str
    steps: list[EvidenceStep] = field(default_factory=list)
    graph_facts: list[GraphFact] = field(default_factory=list)
    analytics: list[AnalyticsResult] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    sub_questions: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    graph_entities: list[dict] = field(default_factory=list)
    graph_paths: list[list[str]] = field(default_factory=list)

    def absorb(self, result: ToolResult, question: str | None = None) -> None:
        """!
        @brief Merge one tool result into the run.
        @details Always records the trace entry. Failed calls only add an error; document search
        results become an EvidenceStep; graph and analytics outputs are appended to their lists.
        @param result The tool result.
        @param question Sub-question the call answered; defaults to the call's "query" argument.
        """
        self.trace.append(result.trace())
        if not result.ok:
            self.errors.append(f"{result.tool}: {result.summary}")
            return
        if result.evidence and result.tool == "search_documents":
            self.steps.append(EvidenceStep(question or result.arguments.get("query", ""), result.evidence))
        if result.graph_facts:
            self.graph_facts.extend(result.graph_facts)
            self.graph_entities.extend(result.data.get("entities", []))
            self.graph_paths.extend(result.data.get("paths", []))
        if result.analytics is not None:
            self.analytics.append(result.analytics)


class AgentOrchestrator:
    """! @brief Runs the tool plan for a routed question and returns the evidence plus a trace; entry point ``run``."""

    def __init__(
        self,
        tools: ToolRegistry,
        llm: LLMProvider | None = None,
        max_steps: int = 4,
        is_analytics: Callable[[str], bool] = lambda _: False,
    ) -> None:
        """!
        @brief Create the orchestrator.
        @param tools Registry of callable tools.
        @param llm Optional LLM, used by the LLM planner and for question decomposition.
        @param max_steps Maximum number of tool calls per run.
        @param is_analytics Predicate telling whether a (sub-)question is a dataset calculation.
        """
        self.tools = tools
        self.llm = llm
        self.max_steps = max_steps
        self.is_analytics = is_analytics

    def run(
        self,
        question: str,
        decision: RouteDecision,
        context: ToolContext,
        use_llm_planner: bool = False,
        analysis: QueryAnalysis | None = None,
    ) -> AgentRun:
        """!
        @brief Gather evidence for a routed question.
        @details Tries the LLM planner when requested and available; falls back to the deterministic
        plan if it fails or gathers no evidence.
        @param question The user's question.
        @param decision Router decision (route and reason).
        @param context Shared tool settings (filters, reranker, top_k, candidate_k).
        @param use_llm_planner Try the LLM planner first.
        @param analysis Optional pre-computed query analysis, reused for multi-document splitting.
        @return The agent run with evidence and trace.
        """
        if use_llm_planner and self.llm is not None:
            try:
                run = self._llm_plan(question, decision, context)
                if run.steps or run.analytics:
                    return run
                logger.info("LLM planner gathered no evidence; using deterministic plan")
            except Exception as exc:
                logger.warning("LLM planner failed; using deterministic plan", extra={"data": {"error": str(exc)}})
        return self._deterministic_plan(question, decision, context, analysis)

    # ------------------------------------------------------ deterministic
    def _deterministic_plan(
        self, question: str, decision: RouteDecision, ctx: ToolContext, analysis: QueryAnalysis | None = None
    ) -> AgentRun:
        """!
        @brief Fixed tool plan per route.
        @details analytics -> run_analytics; analytics+documents -> analytics on the numerical part and
        document search on the rest; graph -> graph search + graph-strategy document search;
        multi-document -> whole-question search, one search per sub-question, then compare_passages on
        the top passages; semantic/keyword/hybrid -> one document search with that strategy.
        @param question The user's question.
        @param decision Router decision.
        @param ctx Shared tool settings.
        @param analysis Optional query analysis; its sub-questions are reused when multi-aspect.
        @return The agent run (planner "deterministic").
        """
        run = AgentRun(planner="deterministic")
        route = decision.route
        calls: list[tuple[str, dict, str | None]] = []
        if route is Route.ANALYTICS:
            calls.append(("run_analytics", {"question": question}, None))
        elif route is Route.ANALYTICS_AND_DOCUMENTS:
            # Send the numerical clause to the analytics engine and the rest to document search.
            parts = decompose_question(question, None)
            data_parts = [p for p in parts if self.is_analytics(p)] or [question]
            doc_parts = [p for p in parts if p not in data_parts] or [question]
            run.sub_questions = parts if len(parts) > 1 else []
            calls.append(("run_analytics", {"question": data_parts[0]}, None))
            doc_query = " ".join(doc_parts)
            calls.append(("search_documents", {"query": doc_query, "strategy": "hybrid"}, doc_query))
        elif route is Route.GRAPH:
            calls.append(("search_knowledge_graph", {"query": question}, None))
            calls.append(("search_documents", {"query": question, "strategy": "graph"}, question))
        elif route is Route.MULTI_DOCUMENT:
            if analysis is not None and analysis.multi_aspect:
                run.sub_questions = analysis.sub_questions[: max(1, self.max_steps - 1)]
            else:
                run.sub_questions = decompose_question(question, self.llm, max_parts=max(1, self.max_steps - 1))
            per_part = max(3, (ctx.top_k or 5) // max(1, len(run.sub_questions)) + 1)
            # The whole question first: passages that discuss the items together ("the practical
            # difference is ...") rank highest for it; then one search per item or part.
            calls.append(
                ("search_documents", {"query": question, "strategy": "hybrid", "top_k": ctx.top_k or 5}, question)
            )
            for sub in run.sub_questions:
                calls.append(("search_documents", {"query": sub, "strategy": "hybrid", "top_k": per_part}, sub))
        elif route in (Route.SEMANTIC, Route.KEYWORD, Route.HYBRID):
            calls.append(("search_documents", {"query": question, "strategy": route.value}, question))

        # Sub-questions use their own (smaller) top_k so every part gets evidence.
        part_ctx = ToolContext(ctx.search_filter, ctx.use_reranker, None, ctx.candidate_k)
        for name, args, sub in calls[: self.max_steps]:
            use_part_ctx = route is Route.MULTI_DOCUMENT and name == "search_documents"
            run.absorb(self.tools.execute(name, args, part_ctx if use_part_ctx else ctx), sub)

        if route is Route.MULTI_DOCUMENT and len(run.steps) >= 2 and len(run.trace) < self.max_steps:
            top_ids = list(dict.fromkeys(step.results[0].chunk_id for step in run.steps if step.results))
            if len(top_ids) >= 2:
                run.absorb(self.tools.execute("compare_passages", {"chunk_ids": top_ids[:6]}, ctx))
        return run

    # ---------------------------------------------------------------- LLM
    def _llm_plan(self, question: str, decision: RouteDecision, ctx: ToolContext) -> AgentRun:
        """!
        @brief Bounded JSON tool-calling loop driven by the LLM.
        @details At most max_steps iterations; stops on "finish", after two planner failures (errors
        or unknown actions), or on a repeated identical call (loop guard). Each tool observation is fed
        back as a user message.
        @param question The user's question.
        @param decision Router decision, passed to the LLM as a hint.
        @param ctx Shared tool settings.
        @return The agent run (planner "llm"); may contain no evidence.
        """
        run = AgentRun(planner="llm")
        messages = [
            {
                "role": "system",
                "content": AGENT_SYSTEM_PROMPT.format(tools=self.tools.describe(), max_steps=self.max_steps),
            },
            {"role": "user", "content": f"Question: {question}\nRouter hint: {decision.route.value}"},
        ]
        seen_calls: set[str] = set()
        failures = 0
        for _ in range(self.max_steps):
            try:
                action = self.llm.generate_json(messages, temperature=0.0, max_tokens=300)
            except Exception as exc:
                failures += 1
                run.errors.append(f"planner: {exc}")
                if failures >= 2:
                    break
                continue
            if action.get("action") == "finish":
                break
            if action.get("action") != "call_tool":
                failures += 1
                run.errors.append(f"planner returned unknown action {action.get('action')!r}")
                if failures >= 2:
                    break
                continue
            name, args = str(action.get("tool", "")), action.get("arguments") or {}
            signature = f"{name}:{json.dumps(args, sort_keys=True)}"
            if signature in seen_calls:
                run.errors.append(f"Refused repeated call to {name}.")
                break  # loop guard
            seen_calls.add(signature)
            result = self.tools.execute(name, args if isinstance(args, dict) else {}, ctx)
            run.absorb(result, args.get("query") if isinstance(args, dict) else None)
            observation = result.summary
            if result.evidence:
                observation += " Top passages: " + "; ".join(
                    f"{r.chunk.document_name} ({r.chunk.section or 'n/a'})" for r in result.evidence[:3]
                )
            messages.append({"role": "assistant", "content": json.dumps(action)})
            messages.append({"role": "user", "content": f"Observation: {observation}"})
        return run
