"""!
@file test_agent_tools.py
@brief Controlled tool layer: schema validation, failure isolation, filters and planner limits.
@author nitya
"""

from __future__ import annotations

import itertools
import json

import pandas as pd
from pydantic import BaseModel

from app.agents.query_router import Route, RouteDecision
from app.agents.tools import Tool, ToolContext, ToolRegistry, ToolResult
from app.api.dependencies import AppContainer
from app.retrieval.vector_store import SearchFilter


def test_registry_exposes_only_whitelisted_tools_with_schemas(loaded_container: AppContainer):
    """! @brief The registry exposes exactly the six whitelisted tools, each with an object JSON schema."""
    names = set(loaded_container.tools.names)
    assert names == {
        "search_documents",
        "search_knowledge_graph",
        "get_document_metadata",
        "compare_passages",
        "run_analytics",
        "get_dataset_info",
    }
    for spec in loaded_container.tools.specs():
        assert spec["parameters"]["type"] == "object"


def test_unknown_tool_and_invalid_arguments_are_rejected(loaded_container: AppContainer):
    """! @brief Unknown tools and invalid arguments return failed results that name the bad fields."""
    tools = loaded_container.tools
    unknown = tools.execute("run_shell", {"command": "ls"})
    assert not unknown.ok and "Unknown tool" in unknown.summary

    invalid = tools.execute("search_documents", {"query": "x", "top_k": 99, "strategy": "sql"})
    assert not invalid.ok and invalid.summary.startswith("Invalid arguments")
    for field_name in ("query", "top_k", "strategy"):
        assert field_name in invalid.summary


def test_tool_exceptions_become_failed_results():
    """! @brief An exception inside a tool is caught and returned as a failed result."""

    class NoArgs(BaseModel):
        pass

    def broken(_: BaseModel, __: ToolContext) -> ToolResult:
        """! @brief Tool handler that always raises."""
        raise RuntimeError("boom")

    registry = ToolRegistry()
    registry.register(Tool("broken", "always fails", NoArgs, broken))
    result = registry.execute("broken", {})
    assert not result.ok and "RuntimeError" in result.summary


def test_search_tool_respects_request_filter(loaded_container: AppContainer):
    """! @brief search_documents only returns chunks allowed by the request's document filter."""
    doc = next(d for d in loaded_container.documents.list_documents() if d.name == "business_kpi_handbook.md")
    ctx = ToolContext(search_filter=SearchFilter(document_ids=[doc.document_id]))
    result = loaded_container.tools.execute("search_documents", {"query": "service level agreement uptime"}, ctx)
    assert result.ok and result.evidence
    assert {r.chunk.document_id for r in result.evidence} == {doc.document_id}


def test_structured_analytics_tool_matches_pandas(loaded_container: AppContainer):
    """! @brief run_analytics matches a direct pandas computation and rejects unknown metrics."""
    query = {"operation": "aggregate", "metric": "profit", "aggregation": "sum", "filters": {"channel": ["Online"]}}
    result = loaded_container.tools.execute("run_analytics", {"query": query})
    assert result.ok and result.analytics is not None
    df = pd.read_csv(loaded_container.settings.resolve(loaded_container.settings.analytics_dataset_path))
    online = df[df["channel"] == "Online"]
    assert abs(result.analytics.value - (online["revenue"] - online["cost"]).sum()) < 0.01
    bad = loaded_container.tools.execute("run_analytics", {"query": {"operation": "aggregate", "metric": "salary"}})
    assert not bad.ok


def test_llm_planner_is_capped_at_max_steps(loaded_container: AppContainer, mock_llm):
    """! @brief An LLM planner that never finishes is stopped after max_steps tool calls."""
    counter = itertools.count()

    def responder(messages):
        """! @brief Planner reply that always requests a new, distinct search."""
        if "Available tools" in messages[0]["content"]:
            query = f"change approval policy detail {next(counter)}"
            return json.dumps({"action": "call_tool", "tool": "search_documents", "arguments": {"query": query}})
        return "unused"

    mock_llm.responder = responder
    orchestrator = loaded_container.orchestrator
    run = orchestrator.run("change approval", RouteDecision(Route.HYBRID, 0.9), ToolContext(), use_llm_planner=True)
    assert run.planner == "llm"
    assert len(run.trace) == orchestrator.max_steps


def test_llm_planner_refuses_repeated_calls(loaded_container: AppContainer, mock_llm):
    """! @brief An identical repeated tool call is refused and recorded as an error."""
    action = {"action": "call_tool", "tool": "search_documents", "arguments": {"query": "change approval"}}
    mock_llm.responder = lambda messages: json.dumps(action)
    run = loaded_container.orchestrator.run(
        "change approval", RouteDecision(Route.HYBRID, 0.9), ToolContext(), use_llm_planner=True
    )
    assert len(run.trace) == 1
    assert any("Refused repeated call" in e for e in run.errors)
