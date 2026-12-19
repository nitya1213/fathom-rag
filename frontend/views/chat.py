"""!
@file chat.py
@brief Chat page: grounded Q&A with citations, retrieval details and conversation history.
@author nitya
"""

from __future__ import annotations

import contextlib
import uuid

import pandas as pd
import streamlit as st
from api_client import ApiClient, ApiError

from views.common import ROUTE_LABELS, document_options, render_analytics_result, render_contexts

## Evaluation question categories used to pick one example question each.
EXAMPLE_CATEGORIES = ["factual", "multi_document", "comparison", "multi_hop", "summarization", "unanswerable"]


def _examples(client: ApiClient) -> list[str]:
    """!
    @brief Example questions: one labelled question per category plus a dataset question, all fetched from the API.
    @details Cached in the session state, so the API is only asked once per session. Failures leave the
    affected examples out.
    @param client API client.
    @return The example questions.
    """
    if "chat_examples" not in st.session_state:
        examples: list[str] = []
        try:
            questions = client.evaluation_questions()
            for category in EXAMPLE_CATEGORIES:
                match = next((q for q in questions if q["category"] == category), None)
                if match:
                    examples.append(match["question"])
        except ApiError:
            pass
        with contextlib.suppress(ApiError):
            examples[1:1] = client.analytics_examples(limit=2)[1:2]
        st.session_state.chat_examples = examples
    return st.session_state.chat_examples


def _settings(client: ApiClient) -> dict:
    """!
    @brief Render the chat settings in the sidebar and collect them as request options.
    @details Strategy and the LLM planner are only offered for the V2 pipeline; reranking is always off for V1.
    @param client API client (used to list documents for the document filter).
    @return Chat request options; keys starting with "_" (e.g. "_streaming") are UI-only and not sent.
    """
    st.sidebar.subheader("Chat settings")
    mode = st.sidebar.radio(
        "Pipeline", ["v2", "v1"], horizontal=True, format_func=lambda m: "V2 advanced" if m == "v2" else "V1 basic RAG"
    )
    strategy = "semantic"
    use_agent = False
    if mode == "v2":
        strategy = st.sidebar.selectbox(
            "Retrieval strategy",
            ["auto", "hybrid", "semantic", "keyword", "graph"],
            help="'auto' lets the query router choose per question.",
        )
        use_agent = st.sidebar.toggle(
            "LLM tool-calling planner",
            value=False,
            help="Requires an LLM; otherwise the deterministic planner is used.",
        )
    use_reranker = st.sidebar.toggle("Cross-encoder reranking", value=True, disabled=mode == "v1")
    top_k = st.sidebar.slider("Passages (top-k)", 1, 10, 5)
    streaming = st.sidebar.toggle("Stream answer", value=True)
    try:
        docs = document_options(client.list_documents())
    except ApiError:
        docs = {}
    selected = st.sidebar.multiselect("Restrict to documents", list(docs))
    return {
        "mode": mode,
        "strategy": strategy,
        "top_k": top_k,
        "use_reranker": use_reranker and mode == "v2",
        "use_agent": use_agent,
        "document_ids": [docs[s] for s in selected],
        "_streaming": streaming,
    }


def _session(client: ApiClient) -> str:
    """!
    @brief Get the conversation id, creating one on first use, and load its stored history once.
    @param client API client.
    @return The session id.
    """
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"ui-{uuid.uuid4().hex[:10]}"
        st.session_state.messages = []
    session_id = st.session_state.session_id
    if st.session_state.get("_loaded_session") != session_id:
        try:
            st.session_state.messages = [
                {"role": m["role"], "content": m["content"], "response": m.get("payload") or {}}
                for m in client.history(session_id)
            ]
        except ApiError:
            st.session_state.messages = []
        st.session_state._loaded_session = session_id
    return session_id


def _score_color(value: float) -> str:
    """!
    @brief Badge colour for a 0..1 score.
    @param value The score.
    @return "green" for >= 0.99, "orange" for >= 0.5, otherwise "red".
    """
    return "green" if value >= 0.99 else "orange" if value >= 0.5 else "red"


def _quality_badges(response: dict) -> list[str]:
    """!
    @brief Build the faithfulness, completeness and insufficient-evidence badges for an answer.
    @param response Chat response.
    @return Streamlit markdown badge strings.
    """
    quality = response.get("quality") or {}
    validation = response.get("validation") or {}
    badges = []
    faith = quality.get("faithfulness") or {}
    if faith.get("calculated") and faith.get("value") is not None:
        checked, supported = validation.get("checked_claims"), validation.get("supported_claims")
        counts = f" ({supported}/{checked} claims)" if checked else ""
        badges.append(f":{_score_color(faith['value'])}-background[faithfulness {faith['value']:.0%}{counts}]")
    elif validation:
        badges.append(":gray-background[faithfulness: not calculated]")
    completeness = quality.get("completeness") or {}
    if completeness.get("calculated") and completeness.get("value") is not None:
        value = completeness["value"]
        badges.append(f":{_score_color(value)}-background[completeness {value:.0%}]")
    if response.get("insufficient_evidence"):
        badges.append(":orange-background[insufficient evidence]")
    return badges


def _render_quality(response: dict) -> None:
    """!
    @brief Explain what each quality score measures and how it was obtained (never a bare 100%).
    @param response Chat response.
    """
    quality = response.get("quality") or {}
    if not quality:
        return
    faith, completeness = quality.get("faithfulness") or {}, quality.get("completeness") or {}
    coverage = quality.get("evidence_coverage") or {}
    with st.expander("What the quality scores mean"):
        if faith.get("calculated"):
            st.markdown(f"**Faithfulness: {faith['value']:.0%}** - {faith.get('basis')}.")
        else:
            st.markdown(f"**Faithfulness: not calculated** - {faith.get('basis') or 'no checkable claims'}.")
        st.caption(faith.get("explanation", ""))
        if completeness.get("calculated"):
            line = f"**Completeness: {completeness['value']:.0%}**"
            if completeness.get("addressed"):
                line += f" - addressed: {', '.join(completeness['addressed'])}"
            if completeness.get("missing"):
                line += f"; not addressed: {', '.join(completeness['missing'])}"
            st.markdown(line + ".")
        else:
            st.markdown("**Completeness: not calculated**")
        st.caption(completeness.get("explanation", ""))
        if coverage.get("calculated"):
            st.markdown(
                f"**Evidence coverage:** {coverage['covered']} of {coverage['total']} question parts have a "
                "relevant retrieved passage (checked before the answer is written)."
            )


def _render_generation_mode(response: dict) -> None:
    """!
    @brief Show the limitations of extractive (no-LLM) answers, or the response notice for other modes.
    @param response Chat response.
    """
    generation = response.get("generation") or {}
    if generation.get("mode") != "extractive":
        if response.get("notice"):
            st.caption(response["notice"])
        return
    with st.expander(f"{generation['label']} - limitations"):
        st.markdown(generation.get("description", ""))
        for item in generation.get("limitations") or []:
            st.markdown(f"- {item}")
        if generation.get("notice"):
            st.caption(generation["notice"])


def _render_citations(response: dict, key: str) -> None:
    """!
    @brief Show the citations with the claims they support, and the claim-level validation table.
    @param response Chat response.
    @param key Unique suffix for widget keys.
    """
    citations = response.get("citations") or []
    if not citations:
        return
    with st.expander(f"Citations ({len(citations)})"):
        for c in citations:
            where = c["document_name"] + (f", page {c['page_number']}" if c.get("page_number") else "")
            if c.get("section"):
                where += f" - {c['section']}"
            st.markdown(f"**[{c['marker']}] {where}**")
            st.caption(c["excerpt"])
            for claim in c.get("claims") or []:
                st.markdown(f"&nbsp;&nbsp;supports: _{claim}_")
    claims = (response.get("validation") or {}).get("claims") or []
    if claims:
        with st.expander(f"Claim-level check ({len(claims)} claims)"):
            rows = [
                {
                    "claim": c["claim"],
                    "section": c.get("section") or "",
                    "cites": ", ".join(f"[{m}]" for m in c["citations"]) or "none",
                    "supported": "yes" if c["supported"] else "no",
                    "support": round(c["support"], 2),
                }
                for c in claims
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, key=f"claims-{key}")


def _tool_input(arguments: dict) -> str:
    """!
    @brief Short, readable summary of a tool call's arguments for the tool-call table.
    @param arguments Tool call arguments.
    @return The query or question if present, the passage count for chunk ids, otherwise "k=v" pairs
            cut to 120 characters.
    """
    if "query" in arguments:
        return str(arguments["query"])
    if "question" in arguments:
        return str(arguments["question"])
    if "chunk_ids" in arguments:
        return f"{len(arguments['chunk_ids'])} passages"
    return ", ".join(f"{k}={v}" for k, v in arguments.items())[:120]


def _render_process(response: dict, key: str) -> None:
    """!
    @brief Show how the answer was produced: observable pipeline decisions and tool results.
    @details Covers query analysis, route, retrieval settings, evidence check, coverage of the question's
    parts, sources, tool calls, pipeline steps and timings. No model chain-of-thought is shown.
    @param response Chat response.
    @param key Unique suffix for widget keys.
    """
    route = response.get("route") or {}
    analysis = response.get("analysis") or {}
    coverage = response.get("coverage") or {}
    with st.expander("How this answer was produced"):
        if analysis:
            parts = ", ".join(a["label"] for a in analysis.get("aspects") or [])
            st.markdown(
                f"**Query analysis:** {analysis['answer_type'].replace('_', ' ')} question, answer structure "
                f"`{analysis['structure']}`" + (f"; parts: {parts}" if parts else "") + "."
            )
            if analysis.get("subjects") and analysis.get("dimensions"):
                source = "from the question" if analysis.get("dimensions_from_question") else "default"
                st.caption(f"Comparison dimensions ({source}): {'; '.join(analysis['dimensions'])}")
            if analysis.get("premise"):
                st.caption(f"Scenario: {analysis['premise']}")
        if route:
            st.markdown(
                f"**Route:** {ROUTE_LABELS.get(route.get('route'), route.get('route'))} "
                f"({route.get('method', 'rules')}, confidence {route.get('confidence', 0):.2f}) - "
                f"{'; '.join(route.get('reasons') or [])}"
            )
        details = []
        if response.get("strategy"):
            details.append(f"strategy **{response['strategy']}**")
        if response.get("reranker"):
            details.append(f"cross-encoder reranking **{response['reranker']}**")
        if response.get("planner"):
            details.append(f"planner **{response['planner']}**")
        if response.get("generator"):
            details.append(f"generator **{response['generator']}**")
        if details:
            st.markdown("**Retrieval:** " + ", ".join(details) + ".")
        evidence = response.get("evidence") or {}
        if evidence:
            verdict = "sufficient" if evidence.get("sufficient") else "insufficient"
            st.markdown(f"**Evidence check:** {verdict} - {evidence.get('reason', '')}")

        if coverage.get("aspects"):
            st.markdown("**Coverage of the question's parts**")
            rows = [
                {
                    "part": a["label"],
                    "covered": "yes" if a["covered"] else "no",
                    "passages": ", ".join(f"[{m}]" for m in a["markers"]) or "-",
                    "sources": ", ".join(a["sources"]) or "-",
                    "best score": a["best_score"],
                    "additional retrieval": "yes" if a["additional_retrieval"] else "no",
                }
                for a in coverage["aspects"]
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, key=f"cov-{key}")
        if response.get("sources"):
            st.markdown("**Sources**")
            rows = [
                {
                    "document": s["document_name"],
                    "passages": ", ".join(f"[{m}]" for m in s["markers"]),
                    "cited": ", ".join(f"[{m}]" for m in s["cited_markers"]) or "not cited",
                    "best score": s.get("best_score"),
                }
                for s in response["sources"]
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, key=f"src-{key}")
        trace = response.get("agent_trace") or []
        if trace:
            st.markdown("**Tool calls**")
            rows = [
                {
                    "tool": t["tool"],
                    "input": _tool_input(t.get("arguments") or {}),
                    "result": t.get("summary") or t.get("error") or "",
                    "ok": "yes" if t.get("ok", True) else "no",
                    "ms": t.get("duration_ms"),
                }
                for t in trace
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, key=f"tools-{key}")
        steps = [s for s in response.get("reasoning") or [] if not s["step"].startswith("Tool:")]
        if steps:
            st.markdown("**Pipeline steps**")
            for step in steps:
                st.markdown(f"- **{step['step']}**: {step['detail']}")
        if response.get("timings_ms"):
            st.caption("Timings (ms): " + ", ".join(f"{k} {v}" for k, v in response["timings_ms"].items()))


def _render_details(response: dict, key: str) -> None:
    """!
    @brief Show everything below an assistant answer: badges, warnings, quality, citations, analytics,
    passages, graph facts and the process view.
    @param response Chat response; nothing is shown when it is empty.
    @param key Unique suffix for widget keys.
    """
    if not response:
        return
    route = (response.get("route") or {}).get("route")
    badges = []
    if route:
        badges.append(f":blue-background[{ROUTE_LABELS.get(route, route)}]")
    generation = response.get("generation") or {}
    if generation.get("mode") == "extractive":
        badges.append(":orange-background[extractive mode - no LLM]")
    elif generation.get("label"):
        badges.append(f":gray-background[{generation['label']}]")
    elif response.get("generator"):
        badges.append(f":gray-background[generator: {response['generator']}]")
    badges.extend(_quality_badges(response))
    if badges:
        st.markdown(" ".join(badges))
    _render_generation_mode(response)
    validation = response.get("validation") or {}
    for warning in validation.get("warnings") or []:
        st.caption(f"Validator: {warning}")
    missing = (response.get("coverage") or {}).get("missing") or []
    if missing and not response.get("insufficient_evidence"):
        st.caption("Not covered by the retrieved sources: " + "; ".join(missing))

    _render_quality(response)
    _render_citations(response, key)
    for i, result in enumerate(response.get("analytics") or [], 1):
        with st.expander(f"[A{i}] Analytics result ({result['operation']})", expanded=True):
            render_analytics_result(result, f"{key}-a{i}")
    if response.get("contexts"):
        with st.expander(f"Retrieved passages ({len(response['contexts'])})"):
            render_contexts(response["contexts"])
    if response.get("graph_facts"):
        with st.expander(f"Knowledge-graph facts ({len(response['graph_facts'])})"):
            for path in response.get("graph_paths") or []:
                st.markdown("Path: " + " -> ".join(path))
            facts = pd.DataFrame(response["graph_facts"])[["source", "relation", "target", "hop", "weight"]]
            st.dataframe(facts, hide_index=True, use_container_width=True, key=f"gf-{key}")
    _render_process(response, key)


def _ask(client: ApiClient, question: str, session_id: str, options: dict) -> dict:
    """!
    @brief Send the question and show the answer, streamed token by token or all at once.
    @details When streaming, the final verified answer is shown again if the validator changed the
    streamed draft.
    @param client API client.
    @param question The user's question.
    @param session_id Conversation id.
    @param options Options from _settings(); keys starting with an underscore are UI-only and not sent.
    @return The final chat response (empty dict if the stream ended without an "end" event).
    @throws ApiError If the request fails or the stream reports an error.
    """
    payload = {k: v for k, v in options.items() if not k.startswith("_")}
    payload.update(question=question, session_id=session_id)
    if not options["_streaming"]:
        with st.spinner("Retrieving evidence and generating the answer..."):
            response = client.chat(payload)
        st.markdown(response["answer"])
        return response

    final: dict = {}
    status = st.empty()
    status.caption("Retrieving evidence...")

    def tokens():
        """!
        @brief Yield answer tokens from the stream; update the status line and store the final response.
        @return Generator of token strings.
        @throws ApiError If the stream sends an "error" event.
        """
        for event in client.stream_chat(payload):
            if event["type"] == "start":
                route = (event.get("route") or {}).get("route")
                status.caption(f"Route: {ROUTE_LABELS.get(route, route or 'n/a')} - generating...")
            elif event["type"] == "token":
                yield event["content"]
            elif event["type"] == "end":
                final.update(event)
            elif event["type"] == "error":
                raise ApiError(event.get("message", "Streaming failed"), code=event.get("error"))

    streamed = st.write_stream(tokens())
    status.empty()
    if final and final.get("answer") and final["answer"].strip() != str(streamed).strip():
        # The validator may replace or annotate the streamed draft; show the final verified answer.
        st.info("Final verified answer:\n\n" + final["answer"])
    return final


def render(client: ApiClient) -> None:
    """!
    @brief Render the Chat page: settings, session controls, example questions, history and the new turn.
    @param client API client.
    """
    st.title("Chat")
    options = _settings(client)
    session_id = _session(client)
    col1, col2 = st.columns([4, 1])
    col1.caption(f"Session `{session_id}` - answers cite numbered passages [n] and analytics results [An].")
    if col2.button("Clear conversation", use_container_width=True):
        try:
            client.clear_history(session_id)
        except ApiError as exc:
            st.error(exc.message)
        st.session_state.session_id = f"ui-{uuid.uuid4().hex[:10]}"
        st.rerun()

    question = st.chat_input("Ask about the knowledge base documents or the structured dataset...")
    question = question or st.session_state.pop("pending_question", None)

    examples = _examples(client)
    if not st.session_state.messages and not question and examples:
        st.markdown("**Try one of these questions:**")
        cols = st.columns(2)
        for i, example in enumerate(examples):
            if cols[i % 2].button(example, key=f"ex-{i}", use_container_width=True):
                st.session_state.pending_question = example
                st.rerun()

    for i, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_details(message.get("response") or {}, f"h{i}")

    if not question:
        return
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            response = _ask(client, question, session_id, options)
        except ApiError as exc:
            st.error(exc.message)
            st.session_state.messages.pop()
            return
        _render_details(response, f"n{len(st.session_state.messages)}")
    st.session_state.messages.append({"role": "assistant", "content": response.get("answer", ""), "response": response})
