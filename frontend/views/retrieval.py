"""!
@file retrieval.py
@brief Retrieval inspector: compare strategies, reranking and knowledge-graph search.
@details Runs the same retrieval components as the chat pipeline and shows every intermediate score.
@author nitya
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from api_client import ApiClient, ApiError

from views.common import document_options


def _result_frame(results: list[dict]) -> pd.DataFrame:
    """!
    @brief Flatten retrieval results into a table: rank, location, final score, per-stage scores and a text preview.
    @param results Retrieved chunks from the API.
    @return One row per chunk; the text is cut to 200 characters on one line.
    """
    rows = []
    for r in results:
        row = {
            "rank": r["rank"],
            "document": r["document_name"],
            "page": r.get("page_number"),
            "section": r.get("section"),
            "score": r["score"],
            **r["scores"],
            "text": r["text"][:200].replace("\n", " "),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _search_tab(client: ApiClient) -> None:
    """!
    @brief Run the same query with each selected strategy and show results, evidence gate and timings side by side.
    @param client API client.
    """
    query = st.text_input("Query", placeholder="Type a question to compare retrieval strategies")
    strategies = st.multiselect(
        "Strategies", ["semantic", "keyword", "hybrid", "graph"], default=["semantic", "hybrid"]
    )
    c2, c3, c4 = st.columns(3)
    top_k = c2.number_input("top-k", 1, 20, 5)
    candidate_k = c3.number_input("candidate-k (pre-rerank)", 1, 100, 20)
    use_reranker = c4.toggle("Rerank", value=True)
    try:
        docs = document_options(client.list_documents())
    except ApiError:
        docs = {}
    selected = st.multiselect("Restrict to documents", list(docs))
    if not st.button("Search", type="primary") or not query.strip():
        return
    for strategy in strategies:
        payload = {
            "query": query,
            "strategy": strategy,
            "top_k": int(top_k),
            "candidate_k": int(candidate_k),
            "use_reranker": use_reranker,
            "document_ids": [docs[s] for s in selected],
        }
        try:
            body = client.search(payload)
        except ApiError as exc:
            st.error(f"{strategy}: {exc.message}")
            continue
        evidence = body["evidence"]
        st.markdown(f"#### {strategy} - reranker {body['reranker']}, {body['candidates']} candidates")
        st.caption(
            f"Evidence gate: {'sufficient' if evidence['sufficient'] else 'INSUFFICIENT'} - "
            f"{evidence['reason']} | timings (ms): {body['timings_ms']}"
        )
        if body["results"]:
            st.dataframe(_result_frame(body["results"]), hide_index=True, use_container_width=True)
        else:
            st.info("No results.")


def _graph_tab(client: ApiClient) -> None:
    """!
    @brief Search the knowledge graph and show linked entities, paths, facts, supporting passages and the most
    connected entities.
    @param client API client.
    """
    query = st.text_input(
        "Question or entity names", placeholder="Name two concepts, e.g. how one table or metric relates to another"
    )
    c1, c2, c3 = st.columns(3)
    hops = c1.slider("Max hops", 1, 4, 2)
    max_facts = c2.slider("Max facts", 5, 50, 15)
    top_k = c3.slider("Supporting chunks", 1, 10, 5)
    if st.button("Graph search", type="primary") and query.strip():
        try:
            body = client.graph_search({"query": query, "max_hops": hops, "max_facts": max_facts, "top_k": top_k})
        except ApiError as exc:
            st.error(exc.message)
            return
        stats = body["graph_stats"]
        st.caption(
            f"Graph: {stats['nodes']} entities, {stats['edges']} edges "
            f"({stats.get('explicit_relations', '?')} explicit relations)"
        )
        if not body["entities"]:
            st.info("No known entities were found in the query.")
            return
        st.markdown("**Linked entities:** " + ", ".join(f"{e['label']} ({e['type']})" for e in body["entities"]))
        for path in body["paths"]:
            st.markdown("**Path:** " + " -> ".join(path))
        if body["facts"]:
            frame = pd.DataFrame(body["facts"])[
                ["source", "relation", "target", "hop", "weight", "on_path", "evidence"]
            ]
            st.dataframe(frame, hide_index=True, use_container_width=True)
        if body["chunks"]:
            st.markdown("**Supporting passages**")
            st.dataframe(_result_frame(body["chunks"]), hide_index=True, use_container_width=True)
    with st.expander("Most connected entities"):
        try:
            top = client.graph_entities(25)["entities"]
            if top:
                st.dataframe(pd.DataFrame(top), hide_index=True, use_container_width=True)
        except ApiError as exc:
            st.error(exc.message)


def render(client: ApiClient) -> None:
    """!
    @brief Render the Retrieval inspector page with its two tabs (search strategies, knowledge graph).
    @param client API client.
    """
    st.title("Retrieval inspector")
    st.caption("Runs the same retrieval components used by the chat pipeline and shows every intermediate score.")
    search, graph = st.tabs(["Search strategies", "Knowledge graph"])
    with search:
        _search_tab(client)
    with graph:
        _graph_tab(client)
