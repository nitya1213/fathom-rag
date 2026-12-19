"""!
@file common.py
@brief Shared rendering helpers used by several pages.
@author nitya
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

## Retrieval route id -> label shown in the UI.
ROUTE_LABELS = {
    "semantic": "Semantic search",
    "keyword": "Keyword (BM25)",
    "hybrid": "Hybrid (BM25 + vector)",
    "multi_document": "Multi-document reasoning",
    "graph": "Knowledge graph",
    "analytics": "Structured analytics",
    "analytics_and_documents": "Analytics + documents",
    "unsupported": "Out of scope",
}


def document_options(documents: list[dict]) -> dict[str, str]:
    """!
    @brief Build select-box options for indexed documents.
    @param documents Documents as returned by the API.
    @return "name (short id)" label -> document id, for documents with status "indexed" only.
    """
    return {f"{d['name']} ({d['document_id'][:12]})": d["document_id"] for d in documents if d["status"] == "indexed"}


def render_chart(result: dict) -> None:
    """!
    @brief Draw the line or bar chart suggested by an analytics result.
    @details Does nothing when the result has no chart or table, or when the chart's x / y columns
    are missing from the table.
    @param result Analytics result with optional "chart" (type, x, y) and "table" entries.
    """
    chart, table = result.get("chart"), result.get("table") or []
    if not chart or not table:
        return
    frame = pd.DataFrame(table)
    if chart["x"] not in frame or chart["y"] not in frame:
        return
    frame = frame.set_index(chart["x"])[[chart["y"]]]
    if chart["type"] == "line":
        st.line_chart(frame)
    else:
        st.bar_chart(frame)


def render_analytics_result(result: dict, key: str) -> None:
    """!
    @brief Show an analytics result: summary, calculation, filters, result table and chart.
    @param result Analytics result from the API.
    @param key Unique suffix for the table widget key, so several results can be shown on one page.
    """
    st.markdown(f"**{result['summary']}**")
    st.caption(f"Calculation: {result['calculation']} - rows used: {result['rows_used']}")
    if result.get("filters"):
        st.caption("Filters: " + ", ".join(f"{k}={v}" for k, v in result["filters"].items()))
    if result.get("table"):
        st.dataframe(pd.DataFrame(result["table"]), hide_index=True, use_container_width=True, key=f"tbl-{key}")
    render_chart(result)


def render_contexts(contexts: list[dict]) -> None:
    """!
    @brief Show retrieved context chunks with citation marker, location (document, page, section) and scores.
    @param contexts Context chunks as returned by the chat or retrieval API.
    """
    for ctx in contexts:
        location = ctx["document_name"]
        if ctx.get("page_number"):
            location += f", page {ctx['page_number']}"
        if ctx.get("section"):
            location += f" - {ctx['section']}"
        scores = ", ".join(f"{k}={v}" for k, v in (ctx.get("scores") or {}).items())
        st.markdown(f"**[{ctx['marker']}] {location}**")
        st.caption(scores)
        st.text(ctx["text"])
