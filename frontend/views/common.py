"""Shared rendering helpers."""

from __future__ import annotations

import pandas as pd
import streamlit as st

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
    return {f"{d['name']} ({d['document_id'][:12]})": d["document_id"] for d in documents if d["status"] == "indexed"}


def render_chart(result: dict) -> None:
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
    st.markdown(f"**{result['summary']}**")
    st.caption(f"Calculation: {result['calculation']} - rows used: {result['rows_used']}")
    if result.get("filters"):
        st.caption("Filters: " + ", ".join(f"{k}={v}" for k, v in result["filters"].items()))
    if result.get("table"):
        st.dataframe(pd.DataFrame(result["table"]), hide_index=True, use_container_width=True, key=f"tbl-{key}")
    render_chart(result)


def render_contexts(contexts: list[dict]) -> None:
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
