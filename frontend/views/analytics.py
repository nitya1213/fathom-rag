"""!
@file analytics.py
@brief Analytics page: deterministic pandas analytics over the configured structured dataset.
@details
Every option on this page (measures, dimensions, filter values, time grains, examples) comes from
the dataset schema returned by the API, so the page works unchanged for any CSV + schema file.
@author nitya
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st
from api_client import ApiClient, ApiError

from views.common import render_analytics_result

## Structured query operations offered in the builder.
OPERATIONS = ["aggregate", "rank", "share", "trend", "compare_periods", "count_distinct", "describe"]
## Operations that need a measure; the builder only sends "metric" for these.
NEEDS_METRIC = {"aggregate", "rank", "share", "trend", "compare_periods"}


def _builder(client: ApiClient, info: dict) -> None:
    """!
    @brief Render the structured query form and run the query it describes.
    @details Turns the form values into a structured query (operation, metric, grouping, per-period,
    filters, date range, compared periods) and shows the result. "(none)" choices are left out.
    @param client API client.
    @param info Dataset info (measures, dimensions, time grains, date range) from the API.
    """
    measures = {m["label"]: m["name"] for m in info["measures"]}
    dimensions = {d["label"]: d["name"] for d in info["dimensions"]}
    grains = info.get("time_grains") or []
    span = [date.fromisoformat(d) for d in info["date_range"]] if info.get("date_range") else None
    with st.form("builder"):
        c1, c2, c3 = st.columns(3)
        operation = c1.selectbox("Operation", OPERATIONS)
        metric = c2.selectbox("Measure", list(measures))
        aggregation = c3.selectbox("Aggregation", ["sum", "mean", "median", "max", "min"])
        c4, c5, c6 = st.columns(3)
        group_by = c4.selectbox("Group by", ["(none)", *dimensions, *grains])
        per_period = c5.selectbox("Per period (sum per period, then aggregate)", ["(none)", *grains])
        count_of = c6.selectbox("Count distinct", list(dimensions) or ["(none)"])
        filters: dict[str, list[str]] = {}
        filter_cols = st.columns(max(1, min(len(info["dimensions"]), 4)))
        for i, dim in enumerate(info["dimensions"]):
            chosen = filter_cols[i % len(filter_cols)].multiselect(f"Filter: {dim['label']}", dim["values"])
            if chosen:
                filters[dim["name"]] = chosen
        period = None
        compare: list = []
        if span:
            period = st.date_input("Date range", value=tuple(span), min_value=span[0], max_value=span[1])
            p1, p2 = st.columns(2)
            first = p1.date_input(
                "Compare: first period", value=(span[0], span[0]), min_value=span[0], max_value=span[1]
            )
            second = p2.date_input(
                "Compare: second period", value=(span[1], span[1]), min_value=span[0], max_value=span[1]
            )
            compare = [first, second]
        run = st.form_submit_button("Run structured query")
    if not run:
        return
    query: dict = {"operation": operation, "aggregation": aggregation, "filters": filters}
    if operation in NEEDS_METRIC:
        query["metric"] = measures[metric]
    if group_by != "(none)":
        query["group_by"] = dimensions.get(group_by, group_by)
    if per_period != "(none)":
        query["per_period"] = per_period
    if operation == "count_distinct" and dimensions:
        query["count_of"] = dimensions[count_of]
    if isinstance(period, tuple) and len(period) == 2:
        query["start_date"], query["end_date"] = period[0].isoformat(), period[1].isoformat()
    if operation == "compare_periods":
        query["periods"] = [
            {"label": f"{p[0]} to {p[-1]}", "start": p[0].isoformat(), "end": p[-1].isoformat()}
            for p in compare
            if isinstance(p, tuple) and p
        ]
    try:
        render_analytics_result(client.analytics_query(query=query), "builder")
    except ApiError as exc:
        st.error(exc.message)


def render(client: ApiClient) -> None:
    """!
    @brief Render the Analytics page: dataset summary, natural-language questions, query builder, preview.
    @param client API client.
    """
    st.title("Analytics")
    try:
        data = client.dataset(rows=25)
    except ApiError as exc:
        st.error(f"Dataset unavailable: {exc.message}")
        return
    info = data["info"]
    span = f"{info['date_range'][0]} to {info['date_range'][1]}" if info.get("date_range") else "no date column"
    st.caption(
        f"**{info['title']}** (`{info['name']}`) - {info['rows']:,} rows, {span}"
        + (f", {info['granularity']} granularity" if info.get("granularity") else "")
        + (". Synthetic data." if info.get("synthetic") else ".")
    )
    if info.get("description"):
        st.caption(info["description"])
    st.caption(
        "Measures: "
        + ", ".join(m["label"] for m in info["measures"])
        + " | Dimensions: "
        + ", ".join(f"{d['label']} ({d['distinct']})" for d in info["dimensions"])
    )
    st.caption("Numbers are computed with validated pandas operations; the LLM never produces analytical values.")

    st.subheader("Ask in natural language")
    examples = data.get("examples") or []
    if "analytics_q" not in st.session_state:
        st.session_state.analytics_q = examples[0] if examples else ""
    cols = st.columns(3)
    for i, example in enumerate(examples):
        if cols[i % 3].button(example, key=f"aex-{i}", use_container_width=True):
            st.session_state.analytics_q = example
    question = st.text_input("Question", key="analytics_q", placeholder="Ask a calculation over the dataset")
    if st.button("Compute", type="primary") and question.strip():
        try:
            result = client.analytics_query(question=question)
        except ApiError as exc:
            st.error(exc.message)
        else:
            render_analytics_result(result, "nl")
            with st.expander("Parsed structured query"):
                st.json(result["query"])

    st.subheader("Structured query builder")
    _builder(client, info)

    with st.expander("Dataset preview"):
        st.dataframe(pd.DataFrame(data["preview"]), hide_index=True, use_container_width=True)
