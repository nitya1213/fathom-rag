"""!
@file evaluation.py
@brief Evaluation page: run the labelled evaluation and compare pipelines.
@details Shows only measured results; nothing on the page is precomputed or simulated.
@author nitya
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from api_client import ApiClient, ApiError

## Retrieval configurations the evaluation runner can compare.
RETRIEVAL_CONFIGS = [
    "v1_semantic",
    "bm25_keyword",
    "hybrid_rrf",
    "hybrid_rrf_rerank",
    "graph_hybrid",
    "graph_hybrid_rerank",
]
## Answer pipelines the evaluation runner can compare.
ANSWER_CONFIGS = ["v1_basic_rag", "v2_advanced_rag"]


def _metrics_frame(section: dict) -> pd.DataFrame:
    """!
    @brief Build a table with one row per configuration: its metrics, question count and average latency.
    @param section Report section ("retrieval" or "answers"): configuration name -> results.
    @return Data frame indexed by configuration name.
    """
    rows = []
    for name, data in section.items():
        row = {
            "configuration": name,
            **data["metrics"],
            "questions": data.get("questions_evaluated"),
            "avg_latency_ms": data.get("avg_latency_ms"),
        }
        rows.append(row)
    return pd.DataFrame(rows).set_index("configuration")


def _breakdowns(section: dict, metric: str) -> None:
    """!
    @brief Show one metric broken down by question category and by domain, one expander each.
    @details A breakdown is skipped when no configuration has data for it.
    @param section Report section ("retrieval" or "answers"): configuration name -> results.
    @param metric Metric name to break down, e.g. "recall@5" or "correct".
    """
    for dimension in ("by_category", "by_domain"):
        table = {
            name: {group: values.get(metric) for group, values in (data.get(dimension) or {}).items()}
            for name, data in section.items()
        }
        if any(table.values()):
            label = dimension.replace("by_", "")
            with st.expander(f"{metric} by {label}"):
                st.dataframe(pd.DataFrame(table), use_container_width=True)


def _show_report(report: dict) -> None:
    """!
    @brief Show an evaluation report: run summary, missing labelled documents, metric tables, charts and
    per-question results.
    @param report Evaluation report as returned by the backend.
    """
    system = report.get("system", {})
    st.caption(
        f"Run `{report['run_id']}` at {report['created_at']} - {report['dataset']['questions']} questions "
        f"({report['dataset']['answerable']} answerable), {report['corpus']['chunks']} chunks, k={report['k']} - "
        f"embeddings `{system.get('embedding_model')}`, reranker {system.get('reranker')}, "
        f"generator `{system.get('generator')}` - {report.get('duration_seconds')} s"
    )
    missing = report["corpus"].get("missing_manifest_documents") or report["corpus"].get("missing_relevant_documents")
    if missing:
        st.warning("Labelled documents missing from the corpus: " + ", ".join(missing))
    if report.get("retrieval"):
        st.markdown("#### Retrieval")
        frame = _metrics_frame(report["retrieval"])
        st.dataframe(frame, use_container_width=True)
        metric_cols = [c for c in frame.columns if c not in {"questions", "avg_latency_ms"}]
        st.bar_chart(frame[metric_cols], stack=False)
        _breakdowns(report["retrieval"], f"recall@{report['k']}")
    if report.get("answers"):
        st.markdown("#### Answers")
        frame = _metrics_frame(report["answers"])
        st.dataframe(frame, use_container_width=True)
        _breakdowns(report["answers"], "correct")
        for name, data in report["answers"].items():
            with st.expander(f"Per-question results: {name}"):
                st.dataframe(pd.DataFrame(data["per_question"]), hide_index=True, use_container_width=True)
    for name, data in (report.get("retrieval") or {}).items():
        with st.expander(f"Per-question retrieval: {name}"):
            st.dataframe(pd.DataFrame(data["per_question"]), hide_index=True, use_container_width=True)


def render(client: ApiClient) -> None:
    """!
    @brief Render the Evaluation page: run form, latest run and previous runs.
    @param client API client.
    """
    st.title("Evaluation")
    st.caption(
        "Metrics are computed by the backend evaluation runner on `data/evaluation_dataset/eval_questions.json`. "
        "Nothing on this page is precomputed or simulated."
    )
    with st.form("eval"):
        c1, c2, c3 = st.columns(3)
        k = c1.number_input("k", 1, 20, 5)
        limit = c2.number_input("Question limit (0 = all)", 0, 500, 0)
        include_answers = c3.checkbox("Evaluate answers", value=True)
        retrieval = st.multiselect("Retrieval configurations", RETRIEVAL_CONFIGS, default=RETRIEVAL_CONFIGS)
        answers = st.multiselect("Answer pipelines", ANSWER_CONFIGS, default=ANSWER_CONFIGS)
        judge = st.checkbox("LLM-as-judge (requires a configured LLM)")
        run = st.form_submit_button("Run evaluation", type="primary")
    if run:
        payload = {
            "k": int(k),
            "include_answers": include_answers,
            "retrieval_configs": retrieval or None,
            "answer_configs": answers or None,
            "llm_judge": judge,
            "limit": int(limit) or None,
        }
        with st.spinner("Running evaluation (can take a minute with reranking)..."):
            try:
                st.session_state.eval_report = client.run_evaluation(payload)
            except ApiError as exc:
                st.error(exc.message)
    if st.session_state.get("eval_report"):
        st.subheader("Latest run")
        _show_report(st.session_state.eval_report)

    st.subheader("Previous runs")
    try:
        runs = client.evaluation_results(10)
    except ApiError as exc:
        st.error(exc.message)
        return
    if not runs:
        st.info("No evaluation runs yet.")
        return
    labels = {f"{r['run_id']} - {r['created_at']} (k={r['results'].get('k')})": r for r in runs}
    choice = st.selectbox("Run", list(labels))
    _show_report(labels[choice]["results"])
