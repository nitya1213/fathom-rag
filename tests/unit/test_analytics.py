"""Structured analytics: results are cross-checked against independent pandas computations.

The bundled retail dataset is checked against ``scripts/analytics_reference.py`` (plain pandas,
no engine code) and the stored expected values; a second, unrelated dataset without a schema
file shows that nothing in the engine or parser is tied to one domain.
"""

from __future__ import annotations

import importlib.util
import json
from datetime import date

import pandas as pd
import pytest
from pydantic import ValidationError

from app.analytics.engine import AnalyticsQuery
from app.analytics.schema import infer_schema, load_schema
from app.core.config import PROJECT_ROOT
from app.core.exceptions import AnalyticsError
from app.services.analytics_service import AnalyticsService

DATASET = PROJECT_ROOT / "data" / "structured" / "retail_sales.csv"
QUESTIONS = json.loads(
    (PROJECT_ROOT / "data" / "evaluation_dataset" / "analytics_questions.json").read_text(encoding="utf-8")
)


def _reference_module():
    spec = importlib.util.spec_from_file_location(
        "analytics_reference", PROJECT_ROOT / "scripts" / "analytics_reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REFERENCE = _reference_module()


@pytest.fixture(scope="module")
def service() -> AnalyticsService:
    return AnalyticsService(DATASET)


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return REFERENCE.load(DATASET)


@pytest.mark.parametrize("item", QUESTIONS["questions"], ids=lambda q: q["id"])
def test_engine_matches_independent_reference(service, raw, item):
    expected, label = REFERENCE.REFERENCE[item["id"]](raw)
    result = service.ask(item["question"])
    assert result.value == pytest.approx(expected, abs=QUESTIONS["tolerance"]), result.summary
    assert expected == pytest.approx(item["expected_value"], abs=QUESTIONS["tolerance"])
    if label is not None:
        assert label.lower() in result.summary.lower()


def test_schema_sidecar_defines_derived_measures(service):
    schema = service.engine.schema
    assert schema.source == "file" and schema.synthetic
    assert schema.derived["profit"].kind == "difference" and schema.derived["profit"].additive
    assert schema.derived["profit_margin"].kind == "ratio" and not schema.derived["profit_margin"].additive
    assert {"region", "channel", "category", "product", "customer_segment"} <= set(schema.dimensions)


def test_ratio_is_ratio_of_sums_not_mean_of_ratios(service, raw):
    result = service.ask("What is the profit margin by channel?")
    sums = raw.groupby("channel")[["profit", "revenue"]].sum()
    expected = (sums["profit"] / sums["revenue"] * 100).round(2).to_dict()
    assert {row["channel"]: round(row["profit_margin"], 2) for row in result.table} == pytest.approx(expected)


def test_trend_is_ordered_and_charted(service, raw):
    result = service.ask("Show the weekly trend of revenue in the West")
    weeks = [row["week"] for row in result.table]
    assert result.operation == "trend" and weeks == sorted(weeks)
    assert len(weeks) == raw["date"].nunique() and result.chart is not None
    assert result.rows_used == int((raw["region"] == "West").sum())


def test_average_per_period_aggregates_period_totals(service, raw):
    result = service.ask("What were the average orders per week in 2025?")
    weekly = raw[raw["date"].dt.year == 2025].groupby("date")["orders"].sum()
    assert result.operation == "aggregate" and result.query["per_period"] == "week"
    assert result.value == pytest.approx(round(weekly.mean(), 2))


def test_share_refuses_ratio_measures(service):
    with pytest.raises(AnalyticsError):
        service.run(AnalyticsQuery(operation="share", metric="profit_margin", group_by="region"))


def test_structured_query_validation(service):
    with pytest.raises(ValidationError):
        AnalyticsQuery(operation="aggregate")  # metric required
    with pytest.raises(ValidationError):
        AnalyticsQuery(operation="compare_periods", metric="revenue")  # needs two periods
    with pytest.raises(ValidationError):
        AnalyticsQuery(operation="rank", metric="revenue")  # needs group_by
    with pytest.raises(AnalyticsError):
        service.run(AnalyticsQuery(operation="aggregate", metric="salary"))  # not in the schema
    with pytest.raises(AnalyticsError):
        service.run(AnalyticsQuery(operation="aggregate", metric="revenue", group_by="__import__"))


def test_unknown_filter_values_and_empty_ranges_raise(service):
    with pytest.raises(AnalyticsError):
        service.run(AnalyticsQuery(operation="aggregate", metric="revenue", filters={"region": ["Atlantis"]}))
    with pytest.raises(AnalyticsError):
        service.run(AnalyticsQuery(operation="aggregate", metric="revenue", filters={"planet": ["Mars"]}))
    with pytest.raises(AnalyticsError):
        service.run(
            AnalyticsQuery(
                operation="aggregate", metric="revenue", start_date=date(2019, 1, 1), end_date=date(2019, 1, 31)
            )
        )


@pytest.mark.parametrize(
    "question",
    [
        "Which region has the highest total revenue?",
        "What share of revenue comes from Online?",
        "How many distinct products are in the dataset?",
        "Compare orders in Q1 2025 and Q2 2025",
    ],
)
def test_dataset_questions_are_detected(service, question):
    assert service.looks_like_analytics(question)


@pytest.mark.parametrize(
    "question",
    [
        "How is gross margin calculated?",
        "What is the formula for conversion rate?",
        "What revenue did the company report in fiscal 2019?",
        "How does product mix affect revenue?",
        "What does rule DQ-004 check?",
        "A plan earns 50 per month at a 60% gross margin with 4% monthly churn. What is its lifetime value?",
    ],
)
def test_document_questions_with_measure_words_are_not_analytics(service, question):
    assert not service.looks_like_analytics(question)


def test_example_questions_come_from_the_schema_and_run(service):
    examples = service.example_questions()
    assert examples and examples[0] == "Describe the dataset"
    for question in examples:
        assert service.ask(question).summary


def test_missing_dataset_is_reported(tmp_path):
    missing = AnalyticsService(tmp_path / "nope.csv")
    assert not missing.available and missing.example_questions() == []
    assert not missing.looks_like_analytics("Which region has the highest revenue?")
    with pytest.raises(AnalyticsError):
        missing.ask("Which region has the highest revenue?")


# ------------------------------------------------------- another domain, no schema file
@pytest.fixture
def tickets(tmp_path) -> tuple[AnalyticsService, pd.DataFrame]:
    frame = pd.DataFrame(
        {
            "opened": pd.date_range("2024-01-01", periods=12, freq="MS").repeat(2).strftime("%Y-%m-%d"),
            "team": ["Platform", "Support"] * 12,
            "priority": ["High", "Low", "Low", "High"] * 6,
            "tickets": range(10, 34),
            "resolution_hours": [4.0, 9.5] * 12,
        }
    )
    path = tmp_path / "support_tickets.csv"
    frame.to_csv(path, index=False)
    frame["opened"] = pd.to_datetime(frame["opened"])
    return AnalyticsService(path), frame


def test_schema_is_inferred_without_a_sidecar(tickets):
    service, frame = tickets
    schema = load_schema(service.engine.dataset_path, frame)
    assert schema.source == "inferred" and schema.date_column == "opened"
    assert set(schema.dimensions) == {"team", "priority"}
    assert set(schema.measures) == {"tickets", "resolution_hours"}
    assert infer_schema("support_tickets", frame).name == "Support Tickets"


def test_engine_and_parser_work_on_an_unrelated_dataset(tickets):
    service, frame = tickets
    top = service.ask("Which team has the highest total tickets?")
    expected = frame.groupby("team")["tickets"].sum()
    assert top.operation == "rank" and top.table[0]["team"] == expected.idxmax()
    assert top.value == pytest.approx(expected.max())
    high = service.ask("What is the total tickets for High priority in 2024?")
    assert high.value == pytest.approx(frame.loc[frame["priority"] == "High", "tickets"].sum())
    assert service.ask("How many distinct team values are in the dataset?").value == 2
    assert service.ask("Describe the dataset").operation == "describe"


def test_unreadable_dates_are_dropped_not_grouped(tmp_path):
    path = tmp_path / "sales.csv"
    pd.DataFrame(
        {"date": ["2024-01-05", "not a date", "2024-04-02"], "region": ["A", "B", "A"], "revenue": [1, 2, 3]}
    ).to_csv(path, index=False)
    result = AnalyticsService(path).run(
        AnalyticsQuery(operation="aggregate", metric="revenue", aggregation="sum", group_by="quarter")
    )
    assert sorted(row["quarter"] for row in result.table) == ["2024-Q1", "2024-Q2"]  # no "<NA>-Q<NA>" group


def test_trend_rejects_non_time_grouping(service):
    with pytest.raises(AnalyticsError, match="grouped by time"):
        service.run(AnalyticsQuery(operation="trend", metric="revenue", group_by="region"))
