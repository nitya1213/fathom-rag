"""!
@file engine.py
@brief Safe, deterministic analytics over a structured (CSV) dataset described by a schema.
@details
The LLM never computes numbers. Questions are mapped to a validated AnalyticsQuery
(whitelisted operations; measures, dimensions and filter values checked against the dataset
schema) and executed by explicit pandas code paths - there is no ``eval``, no free-form SQL and
no generated code. Every result carries a human-readable description of the calculation.

Ratio measures (for example a conversion rate) are always computed as
``sum(numerator) / sum(denominator)`` for each group, never as an average of row-level ratios.
@author nitya
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, model_validator

from app.analytics.schema import DatasetSchema, DerivedMeasure, FieldSpec, load_schema
from app.core.exceptions import AnalyticsError
from app.core.logging import get_logger

logger = get_logger(__name__)

Aggregation = Literal["sum", "mean", "median", "max", "min"]
Operation = Literal["aggregate", "rank", "count_distinct", "share", "compare_periods", "trend", "describe"]
## Time grains a query can group by (backed by the derived __week/__month/__quarter/__year columns).
TIME_GRAINS = ("week", "month", "quarter", "year")
TimeGrain = Literal["week", "month", "quarter", "year"]
GRAIN_ADJECTIVES = {"week": "weekly", "month": "monthly", "quarter": "quarterly", "year": "yearly"}
AGG_LABELS = {"sum": "total", "mean": "average", "median": "median", "max": "maximum", "min": "minimum"}
MAX_LISTED_VALUES = 50  # dimension values listed per dimension in dataset_info()


## @brief A labelled, inclusive date range ("Q1 2024", "March 2024", ...).
class Period(BaseModel):
    label: str
    start: date
    end: date

    ## @brief Reject periods that end before they start.
    #  @return The period itself.
    @model_validator(mode="after")
    def _check_order(self) -> Period:
        if self.end < self.start:
            raise ValueError("period end must not be before start")
        return self


## @brief Validated analytical operation; field names are checked against the dataset schema on execution.
#  @details The docstring below is kept short on purpose: it is part of the JSON schema shown to the
#  LLM planner and in the API docs.
class AnalyticsQuery(BaseModel):
    """Validated analytical operation. Field names are checked against the dataset schema on execution."""

    operation: Operation
    metric: str | None = Field(None, max_length=64, description="Measure name from the dataset schema.")
    aggregation: Aggregation = "sum"
    per_period: TimeGrain | None = Field(
        None, description="Sum the measure per period first, then apply the aggregation across periods."
    )
    group_by: str | None = Field(None, max_length=64, description="Dimension name or time grain.")
    count_of: str | None = Field(None, max_length=64, description="Dimension whose distinct values are counted.")
    filters: dict[str, list[str]] = Field(default_factory=dict, description="Dimension -> allowed values.")
    start_date: date | None = None
    end_date: date | None = None
    order: Literal["desc", "asc"] = "desc"
    limit: int = Field(10, ge=1, le=50)
    periods: list[Period] = Field(default_factory=list)

    ## @brief Check operation-specific requirements: a metric for calculations, two periods for
    #  compare_periods, group_by for rank/share, and at most 10 filters of at most 50 values each.
    #  @return The query itself.
    @model_validator(mode="after")
    def _check_requirements(self) -> AnalyticsQuery:
        if self.operation in {"aggregate", "rank", "share", "compare_periods", "trend"} and self.metric is None:
            raise ValueError(f"operation '{self.operation}' requires a metric")
        if self.operation == "compare_periods" and len(self.periods) != 2:
            raise ValueError("compare_periods requires exactly two periods")
        if self.operation in {"rank", "share"} and self.group_by is None:
            raise ValueError(f"operation '{self.operation}' requires group_by")
        if len(self.filters) > 10 or any(len(v) > 50 for v in self.filters.values()):
            raise ValueError("too many filters")
        return self


@dataclass
class AnalyticsResult:
    """!
    @brief Outcome of one calculation, with the numbers and a plain-language description of how they were computed.
    @par Fields
    - summary: One-sentence answer with formatted numbers.
    - calculation: Formula, row count and filters used.
    - value: Headline number, if the operation has one.
    - table: Result rows (also used for the chart).
    - chart: Chart hint {type, x, y} for the UI, or None.
    - query: The executed query as JSON.
    - dataset: Dataset name, row count and synthetic flag.
    """

    operation: str
    summary: str
    calculation: str
    value: float | None = None
    table: list[dict] = field(default_factory=list)
    rows_used: int = 0
    filters: dict = field(default_factory=dict)
    chart: dict | None = None
    query: dict = field(default_factory=dict)
    dataset: dict = field(default_factory=dict)

    def table_text(self, max_rows: int = 15) -> str:
        """!
        @brief Render the table as pipe-separated text (for prompts and extractive answers).
        @param max_rows Maximum number of data rows.
        @return Header line plus rows, or "" when the table is empty.
        """
        if not self.table:
            return ""
        headers = list(self.table[0])
        rows = [" | ".join(str(r.get(h, "")) for h in headers) for r in self.table[:max_rows]]
        return " | ".join(headers) + "\n" + "\n".join(rows)

    def to_dict(self) -> dict:
        """!
        @brief Serialise the result for the API.
        @return Dict with all fields.
        """
        return {
            "operation": self.operation,
            "summary": self.summary,
            "calculation": self.calculation,
            "value": self.value,
            "table": self.table,
            "rows_used": self.rows_used,
            "filters": self.filters,
            "chart": self.chart,
            "query": self.query,
            "dataset": self.dataset,
        }


def format_value(value: float, unit: str = "number") -> str:
    """!
    @brief Format a number for display according to its unit.
    @param value The number.
    @param unit "percent" -> "12.34%", "currency" -> "1,234.50", otherwise integers without decimals.
    @return The formatted string.
    """
    if unit == "percent":
        return f"{value:.2f}%"
    if unit == "currency":
        return f"{value:,.2f}"
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.2f}"


class AnalyticsEngine:
    """!
    @brief Loads the CSV once and runs validated ``AnalyticsQuery`` objects with explicit pandas code.
    @details Entry point ``execute``. The dataset is loaded lazily on first access.
    """

    def __init__(self, dataset_path: Path) -> None:
        """!
        @brief Create the engine (does not read the file yet).
        @param dataset_path Path of the CSV dataset.
        """
        self.dataset_path = dataset_path
        self._df: pd.DataFrame | None = None
        self._schema: DatasetSchema | None = None
        self._columns: list[str] = []

    # ------------------------------------------------------------ dataset
    def _load(self) -> None:
        """!
        @brief Read the CSV and its schema, parse dates, add time-grain columns and additive derived measures.
        @details Rows with unreadable dates are dropped. Ratio measures are not materialised; they are
        computed per group as a ratio of sums.
        @throws AnalyticsError If the file is missing or unreadable, or the schema is invalid.
        """
        if not self.dataset_path.exists():
            raise AnalyticsError(
                f"Dataset not found at {self.dataset_path}. Run `python scripts/generate_sample_data.py`."
            )
        try:
            df = pd.read_csv(self.dataset_path)
        except (OSError, ValueError) as exc:
            raise AnalyticsError(f"Could not read dataset {self.dataset_path.name}: {exc}") from exc
        schema = load_schema(self.dataset_path, df)
        self._columns = list(df.columns)
        if schema.date_column:
            df[schema.date_column] = pd.to_datetime(df[schema.date_column], errors="coerce")
            unparsed = int(df[schema.date_column].isna().sum())
            if unparsed:  # otherwise they form a "<NA>" period in every time grouping
                logger.warning("Dropped rows with unreadable dates", extra={"data": {"rows": unparsed}})
                df = df.dropna(subset=[schema.date_column])
            dates = df[schema.date_column]
            df["__week"] = (dates - pd.to_timedelta(dates.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")
            df["__month"] = dates.dt.strftime("%Y-%m")
            df["__quarter"] = (
                dates.dt.year.astype("Int64").astype(str) + "-Q" + dates.dt.quarter.astype("Int64").astype(str)
            )
            df["__year"] = dates.dt.year.astype("Int64").astype(str)
        for name, measure in schema.derived.items():
            if measure.additive:
                df[name] = df[measure.left] - df[measure.right]
        self._df, self._schema = df, schema

    @property
    def df(self) -> pd.DataFrame:
        """! @brief The loaded data (loads it on first access)."""
        if self._df is None:
            self._load()
        return self._df

    @property
    def schema(self) -> DatasetSchema:
        """! @brief The dataset schema (loads the data on first access)."""
        if self._schema is None:
            self._load()
        return self._schema

    def dimension_values(self, dimension: str, limit: int | None = None) -> list[str]:
        """!
        @brief Sorted distinct values of a dimension in the whole dataset.
        @param dimension Dimension name.
        @param limit Optional maximum number of values.
        @return The values as strings.
        """
        values = self.dimension_values_in(self.df, dimension)
        return values[:limit] if limit else values

    def date_range(self) -> tuple[date, date] | None:
        """!
        @brief First and last date in the data.
        @return (min, max) dates, or None without a date column or dates.
        """
        column = self.schema.date_column
        if not column:
            return None
        dates = self.df[column].dropna()
        return (dates.min().date(), dates.max().date()) if not dates.empty else None

    def dataset_info(self) -> dict:
        """!
        @brief Describe the dataset for the API, UI and agent.
        @return Dict with name, title, description, row count, columns, date range, dimensions (with
        values), measures, time grains, schema source and synthetic flag.
        """
        df, schema = self.df, self.schema
        span = self.date_range()
        return {
            "name": self.dataset_path.name,
            "title": schema.name,
            "description": schema.description,
            "rows": int(len(df)),
            "columns": self._columns,
            "date_column": schema.date_column,
            "date_range": [span[0].isoformat(), span[1].isoformat()] if span else None,
            "granularity": schema.granularity,
            "dimensions": [
                {
                    "name": d.name,
                    "label": d.label,
                    "distinct": int(df[d.name].nunique()),
                    "values": self.dimension_values(d.name, MAX_LISTED_VALUES),
                }
                for d in schema.dimensions.values()
            ],
            "measures": schema.to_dict()["measures"],
            "time_grains": list(TIME_GRAINS) if schema.date_column else [],
            "schema_source": schema.source,
            "synthetic": schema.synthetic,
        }

    def preview(self, n: int = 20) -> list[dict]:
        """!
        @brief First rows of the original columns, with dates as strings.
        @param n Number of rows.
        @return Rows as dicts.
        """
        out = self.df[self._columns].head(n).copy()
        if self.schema.date_column:
            out[self.schema.date_column] = out[self.schema.date_column].dt.date.astype(str)
        return out.to_dict(orient="records")

    # ---------------------------------------------------------- execution
    def execute(self, query: AnalyticsQuery) -> AnalyticsResult:
        """!
        @brief Validate a query against the schema and run it.
        @param query The structured query.
        @return The result, with applied filters, the query and dataset info attached.
        @throws AnalyticsError If a field or filter value is unknown, no rows match, or the operation is not possible.
        """
        if query.operation == "describe":
            return self._describe(query)
        if query.metric:
            self.schema.measure(query.metric)
        filtered, filters = self._apply_filters(query)
        if filtered.empty:
            raise AnalyticsError(f"No rows match the filters {filters}.")
        handler = {
            "aggregate": self._aggregate,
            "rank": self._rank,
            "count_distinct": self._count_distinct,
            "share": self._share,
            "compare_periods": self._compare_periods,
            "trend": self._trend,
        }[query.operation]
        result = handler(filtered, query, filters)
        result.filters = filters
        result.query = query.model_dump(mode="json")
        result.dataset = self._dataset_ref()
        return result

    def _dataset_ref(self) -> dict:
        """!
        @brief Short dataset reference attached to every result.
        @return Dict with file name, row count and synthetic flag.
        """
        return {"name": self.dataset_path.name, "rows": int(len(self.df)), "synthetic": self.schema.synthetic}

    def _describe(self, query: AnalyticsQuery) -> AnalyticsResult:
        """!
        @brief "describe" operation: summarise rows, date span, dimensions and measures.
        @param query The describe query.
        @return Result whose table lists the columns.
        """
        info = self.dataset_info()
        dims = ", ".join(f"{d['label']} ({d['distinct']})" for d in info["dimensions"])
        measures = ", ".join(m["label"] for m in info["measures"])
        span = f" from {info['date_range'][0]} to {info['date_range'][1]}" if info["date_range"] else ""
        return AnalyticsResult(
            operation="describe",
            summary=(f"{info['title']}: {info['rows']:,} rows{span}. Dimensions: {dims}. Measures: {measures}."),
            calculation="Row count, distinct values per dimension and min/max date of the dataset.",
            table=[{"column": c} for c in info["columns"]],
            rows_used=info["rows"],
            query=query.model_dump(mode="json"),
            dataset=self._dataset_ref(),
        )

    def _group_key(self, name: str) -> tuple[str, str]:
        """!
        @brief Resolve a group name to (dataframe column, display name).
        @param name Dimension name or time grain.
        @return (column, display name); time grains map to the derived "__<grain>" columns.
        @throws AnalyticsError If the name is neither a dimension nor an available time grain.
        """
        if name in self.schema.dimensions:
            return name, name
        if name in TIME_GRAINS and self.schema.date_column:
            return f"__{name}", name
        allowed = sorted(self.schema.dimensions) + (list(TIME_GRAINS) if self.schema.date_column else [])
        raise AnalyticsError(f"Cannot group by '{name}'. Allowed: {allowed}")

    def _resolve_filters(self, raw: dict[str, list[str]]) -> dict[str, list[str]]:
        """!
        @brief Map filter values case-insensitively to the values in the data.
        @param raw Dimension -> requested values.
        @return Dimension -> values as written in the data (empty lists dropped).
        @throws AnalyticsError If a dimension or value is unknown.
        """
        resolved: dict[str, list[str]] = {}
        for dimension, values in raw.items():
            self.schema.dimension(dimension)
            known = {v.lower(): v for v in self.dimension_values(dimension)}
            unknown = [v for v in values if str(v).lower() not in known]
            if unknown:
                raise AnalyticsError(f"Unknown {dimension} value(s) {unknown}. Available: {list(known.values())[:20]}")
            if values:
                resolved[dimension] = [known[str(v).lower()] for v in values]
        return resolved

    def _apply_filters(self, query: AnalyticsQuery, skip: str | None = None) -> tuple[pd.DataFrame, dict]:
        """!
        @brief Apply dimension and date filters.
        @param query The query with filters and optional start/end dates.
        @param skip Dimension whose filter is recorded but not applied (share of total needs all groups).
        @return (filtered rows, applied filters including ISO start/end dates).
        @throws AnalyticsError If dates are given but the dataset has no date column.
        """
        df = self.df
        filters: dict = {}
        for dimension, values in self._resolve_filters(query.filters).items():
            filters[dimension] = values
            if dimension != skip:
                df = df[df[dimension].astype(str).isin(values)]
        if query.start_date or query.end_date:
            column = self.schema.date_column
            if not column:
                raise AnalyticsError("This dataset has no date column, so it cannot be filtered by date.")
            if query.start_date:
                df = df[df[column] >= pd.Timestamp(query.start_date)]
                filters["start_date"] = query.start_date.isoformat()
            if query.end_date:
                df = df[df[column] <= pd.Timestamp(query.end_date)]
                filters["end_date"] = query.end_date.isoformat()
        return df, filters

    # ---------------------------------------------------------- measures
    def _value_column(self, q: AnalyticsQuery) -> str:
        """!
        @brief Result column name; ratios are always a ratio of sums, so they carry no aggregation prefix.
        @param q The query.
        @return "<aggregation>_<metric>", or the metric name for ratios without per_period.
        """
        if self._is_ratio(q.metric) and not q.per_period:
            return q.metric
        return f"{q.aggregation}_{q.metric}"

    def _is_ratio(self, name: str) -> bool:
        """!
        @brief True for ratio (non-additive derived) measures.
        @param name Measure name.
        @return Whether the measure is a ratio.
        """
        spec = self.schema.measure(name)
        return isinstance(spec, DerivedMeasure) and not spec.additive

    def _measure_value(self, df: pd.DataFrame, name: str, agg: str, per_period: str | None = None) -> float:
        """!
        @brief One number for a measure over the given rows.
        @details per_period: sum per period first, then aggregate the period totals. Ratios:
        sum(left) / sum(right) (x 100 for percent units), rounded to 4 decimals; others to 2.
        @param df Rows to aggregate.
        @param name Measure name.
        @param agg Aggregation (sum, mean, median, max, min).
        @param per_period Optional time grain for per-period aggregation (ignored for ratios).
        @return The value.
        @throws AnalyticsError If a ratio's denominator sums to zero.
        """
        spec = self.schema.measure(name)
        if per_period and not self._is_ratio(name):
            period_key, _ = self._group_key(per_period)
            return round(float(df.groupby(period_key)[name].sum().agg(agg)), 2)
        if isinstance(spec, DerivedMeasure) and not spec.additive:
            denominator = float(df[spec.right].sum())
            if denominator == 0:
                raise AnalyticsError(f"Cannot compute {spec.label}: the sum of {spec.right} is zero.")
            value = float(df[spec.left].sum()) / denominator
            return round(value * 100 if spec.unit == "percent" else value, 4)
        return round(float(df[name].agg(agg)), 2)

    def _grouped(self, df: pd.DataFrame, key: str, name: str, agg: str, per_period: str | None = None) -> pd.Series:
        """!
        @brief A measure per group, with the same rules as _measure_value.
        @details Groups whose ratio denominator is zero are dropped.
        @param df Rows to aggregate.
        @param key Group column.
        @param name Measure name.
        @param agg Aggregation.
        @param per_period Optional time grain for per-period aggregation (ignored for ratios).
        @return Series indexed by group value.
        """
        spec = self.schema.measure(name)
        if per_period and not self._is_ratio(name):
            period_key, _ = self._group_key(per_period)
            return df.groupby([key, period_key])[name].sum().groupby(level=0).agg(agg).round(2)
        if isinstance(spec, DerivedMeasure) and not spec.additive:
            sums = df.groupby(key)[[spec.left, spec.right]].sum()
            series = sums[spec.left] / sums[spec.right].where(sums[spec.right] != 0)
            return (series * 100 if spec.unit == "percent" else series).round(4).dropna()
        return df.groupby(key)[name].agg(agg).round(2)

    def _label(self, name: str, agg: str, per_period: str | None = None) -> str:
        """!
        @brief Readable label such as "total revenue" or "average weekly revenue".
        @param name Measure name.
        @param agg Aggregation.
        @param per_period Optional time grain.
        @return The label (ratios: just the measure label).
        """
        spec = self.schema.measure(name)
        if self._is_ratio(name):
            return spec.label.lower()
        if per_period:
            return f"{AGG_LABELS[agg]} {GRAIN_ADJECTIVES[per_period]} {spec.label.lower()}"
        return f"{AGG_LABELS[agg]} {spec.label.lower()}"

    def _formula(self, name: str, agg: str, per_period: str | None = None) -> str:
        """!
        @brief Formula text for the calculation description.
        @param name Measure name.
        @param agg Aggregation.
        @param per_period Optional time grain.
        @return E.g. "sum(revenue)", "sum(orders) / sum(visits) x 100" or "mean over weeks of sum(x) per week".
        """
        spec = self.schema.measure(name)
        if self._is_ratio(name):
            pct = " x 100" if spec.unit == "percent" else ""
            return f"sum({spec.left}) / sum({spec.right}){pct}"
        column = f"{spec.left} - {spec.right}" if isinstance(spec, DerivedMeasure) else name
        if per_period:
            return f"{agg} over {per_period}s of sum({column}) per {per_period}"
        return f"{agg}({column})"

    def _fmt(self, name: str, value: float) -> str:
        """!
        @brief Format a value using its measure's unit.
        @param name Measure name.
        @param value The number.
        @return The formatted string.
        """
        return format_value(value, self.schema.measure(name).unit)

    def _scope_text(self, filters: dict) -> str:
        """!
        @brief Technical filter description for the calculation text.
        @param filters Applied filters.
        @return " where region in [...] and date between ... and ...", or "".
        """
        parts = [f"{k} in {v}" for k, v in filters.items() if k not in {"start_date", "end_date"}]
        if "start_date" in filters or "end_date" in filters:
            parts.append(f"date between {filters.get('start_date', 'start')} and {filters.get('end_date', 'end')}")
        return " where " + " and ".join(parts) if parts else ""

    def _scope_phrase(self, filters: dict) -> str:
        """!
        @brief Readable filter description for the summary sentence.
        @param filters Applied filters.
        @return " for region North / South, 2024-01-01 to 2024-03-31", or "".
        """
        parts = [
            f"{self.schema.dimensions[k].label.lower()} {' / '.join(v)}"
            for k, v in filters.items()
            if k in self.schema.dimensions
        ]
        if "start_date" in filters or "end_date" in filters:
            parts.append(f"{filters.get('start_date', 'start')} to {filters.get('end_date', 'end')}")
        return f" for {', '.join(parts)}" if parts else ""

    # ---------------------------------------------------------- operations
    def _aggregate(self, df: pd.DataFrame, q: AnalyticsQuery, filters: dict) -> AnalyticsResult:
        """!
        @brief "aggregate" operation: one value, or one value per group when group_by is set.
        @param df Filtered rows.
        @param q The validated query.
        @param filters Applied filters (resolved values and dates), used in the texts.
        @return The result (bar chart when grouped).
        """
        label = self._label(q.metric, q.aggregation, q.per_period)
        formula = self._formula(q.metric, q.aggregation, q.per_period)
        calc = f"{formula} over {len(df):,} rows{self._scope_text(filters)}"
        column = self._value_column(q)
        if q.group_by:
            key, display = self._group_key(q.group_by)
            grouped = self._grouped(df, key, q.metric, q.aggregation, q.per_period).sort_values(
                ascending=q.order == "asc"
            )
            table = [{display: k, column: float(v)} for k, v in grouped.head(q.limit).items()]
            parts = ", ".join(f"{k}: {self._fmt(q.metric, v)}" for k, v in list(grouped.items())[:8])
            return AnalyticsResult(
                "aggregate",
                f"{label.capitalize()} by {display}{self._scope_phrase(filters)}: {parts}.",
                calc + f", grouped by {display}",
                table=table,
                rows_used=len(df),
                chart={"type": "bar", "x": display, "y": column},
            )
        value = self._measure_value(df, q.metric, q.aggregation, q.per_period)
        per_row = " per row" if q.aggregation != "sum" and not q.per_period and not self._is_ratio(q.metric) else ""
        summary = (
            f"The {label}{per_row}{self._scope_phrase(filters)} is {self._fmt(q.metric, value)} "
            f"(computed over {len(df):,} rows)."
        )
        return AnalyticsResult(
            "aggregate",
            summary,
            calc,
            value=value,
            table=[{"measure": q.metric, "aggregation": q.aggregation, "value": value}],
            rows_used=len(df),
        )

    def _rank(self, df: pd.DataFrame, q: AnalyticsQuery, filters: dict) -> AnalyticsResult:
        """!
        @brief "rank" operation: groups sorted by the measure; the top group is the headline value.
        @param df Filtered rows.
        @param q The validated query.
        @param filters Applied filters (resolved values and dates), used in the texts.
        @return The result with the top `limit` groups.
        @throws AnalyticsError If there are no groups.
        """
        key, display = self._group_key(q.group_by)
        grouped = self._grouped(df, key, q.metric, q.aggregation, q.per_period).sort_values(ascending=q.order == "asc")
        if grouped.empty:
            raise AnalyticsError("No groups could be ranked.")
        column = self._value_column(q)
        top_key, top_value = grouped.index[0], float(grouped.iloc[0])
        word = "highest" if q.order == "desc" else "lowest"
        label = self._label(q.metric, q.aggregation, q.per_period)
        table = [{display: k, column: float(v)} for k, v in grouped.head(q.limit).items()]
        summary = f"{top_key} has the {word} {label}{self._scope_phrase(filters)} with {self._fmt(q.metric, top_value)}"
        if len(grouped) > 1:
            summary += f", followed by {grouped.index[1]} ({self._fmt(q.metric, float(grouped.iloc[1]))})"
        calc = (
            f"{self._formula(q.metric, q.aggregation, q.per_period)} grouped by {display}{self._scope_text(filters)}, "
            f"sorted {q.order}; {len(df):,} rows"
        )
        return AnalyticsResult(
            "rank",
            summary + ".",
            calc,
            value=top_value,
            table=table,
            rows_used=len(df),
            chart={"type": "bar", "x": display, "y": column},
        )

    def _count_distinct(self, df: pd.DataFrame, q: AnalyticsQuery, filters: dict) -> AnalyticsResult:
        """!
        @brief "count_distinct" operation: distinct values of count_of, or rows when count_of is None.
        @details Optionally per group; up to 12 values are listed in the summary.
        @param df Filtered rows.
        @param q The validated query.
        @param filters Applied filters (resolved values and dates), used in the texts.
        @return The result.
        """
        if q.count_of:
            self.schema.dimension(q.count_of)
            label = self.schema.dimensions[q.count_of].label.lower()
            calc = f"count(distinct {q.count_of}){self._scope_text(filters)}; {len(df):,} rows"
        else:
            label = "rows"
            calc = f"count(rows){self._scope_text(filters)}"
        if q.group_by:
            key, display = self._group_key(q.group_by)
            grouped = (df.groupby(key)[q.count_of].nunique() if q.count_of else df.groupby(key).size()).sort_values(
                ascending=q.order == "asc"
            )
            table = [{display: k, "count": int(v)} for k, v in grouped.head(q.limit).items()]
            parts = ", ".join(f"{k}: {int(v)}" for k, v in list(grouped.items())[:8])
            return AnalyticsResult(
                "count_distinct",
                f"Distinct {label} by {display}{self._scope_phrase(filters)}: {parts}.",
                calc + f", grouped by {display}",
                table=table,
                rows_used=len(df),
                chart={"type": "bar", "x": display, "y": "count"},
            )
        value = int(df[q.count_of].nunique()) if q.count_of else int(len(df))
        values = self.dimension_values_in(df, q.count_of) if q.count_of else []
        listed = f": {', '.join(values)}" if values and len(values) <= 12 else ""
        summary = f"There are {value:,} distinct {label} values{self._scope_phrase(filters)}{listed}."
        if not q.count_of:
            summary = f"There are {value:,} rows{self._scope_phrase(filters)}."
        return AnalyticsResult(
            "count_distinct", summary, calc, value=float(value), table=[{"count": value}], rows_used=len(df)
        )

    @staticmethod
    def dimension_values_in(df: pd.DataFrame, dimension: str) -> list[str]:
        """!
        @brief Sorted distinct non-null values of a column.
        @param df Rows.
        @param dimension Column name.
        @return The values as strings.
        """
        return sorted(df[dimension].dropna().astype(str).unique().tolist())

    def _share(self, _: pd.DataFrame, q: AnalyticsQuery, __: dict) -> AnalyticsResult:
        """!
        @brief "share" operation: each group's percentage of the total.
        @details Re-filters the data without the group_by filter so the total covers all groups; a
        filtered group value becomes the headline share. Not defined for ratio measures.
        @param _ Filtered rows (unused; recomputed without the group filter).
        @param q The validated query.
        @param __ Applied filters (unused; recomputed).
        @return The result with sums and share_pct per group.
        @throws AnalyticsError For ratio measures or a zero total.
        """
        spec = self.schema.measure(q.metric)
        if isinstance(spec, DerivedMeasure) and not spec.additive:
            raise AnalyticsError(f"A share of total cannot be computed for the ratio measure '{q.metric}'.")
        key, display = self._group_key(q.group_by)
        base, filters = self._apply_filters(q, skip=q.group_by)
        totals = base.groupby(key)[q.metric].sum()
        overall = float(totals.sum())
        if overall == 0:
            raise AnalyticsError(f"The total {spec.label.lower()} is zero, so shares cannot be computed.")
        shares = (totals / overall * 100).round(2).sort_values(ascending=q.order == "asc")
        selected = filters.get(q.group_by, [])
        table = [
            {display: k, f"sum_{q.metric}": round(float(totals[k]), 2), "share_pct": float(v)}
            for k, v in shares.items()
        ]
        context = {k: v for k, v in filters.items() if k != q.group_by}
        scope = self._scope_phrase(context)
        if selected:
            value = round(float(totals[totals.index.isin(selected)].sum()) / overall * 100, 2)
            summary = (
                f"{' + '.join(selected)} accounts for {value:.2f}% of {spec.label.lower()}{scope} "
                f"({format_value(float(totals[totals.index.isin(selected)].sum()), spec.unit)} of "
                f"{format_value(overall, spec.unit)})."
            )
        else:
            value = None
            summary = (
                f"Share of {spec.label.lower()} by {display}{scope}: "
                + ", ".join(f"{k}: {v:.2f}%" for k, v in list(shares.items())[:8])
                + "."
            )
        calc = (
            f"sum({q.metric}) per {display} / sum({q.metric}) over all {display} values x 100"
            f"{self._scope_text(context)}; {len(base):,} rows"
        )
        return AnalyticsResult(
            "share",
            summary,
            calc,
            value=value,
            table=table,
            rows_used=len(base),
            chart={"type": "bar", "x": display, "y": "share_pct"},
        )

    def _compare_periods(self, df: pd.DataFrame, q: AnalyticsQuery, filters: dict) -> AnalyticsResult:
        """!
        @brief "compare_periods" operation: the measure in two periods, absolute and % change.
        @details change = period 2 - period 1; % change = change / period 1 x 100 (percentage points
        for percent measures).
        @param df Filtered rows.
        @param q The validated query.
        @param filters Applied filters (resolved values and dates), used in the texts.
        @return The result; value is the absolute change.
        @throws AnalyticsError Without a date column or when a period has no data.
        """
        column = self.schema.date_column
        if not column:
            raise AnalyticsError("This dataset has no date column, so periods cannot be compared.")
        name = self._value_column(q)
        rows = []
        for period in q.periods:
            mask = (df[column] >= pd.Timestamp(period.start)) & (df[column] <= pd.Timestamp(period.end))
            subset = df[mask]
            value = self._measure_value(subset, q.metric, q.aggregation) if not subset.empty else None
            rows.append(
                {
                    "period": period.label,
                    "start": period.start.isoformat(),
                    "end": period.end.isoformat(),
                    "rows": int(len(subset)),
                    name: value,
                }
            )
        a, b = rows[0][name], rows[1][name]
        if a is None or b is None:
            raise AnalyticsError("One of the periods has no data in the dataset.")
        change = round(b - a, 4)
        pct = round(change / a * 100, 2) if a else None
        direction = "increased" if change > 0 else "decreased" if change < 0 else "did not change"
        label = self._label(q.metric, q.aggregation)
        unit = self.schema.measure(q.metric).unit
        change_text = f"{abs(change):.2f} percentage points" if unit == "percent" else self._fmt(q.metric, abs(change))
        summary = (
            f"{label.capitalize()}{self._scope_phrase(filters)} was {self._fmt(q.metric, a)} in {rows[0]['period']} "
            f"and {self._fmt(q.metric, b)} in {rows[1]['period']}; it {direction} by {change_text}"
            + (f" ({abs(pct):.2f}%)." if pct is not None and unit != "percent" else ".")
        )
        calc = (
            f"{self._formula(q.metric, q.aggregation)} per period{self._scope_text(filters)}; "
            "change = period 2 - period 1; % change = change / period 1 x 100"
        )
        return AnalyticsResult(
            "compare_periods",
            summary,
            calc,
            value=change,
            table=rows,
            rows_used=sum(r["rows"] for r in rows),
            chart={"type": "bar", "x": "period", "y": name},
        )

    def _trend(self, df: pd.DataFrame, q: AnalyticsQuery, filters: dict) -> AnalyticsResult:
        """!
        @brief "trend" operation: the measure per time grain (default month), with first, last, peak and low.
        @param df Filtered rows.
        @param q The validated query.
        @param filters Applied filters (resolved values and dates), used in the texts.
        @return The result (line chart).
        @throws AnalyticsError Without a date column, when grouped by a non-time field, or without data points.
        """
        if not self.schema.date_column:
            raise AnalyticsError("This dataset has no date column, so trends cannot be computed.")
        if q.group_by and q.group_by not in TIME_GRAINS:
            raise AnalyticsError(f"A trend is grouped by time ({', '.join(TIME_GRAINS)}), not by '{q.group_by}'.")
        grain = q.group_by or "month"
        key, display = self._group_key(grain)
        series = self._grouped(df, key, q.metric, q.aggregation).sort_index()
        if series.empty:
            raise AnalyticsError("No data points for the trend.")
        column = self._value_column(q)
        table = [{display: k, column: float(v)} for k, v in series.items()]
        first, last = float(series.iloc[0]), float(series.iloc[-1])
        label = self._label(q.metric, q.aggregation)
        summary = (
            f"{label.capitalize()} per {display}{self._scope_phrase(filters)} went from "
            f"{self._fmt(q.metric, first)} ({series.index[0]}) to {self._fmt(q.metric, last)} ({series.index[-1]}); "
            f"the peak was {self._fmt(q.metric, float(series.max()))} in {series.idxmax()} and the low was "
            f"{self._fmt(q.metric, float(series.min()))} in {series.idxmin()}."
        )
        calc = f"{self._formula(q.metric, q.aggregation)} grouped by {display}{self._scope_text(filters)}; {len(df):,} rows"
        return AnalyticsResult(
            "trend",
            summary,
            calc,
            table=table,
            rows_used=len(df),
            chart={"type": "line", "x": display, "y": column},
        )


__all__ = ["AnalyticsEngine", "AnalyticsQuery", "AnalyticsResult", "FieldSpec", "Period", "TIME_GRAINS", "format_value"]
