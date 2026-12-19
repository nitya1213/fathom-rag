"""Facade over the analytics engine and parser used by the API, tools, router and chat."""

from __future__ import annotations

from pathlib import Path

from app.analytics.engine import AnalyticsEngine, AnalyticsQuery, AnalyticsResult
from app.analytics.parser import AnalyticsQueryParser, DataSignals
from app.analytics.schema import DerivedMeasure
from app.core.exceptions import AnalyticsError
from app.core.logging import get_logger

logger = get_logger(__name__)


class AnalyticsService:
    def __init__(self, dataset_path: Path) -> None:
        self.engine = AnalyticsEngine(dataset_path)
        self._parser: AnalyticsQueryParser | None = None

    @property
    def available(self) -> bool:
        return self.engine.dataset_path.exists()

    @property
    def parser(self) -> AnalyticsQueryParser:
        if self._parser is None:
            if not self.available:
                return AnalyticsQueryParser()  # no vocabulary: nothing routes to analytics
            try:
                schema = self.engine.schema
            except AnalyticsError as exc:
                logger.warning(
                    "Dataset could not be loaded; analytics disabled", extra={"data": {"error": exc.message}}
                )
                return AnalyticsQueryParser()
            values = {name: self.engine.dimension_values(name) for name in schema.dimensions}
            self._parser = AnalyticsQueryParser(schema, values, self.engine.date_range())
        return self._parser

    def short_description(self) -> str:
        """One line naming the dataset's measures and dimensions (used in the LLM router prompt)."""
        if not self.available:
            return "no structured dataset loaded"
        try:
            schema = self.engine.schema
        except AnalyticsError:
            return "no structured dataset loaded"
        measures = ", ".join(m.label.lower() for m in schema.all_measures.values())
        dims = ", ".join(d.label.lower() for d in schema.dimensions.values())
        return f"{schema.name}: measures {measures}; dimensions {dims}"

    def data_signals(self, question: str) -> DataSignals:
        return self.parser.data_signals(question)

    def looks_like_analytics(self, question: str) -> bool:
        return self.parser.looks_like_analytics(question)

    def data_cue(self, question: str) -> str | None:
        """The phrase that ties a question to the dataset (a dimension value, grouping or period), if any."""
        return self.parser.data_signals(question).strong_cue

    def ask(self, question: str) -> AnalyticsResult:
        if not self.available:
            raise AnalyticsError("The structured dataset is not available.")
        return self.engine.execute(self.parser.parse(question))

    def run(self, query: AnalyticsQuery) -> AnalyticsResult:
        return self.engine.execute(query)

    def dataset_info(self) -> dict:
        return self.engine.dataset_info()

    def preview(self, n: int = 20) -> list[dict]:
        return self.engine.preview(n)

    def example_questions(self, limit: int = 6) -> list[str]:
        """Questions generated from the dataset schema, so the UI never hardcodes a domain."""
        if not self.available:
            return []
        schema = self.engine.schema
        measures = list(schema.measures.values())
        ratios = [m for m in schema.derived.values() if isinstance(m, DerivedMeasure) and not m.additive]
        dims = list(schema.dimensions.values())
        if not measures:
            return []
        first, second = measures[0].label.lower(), (measures[1] if len(measures) > 1 else measures[0]).label.lower()
        examples = ["Describe the dataset"]
        if dims:
            examples.append(f"Which {dims[0].label.lower()} has the highest total {first}?")
            values = self.engine.dimension_values(dims[-1].name)
            if values:
                examples.append(f"What share of total {first} comes from {values[0]}?")
        if schema.date_column:
            examples.append(f"Show the {first} trend by month")
            span = self.engine.date_range()
            if span:
                examples.append(f"Compare {second} in Q1 {span[0].year} and Q2 {span[0].year}")
        if ratios and len(dims) > 1:
            examples.append(f"What is the {ratios[0].label.lower()} by {dims[1].label.lower()}?")
        if len(dims) > 2:
            examples.append(f"How many distinct {dims[2].label.lower()} values are in the dataset?")
        return examples[:limit]
