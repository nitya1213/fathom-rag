"""!
@file analytics_service.py
@brief Facade over the analytics engine and parser used by the API, tools, router and chat.
@author nitya
"""

from __future__ import annotations

from pathlib import Path

from app.analytics.engine import AnalyticsEngine, AnalyticsQuery, AnalyticsResult
from app.analytics.parser import AnalyticsQueryParser, DataSignals
from app.analytics.schema import DerivedMeasure
from app.core.exceptions import AnalyticsError
from app.core.logging import get_logger

logger = get_logger(__name__)


class AnalyticsService:
    """!
    @brief Answers questions over the structured dataset and describes it to the rest of the app.
    """

    def __init__(self, dataset_path: Path) -> None:
        """!
        @brief Create the engine; the dataset and the parser are loaded lazily.
        @param dataset_path Path to the structured dataset file.
        """
        self.engine = AnalyticsEngine(dataset_path)
        self._parser: AnalyticsQueryParser | None = None

    @property
    def available(self) -> bool:
        """! @brief True when the dataset file exists."""
        return self.engine.dataset_path.exists()

    @property
    def parser(self) -> AnalyticsQueryParser:
        """!
        @brief Question parser built from the dataset schema and its dimension values (cached).
        @details Without a usable dataset an empty parser is returned (and not cached), so nothing
        routes to analytics.
        """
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
        """!
        @brief One line naming the dataset's measures and dimensions (used in the LLM router prompt).
        @return The description, or "no structured dataset loaded".
        """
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
        """!
        @brief Evidence that a question is about the dataset (measure, dimension values, groupings, periods).
        @param question User question.
        @return The detected signals.
        """
        return self.parser.data_signals(question)

    def looks_like_analytics(self, question: str) -> bool:
        """!
        @brief Heuristic check whether a question asks for an aggregate over the dataset.
        @param question User question.
        @return True if it looks like an analytics question.
        """
        return self.parser.looks_like_analytics(question)

    def data_cue(self, question: str) -> str | None:
        """!
        @brief The phrase that ties a question to the dataset (a dimension value, grouping or period), if any.
        @param question User question.
        @return The cue phrase, or None.
        """
        return self.parser.data_signals(question).strong_cue

    def ask(self, question: str) -> AnalyticsResult:
        """!
        @brief Parse a natural-language question into a query and execute it.
        @param question User question.
        @return The analytics result.
        @throws AnalyticsError If the dataset is missing or the question cannot be parsed/executed.
        """
        if not self.available:
            raise AnalyticsError("The structured dataset is not available.")
        return self.engine.execute(self.parser.parse(question))

    def run(self, query: AnalyticsQuery) -> AnalyticsResult:
        """!
        @brief Execute an already structured query (from the API or an agent tool).
        @param query The query.
        @return The analytics result.
        """
        return self.engine.execute(query)

    def dataset_info(self) -> dict:
        """!
        @brief Dataset description for the API, UI and agent (columns, row count, date range, dimensions, measures).
        @return The info dict.
        """
        return self.engine.dataset_info()

    def preview(self, n: int = 20) -> list[dict]:
        """!
        @brief First rows of the dataset.
        @param n Number of rows.
        @return Rows as dicts.
        """
        return self.engine.preview(n)

    def example_questions(self, limit: int = 6) -> list[str]:
        """!
        @brief Questions generated from the dataset schema, so the UI never hardcodes a domain.
        @param limit Maximum number of questions.
        @return Example questions; empty without a dataset or measures.
        """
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
