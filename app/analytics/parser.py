"""!
@file parser.py
@brief Deterministic natural-language -> AnalyticsQuery parser driven by the dataset schema.
@details

The vocabulary (measures, dimensions, dimension values and their synonyms) comes from the dataset
schema and the data itself, so a new dataset works without code changes. The parser only produces
whitelisted operations; a question it cannot map fails loudly (``AnalyticsError``) instead of
producing a fabricated number.
@author nitya
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date

from app.analytics.engine import TIME_GRAINS, AnalyticsQuery, Period
from app.analytics.schema import DatasetSchema
from app.core.exceptions import AnalyticsError

_AGGREGATIONS = [
    (re.compile(r"\b(average|avg|mean|typical)\b"), "mean"),
    (re.compile(r"\bmedian\b"), "median"),
    (re.compile(r"\b(maximum|max)\b"), "max"),
    (re.compile(r"\b(minimum|min)\b"), "min"),
    (re.compile(r"\b(total|sum|overall|altogether|combined)\b"), "sum"),
]
_RANK_DESC = re.compile(r"\b(highest|most|top|best|largest|biggest|leading|greatest|maximum)\b")
_RANK_ASC = re.compile(r"\b(lowest|least|fewest|worst|smallest|bottom|weakest|minimum)\b")
_TOP_N = re.compile(r"\b(?:top|bottom)\s+(\d{1,2})\b")
_COMPARE = re.compile(r"\b(compare|comparison|versus|vs\.?|difference between|change between|change from|from .+ to)\b")
_TREND = re.compile(r"\b(trend|trends|over time|week over week|month over month|quarter over quarter|evolution)\b")
_SHARE = re.compile(r"\b(share|percentage|percent|proportion|fraction)\b|%\s*of\b")
_COUNT = re.compile(r"\b(?:how many|number of|count of|count)\s+(?:distinct\s+|different\s+|unique\s+)?$")
_ROWS = re.compile(r"\b(?:how many|number of|count of|count)\s+(?:rows|records|data points)\b")
_DESCRIBE = re.compile(
    r"\b(describe|schema|columns?|fields?|what data|which data|what is in|what does .* contain|dataset contain)\b"
)
_DATASET_REF = re.compile(r"\b(dataset|data set|in the data|from the data|structured data|records|rows)\b")
_GROUP_PREFIX = re.compile(r"(?:\b(by|per|each|every|across|which|what|for each|for every|in each|split by)\s+)$")
_RANK_PREFIX = re.compile(
    r"\b(top|bottom|best|worst|highest|lowest|rank|sort|order)(?:\s+\d{1,2})?(?:\s+(?:performing|selling))?"
    r"(?:\s+the)?\s+$"
)
_GRAIN_WORDS = {
    "week": "week",
    "weekly": "week",
    "weeks": "week",
    "month": "month",
    "monthly": "month",
    "months": "month",
    "quarter": "quarter",
    "quarterly": "quarter",
    "quarters": "quarter",
    "year": "year",
    "yearly": "year",
    "annual": "year",
    "annually": "year",
}
_GRAIN_GROUP = re.compile(r"\b(by|per|each|every|which|what|over)\s+(week|month|quarter|year)s?\b")
_RATE_BEFORE = re.compile(r"\d[\d,.]*%?\s+(?:[a-z]+\s+)?$")  # "50 per month", "3 hours per week": a rate


def _grain_group(q: str) -> re.Match[str] | None:
    """!
    @brief A time grouping ("by month", "per week"), ignoring rates that follow a number.
    @param q Lower-case question.
    @return The first grouping match (group 1: prefix word, group 2: grain), or None.
    """
    for match in _GRAIN_GROUP.finditer(q):
        if match.group(1) in {"per", "every"} and _RATE_BEFORE.search(q[: match.start()]):
            continue
        return match
    return None


_GRAIN_ADJ = re.compile(r"\b(weekly|monthly|quarterly|yearly|annual)\b")

_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})
_MONTH_RE = re.compile(r"\b(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\b(?:\s+(\d{4}))?")
_QUARTER_RE = re.compile(
    r"\b(?:q([1-4])|(first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter)(?:\s+(?:of\s+)?(\d{4}))?\b"
)
_HALF_RE = re.compile(r"\b(?:(h1|h2)|(first|second)\s+half)(?:\s+(?:of\s+)?(\d{4}))?\b")
_ISO_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_YEAR = re.compile(r"\b((?:19|20)\d{2})\b")
_ORDINAL = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4}


@dataclass
class Mention:
    """!
    @brief A schema term found in the question, with its character span.
    @par Fields
    - value: The dimension value as written in the data (only for kind "value").
    """

    kind: str  # "measure" | "dimension" | "value"
    name: str  # measure or dimension name
    start: int
    end: int
    value: str | None = None


@dataclass
class DataSignals:
    """!
    @brief Evidence that a question is about the structured dataset rather than the documents.
    @par Fields
    - measure: First measure mentioned.
    - count_target: Dimension being counted, or "rows".
    - anchors: Data-specific cues: dimension values, "by <dimension>", time groupings, in-range periods, "top N".
    - dataset_reference: Phrase referring to the dataset ("in the data", the dataset name, ...).
    - describe: The question asks what the dataset contains.
    """

    measure: str | None = None
    count_target: str | None = None
    anchors: list[str] = field(default_factory=list)
    dataset_reference: str | None = None
    describe: bool = False

    @property
    def strong_cue(self) -> str | None:
        """! @brief The most convincing data cue: the first anchor, else the dataset reference."""
        return self.anchors[0] if self.anchors else self.dataset_reference

    @property
    def is_analytics(self) -> bool:
        """!
        @brief True for a dataset description request, or a measure/count plus an anchor or dataset reference.
        """
        if self.describe and self.dataset_reference:
            return True
        return bool((self.measure or self.count_target) and (self.anchors or self.dataset_reference))


class AnalyticsQueryParser:
    """!
    @brief Turns an English question into an ``AnalyticsQuery`` using the dataset vocabulary.
    @details ``parse`` refuses rather than guesses.
    """

    def __init__(
        self,
        schema: DatasetSchema | None = None,
        dimension_values: dict[str, list[str]] | None = None,
        date_range: tuple[date, date] | None = None,
    ) -> None:
        """!
        @brief Compile the vocabulary: measure, dimension and dimension value terms.
        @details Numeric or single-character dimension values are skipped (too ambiguous).
        @param schema Dataset schema; None means no dataset is loaded (parse() then fails).
        @param dimension_values Distinct values per dimension, matched as filters.
        @param date_range (first, last) date of the data; its last year is the default year.
        """
        self.schema = schema
        self.date_range = date_range
        self.default_year = date_range[1].year if date_range else date.today().year
        self._terms: list[tuple[re.Pattern, str, str, str | None]] = []
        if schema is not None:
            for name, spec in schema.all_measures.items():
                self._add_terms(spec.terms, "measure", name)
            for name, spec in schema.dimensions.items():
                self._add_terms(spec.terms, "dimension", name)
            for dimension, values in (dimension_values or {}).items():
                for value in values:
                    text = str(value).strip()
                    if len(text) >= 2 and not text.replace(".", "").isdigit():
                        self._add_terms([text.lower()], "value", dimension, text)
        self._dataset_name = re.compile(rf"\b{re.escape(schema.name.lower())}\b") if schema and schema.name else None

    def _add_terms(self, terms: list[str], kind: str, name: str, value: str | None = None) -> None:
        """!
        @brief Register whole-word patterns for a field's terms.
        @param terms Lower-case phrases.
        @param kind "measure", "dimension" or "value".
        @param name Measure or dimension name.
        @param value Dimension value (kind "value" only).
        """
        for term in terms:
            pattern = re.compile(rf"(?<![\w-]){re.escape(term)}(?![\w-])")
            self._terms.append((pattern, kind, name, value))

    # ------------------------------------------------------------ matching
    def _mentions(self, q: str) -> list[Mention]:
        """!
        @brief Find non-overlapping schema terms in the question.
        @param q Lower-case question.
        @return Mentions ordered by position.
        """
        found: list[Mention] = []
        for pattern, kind, name, value in self._terms:
            for match in pattern.finditer(q):
                found.append(Mention(kind, name, match.start(), match.end(), value))
        # Longest match wins ("average order value" over "orders", "sales channel" over "sales").
        found.sort(key=lambda m: (-(m.end - m.start), m.start))
        accepted: list[Mention] = []
        for mention in found:
            if all(mention.end <= a.start or mention.start >= a.end for a in accepted):
                accepted.append(mention)
        return sorted(accepted, key=lambda m: m.start)

    @staticmethod
    def _residual(q: str, mentions: list[Mention]) -> str:
        """!
        @brief The question with matched field names blanked out, for detecting operation words.
        @param q Lower-case question.
        @param mentions Matched terms.
        @return The question with each mention replaced by spaces (same length).
        """
        chars = list(q)
        for m in mentions:
            chars[m.start : m.end] = " " * (m.end - m.start)
        return "".join(chars)

    def _in_range(self, period: Period) -> bool:
        """!
        @brief True when a period overlaps the data's date range.
        @param period Period named in the question.
        @return Whether the period overlaps; False when the range is unknown.
        """
        if not self.date_range:
            return False
        return period.start <= self.date_range[1] and period.end >= self.date_range[0]

    # ------------------------------------------------------------ detection
    def data_signals(self, question: str) -> DataSignals:
        """!
        @brief Collect the cues that a question targets the dataset.
        @param question The user's question.
        @return The data signals.
        """
        q = question.lower()
        mentions = self._mentions(q)
        signals = DataSignals()
        signals.measure = next((m.name for m in mentions if m.kind == "measure"), None)
        signals.count_target = self._count_target(q, mentions)
        for m in mentions:
            if m.kind == "value":
                signals.anchors.append(m.value)
            elif m.kind == "dimension" and (
                prefix := _GROUP_PREFIX.search(q[: m.start]) or _RANK_PREFIX.search(q[: m.start])
            ):
                signals.anchors.append(f"{prefix.group(0).strip()} {q[m.start : m.end]}")
        grain = _grain_group(q)
        if grain:
            signals.anchors.append(grain.group(0))
        for period in self._periods(q):
            if self._in_range(period):
                signals.anchors.append(period.label)
        if _TOP_N.search(q):
            signals.anchors.append(_TOP_N.search(q).group(0))
        ref = _DATASET_REF.search(q) or (self._dataset_name.search(q) if self._dataset_name else None)
        signals.dataset_reference = ref.group(0) if ref else None
        signals.describe = bool(_DESCRIBE.search(q))
        return signals

    def looks_like_analytics(self, question: str) -> bool:
        """!
        @brief True when the question should go to the analytics engine.
        @param question The user's question.
        @return DataSignals.is_analytics for the question.
        """
        return self.data_signals(question).is_analytics

    def _count_target(self, q: str, mentions: list[Mention]) -> str | None:
        """!
        @brief What a "how many" question counts.
        @param q Lower-case question.
        @param mentions Matched terms.
        @return "rows", the counted dimension, or None when the question counts nothing.
        """
        if _ROWS.search(q):
            return "rows"
        for m in mentions:
            if m.kind == "dimension" and _COUNT.search(q[: m.start]):
                return m.name
        return None

    # ------------------------------------------------------------- parsing
    def parse(self, question: str) -> AnalyticsQuery:
        """!
        @brief Parse a question into a validated AnalyticsQuery.
        @details Decides in order: describe -> count_distinct -> share -> compare_periods (two periods)
        -> aggregate per period ("average revenue per week") -> trend -> rank -> aggregate.
        @param question The user's question.
        @return The structured query.
        @throws AnalyticsError If no dataset is loaded or no measure can be identified.
        """
        if self.schema is None:
            raise AnalyticsError("No structured dataset is loaded.")
        q = question.lower().strip()
        if (_DESCRIBE.search(q) and _DATASET_REF.search(q)) or q in {"describe", "schema"}:
            return AnalyticsQuery(operation="describe")

        mentions = self._mentions(q)
        residual = self._residual(q, mentions)
        measures = [m.name for m in mentions if m.kind == "measure"]
        filters: dict[str, list[str]] = {}
        for m in mentions:
            if m.kind == "value" and m.value not in filters.setdefault(m.name, []):
                filters[m.name].append(m.value)
        filters = {k: v for k, v in filters.items() if v}

        group_by, rank_target = None, None
        for m in mentions:
            if m.kind == "dimension":
                prefix = _GROUP_PREFIX.search(q[: m.start])
                if prefix:
                    group_by = group_by or m.name
                    if prefix.group(1) in {"which", "what"}:
                        rank_target = m.name
                elif _RANK_PREFIX.search(q[: m.start]):
                    rank_target = rank_target or m.name
        grouped_grain = None  # "by month", "per week": a time series
        if grain_match := _grain_group(q):
            if grain_match.group(1) in {"which", "what"}:
                rank_target = rank_target or _GRAIN_WORDS[grain_match.group(2)]
            else:
                grouped_grain = _GRAIN_WORDS[grain_match.group(2)]
        adjective = _GRAIN_ADJ.search(residual)  # "monthly revenue": a per-period quantity
        adj_grain = _GRAIN_WORDS[adjective.group(1)] if adjective else None
        if group_by is None:
            multi = [dim for dim, values in filters.items() if len(values) >= 2]
            if multi:
                group_by = multi[0]

        periods = self._periods(q)
        start, end = (periods[0].start, periods[0].end) if len(periods) == 1 else (None, None)
        aggregation = next((name for pattern, name in _AGGREGATIONS if pattern.search(residual)), None)
        order = "asc" if _RANK_ASC.search(residual) else "desc"
        top_n = _TOP_N.search(q)
        limit = int(top_n.group(1)) if top_n else 10
        common = {"filters": filters, "start_date": start, "end_date": end}

        count_target = self._count_target(q, mentions)
        if count_target and not (measures and aggregation):
            return AnalyticsQuery(
                operation="count_distinct",
                count_of=None if count_target == "rows" else count_target,
                group_by=group_by if group_by != count_target else None,
                order=order,
                **common,
            )
        if not measures:
            available = ", ".join(spec.label.lower() for spec in self.schema.all_measures.values())
            raise AnalyticsError(f"Could not identify a measure in the question. Available measures: {available}.")
        metric = measures[0]

        if _SHARE.search(residual):
            share_dim = next(iter(filters), None) or group_by
            if share_dim:
                return AnalyticsQuery(operation="share", metric=metric, group_by=share_dim, **common)
        if len(periods) == 2 and (_COMPARE.search(q) or " and " in q):
            return AnalyticsQuery(
                operation="compare_periods",
                metric=metric,
                aggregation=aggregation or "sum",
                periods=periods,
                filters=filters,
            )
        trend_cue = _TREND.search(residual)
        per_grain = grouped_grain if grain_match and grain_match.group(1) in {"per", "each"} else None
        if per_grain and aggregation in {"mean", "median", "max", "min"} and not trend_cue and not rank_target:
            # "average revenue per week": aggregate the weekly totals, not a weekly series
            return AnalyticsQuery(
                operation="aggregate",
                metric=metric,
                aggregation=aggregation,
                per_period=per_grain,
                group_by=group_by,
                **common,
            )
        if (trend_cue or grouped_grain) and not rank_target and not (group_by and not grouped_grain):
            grain = grouped_grain or adj_grain or "month"
            return AnalyticsQuery(operation="trend", metric=metric, aggregation="sum", group_by=grain, **common)
        ranking = rank_target or _RANK_DESC.search(residual) or _RANK_ASC.search(residual)
        if ranking and (target := rank_target or group_by):
            rank_filters = {k: v for k, v in filters.items() if not (k == target and len(v) == 1)}
            return AnalyticsQuery(
                operation="rank",
                metric=metric,
                aggregation=aggregation if aggregation in {"mean", "median"} else "sum",
                per_period=adj_grain if aggregation in {"mean", "median"} and target not in TIME_GRAINS else None,
                group_by=target,
                order=order,
                limit=limit,
                filters=rank_filters,
                start_date=start,
                end_date=end,
            )
        if ranking:
            aggregation = aggregation or ("min" if order == "asc" else "max")
        if adj_grain and aggregation in {None, "sum"} and not group_by:
            return AnalyticsQuery(operation="trend", metric=metric, aggregation="sum", group_by=adj_grain, **common)
        return AnalyticsQuery(
            operation="aggregate",
            metric=metric,
            aggregation=aggregation or "sum",
            per_period=adj_grain if aggregation not in {None, "sum"} else None,
            group_by=group_by,
            **common,
        )

    # ------------------------------------------------------------- periods
    def _periods(self, q: str) -> list[Period]:
        """!
        @brief Time periods named in the question: quarters, halves, months, an ISO date range, years.
        @details A missing year defaults to the data's last year; "may" without a year is ignored;
        years inside an already matched span are skipped; duplicate labels are dropped.
        @param q Lower-case question.
        @return Periods in order of appearance.
        """
        found: list[tuple[int, Period]] = []
        taken: list[tuple[int, int]] = []

        def add(start: int, end: int, period: Period) -> None:
            """!
            @brief Record a period and mark its span as taken.
            @param start Start offset of the match.
            @param end End offset of the match.
            @param period The period.
            """
            taken.append((start, end))
            if all(p.label != period.label for _, p in found):
                found.append((start, period))

        for match in _QUARTER_RE.finditer(q):
            quarter = int(match.group(1)) if match.group(1) else _ORDINAL[match.group(2)]
            year = int(match.group(3)) if match.group(3) else self.default_year
            first_month = 3 * (quarter - 1) + 1
            last_day = calendar.monthrange(year, first_month + 2)[1]
            add(
                match.start(),
                match.end(),
                Period(
                    label=f"Q{quarter} {year}",
                    start=date(year, first_month, 1),
                    end=date(year, first_month + 2, last_day),
                ),
            )
        for match in _HALF_RE.finditer(q):
            half = 1 if (match.group(1) == "h1" or match.group(2) == "first") else 2
            year = int(match.group(3)) if match.group(3) else self.default_year
            start, end = (date(year, 1, 1), date(year, 6, 30)) if half == 1 else (date(year, 7, 1), date(year, 12, 31))
            add(match.start(), match.end(), Period(label=f"H{half} {year}", start=start, end=end))
        for match in _MONTH_RE.finditer(q):
            word = match.group(1)
            if word == "may" and not match.group(2):
                continue  # usually the modal verb unless followed by a year
            month = _MONTHS[word]
            year = int(match.group(2)) if match.group(2) else self.default_year
            last_day = calendar.monthrange(year, month)[1]
            add(
                match.start(),
                match.end(),
                Period(
                    label=f"{calendar.month_name[month]} {year}",
                    start=date(year, month, 1),
                    end=date(year, month, last_day),
                ),
            )
        dates = [(m.start(), date.fromisoformat(m.group(1))) for m in _ISO_DATE.finditer(q) if _valid_iso(m.group(1))]
        taken.extend((pos, pos + 10) for pos, _ in dates)
        if len(dates) >= 2:
            (pos, a), (_, b) = sorted(dates[:2], key=lambda item: item[1])
            add(pos, pos + 10, Period(label=f"{a} to {b}", start=a, end=b))
        for match in _YEAR.finditer(q):
            if any(s <= match.start() < e for s, e in taken):
                continue
            year = int(match.group(1))
            add(match.start(), match.end(), Period(label=str(year), start=date(year, 1, 1), end=date(year, 12, 31)))
        return [period for _, period in sorted(found, key=lambda item: item[0])]


def _valid_iso(text: str) -> bool:
    """!
    @brief True when text is a valid ISO date (e.g. rejects 2024-02-30).
    @param text "YYYY-MM-DD" string.
    @return Whether it parses.
    """
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return True


__all__ = ["AnalyticsQueryParser", "DataSignals", "TIME_GRAINS"]
