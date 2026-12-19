"""!
@file schema.py
@brief Dataset schema: which columns are dimensions, measures and derived measures.
@details

A schema is read from an optional sidecar file ``<dataset>.schema.json`` next to the CSV. Without
one, it is inferred from the data: a date column, low-cardinality text columns as dimensions and
numeric columns as measures. Nothing about a particular business domain is hardcoded; the
analytics engine and parser work from this description only.
@author nitya
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pandas as pd

from app.core.exceptions import AnalyticsError

## Text columns with more distinct values than this are not inferred as dimensions.
MAX_DIMENSION_VALUES = 200
_UNITS = {"currency", "percent", "count", "units", "number"}


def _words(name: str) -> str:
    """!
    @brief Column name to lower-case words ("net_sales" -> "net sales").
    @param name Column name.
    @return The words.
    """
    return re.sub(r"[_\-]+", " ", name).strip().lower()


def _default_synonyms(name: str) -> list[str]:
    """!
    @brief Singular and plural forms of a column name.
    @param name Column name.
    @return Sorted variants, e.g. ["region", "regions"].
    """
    base = _words(name)
    variants = {base}
    if not base.endswith("s"):
        variants.add(base + "s")
    elif len(base) > 3:
        variants.add(base[:-1])
    return sorted(variants)


@dataclass
class FieldSpec:
    """!
    @brief Description of one dataset column (dimension or measure).
    @par Fields
    - synonyms: Extra phrases users may use for the field.
    - unit: One of currency, percent, count, units, number; used for formatting.
    """

    name: str
    label: str
    synonyms: list[str] = field(default_factory=list)
    unit: str = "number"
    description: str = ""

    @property
    def terms(self) -> list[str]:
        """!
        @brief All lower-case phrases that refer to this field.
        @return Sorted name words, label, synonyms and singular/plural variants.
        """
        terms = {_words(self.name), self.label.lower(), *(s.lower() for s in self.synonyms)}
        terms.update(_default_synonyms(self.name))
        return sorted(t for t in terms if t)


@dataclass
class DerivedMeasure(FieldSpec):
    """!
    @brief A measure computed from two other measures: left - right (difference) or left / right (ratio).
    """

    kind: Literal["difference", "ratio"] = "ratio"
    left: str = ""  # minuend or numerator
    right: str = ""  # subtrahend or denominator

    @property
    def additive(self) -> bool:
        """! @brief True for differences, which can be summed across rows; ratios cannot."""
        return self.kind == "difference"


@dataclass
class DatasetSchema:
    """!
    @brief Which columns are the date, dimensions, measures and derived measures, plus their synonyms.
    @par Fields
    - granularity: What one row represents (e.g. "record", "daily store sales").
    - synthetic: True when the data is generated sample data.
    - source: "file" when read from a sidecar schema, "inferred" when derived from the data.
    """

    name: str
    description: str
    date_column: str | None
    granularity: str
    dimensions: dict[str, FieldSpec]
    measures: dict[str, FieldSpec]
    derived: dict[str, DerivedMeasure] = field(default_factory=dict)
    synthetic: bool = False
    source: Literal["file", "inferred"] = "inferred"

    @property
    def all_measures(self) -> dict[str, FieldSpec]:
        """! @brief Base and derived measures by name."""
        return {**self.measures, **self.derived}

    def measure(self, name: str) -> FieldSpec:
        """!
        @brief Look up a base or derived measure.
        @param name Measure name.
        @return The measure spec.
        @throws AnalyticsError If the measure does not exist.
        """
        spec = self.all_measures.get(name)
        if spec is None:
            raise AnalyticsError(f"Unknown measure '{name}'. Available: {sorted(self.all_measures)}")
        return spec

    def dimension(self, name: str) -> FieldSpec:
        """!
        @brief Look up a dimension.
        @param name Dimension name.
        @return The dimension spec.
        @throws AnalyticsError If the dimension does not exist.
        """
        spec = self.dimensions.get(name)
        if spec is None:
            raise AnalyticsError(f"Unknown dimension '{name}'. Available: {sorted(self.dimensions)}")
        return spec

    def to_dict(self) -> dict:
        """!
        @brief Serialise the schema for the API and UI.
        @return Dict with name, description, date column, granularity, source, dimensions and measures.
        """
        return {
            "name": self.name,
            "description": self.description,
            "date_column": self.date_column,
            "granularity": self.granularity,
            "source": self.source,
            "dimensions": [{"name": d.name, "label": d.label} for d in self.dimensions.values()],
            "measures": [
                {
                    "name": m.name,
                    "label": m.label,
                    "unit": m.unit,
                    "type": m.kind if isinstance(m, DerivedMeasure) else "base",
                }
                for m in self.all_measures.values()
            ],
        }


def schema_path_for(dataset_path: Path) -> Path:
    """!
    @brief Sidecar schema path for a dataset.
    @param dataset_path Path of the CSV.
    @return {dataset}.schema.json next to the CSV.
    """
    return dataset_path.with_name(f"{dataset_path.stem}.schema.json")


def _spec(name: str, raw: dict) -> FieldSpec:
    """!
    @brief Build a FieldSpec from a sidecar schema entry.
    @param name Column name.
    @param raw Entry with optional label, synonyms, unit and description; unknown units become "number".
    @return The field spec.
    """
    unit = raw.get("unit", "number")
    return FieldSpec(
        name=name,
        label=raw.get("label") or _words(name).capitalize(),
        synonyms=list(raw.get("synonyms", [])),
        unit=unit if unit in _UNITS else "number",
        description=raw.get("description", ""),
    )


def load_schema(dataset_path: Path, df: pd.DataFrame) -> DatasetSchema:
    """!
    @brief Load the sidecar schema for a dataset, or infer one when there is no sidecar file.
    @param dataset_path Path of the CSV.
    @param df The loaded data, used to infer or validate the schema.
    @return The dataset schema.
    @throws AnalyticsError If the sidecar is invalid JSON, has an unsupported derived type or does not match the data.
    """
    path = schema_path_for(dataset_path)
    if not path.exists():
        return infer_schema(dataset_path.stem, df)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalyticsError(f"Schema file {path.name} is not valid JSON: {exc}") from exc

    dimensions = {name: _spec(name, spec) for name, spec in raw.get("dimensions", {}).items()}
    measures = {name: _spec(name, spec) for name, spec in raw.get("measures", {}).items()}
    derived: dict[str, DerivedMeasure] = {}
    for name, spec in raw.get("derived_measures", {}).items():
        base = _spec(name, spec)
        kind = spec.get("type")
        if kind == "difference":
            left, right = spec.get("minuend", ""), spec.get("subtrahend", "")
        elif kind == "ratio":
            left, right = spec.get("numerator", ""), spec.get("denominator", "")
        else:
            raise AnalyticsError(f"Derived measure '{name}' has unsupported type '{kind}'.")
        derived[name] = DerivedMeasure(**base.__dict__, kind=kind, left=left, right=right)

    schema = DatasetSchema(
        name=raw.get("name") or _words(dataset_path.stem).title(),
        description=raw.get("description", ""),
        date_column=raw.get("date_column"),
        granularity=raw.get("granularity", "record"),
        dimensions=dimensions,
        measures=measures,
        derived=derived,
        synthetic=bool(raw.get("synthetic", True)),
        source="file",
    )
    _validate(schema, df)
    return schema


def infer_schema(name: str, df: pd.DataFrame) -> DatasetSchema:
    """!
    @brief Infer a schema from the data.
    @details Date column: the first datetime column, else a text column named "*date*" or holding ISO
    dates. Numeric non-id columns become measures; text columns with at most MAX_DIMENSION_VALUES
    distinct values become dimensions.
    @param name Dataset name (file stem).
    @param df The data.
    @return The inferred schema.
    """
    date_column = next((c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])), None)
    if date_column is None:
        text_columns = [c for c in df.columns if df[c].dtype == object]
        named = [c for c in text_columns if "date" in c.lower()]
        date_column = next(iter(named), None) or next((c for c in text_columns if _looks_like_dates(df[c])), None)
    dimensions: dict[str, FieldSpec] = {}
    measures: dict[str, FieldSpec] = {}
    for column in df.columns:
        if column == date_column:
            continue
        series = df[column]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            if column.lower().endswith("_id") or column.lower() == "id":
                continue
            measures[column] = FieldSpec(column, _words(column).capitalize())
        elif series.nunique(dropna=True) <= MAX_DIMENSION_VALUES:
            dimensions[column] = FieldSpec(column, _words(column).capitalize())
    return DatasetSchema(
        name=_words(name).title(),
        description=f"Inferred schema for {name}: {len(dimensions)} dimensions, {len(measures)} measures.",
        date_column=date_column,
        granularity="record",
        dimensions=dimensions,
        measures=measures,
    )


def _looks_like_dates(series: pd.Series) -> bool:
    """!
    @brief True when at least 95% of the first 200 non-null values parse as ISO-8601 dates.
    @param series A text column.
    @return Whether the column holds dates.
    """
    sample = series.dropna().astype(str).head(200)
    if sample.empty:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="ISO8601")
    return parsed.notna().mean() >= 0.95


def _validate(schema: DatasetSchema, df: pd.DataFrame) -> None:
    """!
    @brief Check that a sidecar schema matches the data.
    @param schema The loaded schema.
    @param df The data.
    @throws AnalyticsError If columns are missing, or a derived measure refers to an unknown measure,
    to itself, or to a ratio.
    """
    columns = set(df.columns)
    missing = [c for c in [*schema.dimensions, *schema.measures] if c not in columns]
    if schema.date_column and schema.date_column not in columns:
        missing.append(schema.date_column)
    if missing:
        raise AnalyticsError(f"Schema refers to columns that are not in the dataset: {missing}")
    for name, measure in schema.derived.items():
        for operand in (measure.left, measure.right):
            if operand not in schema.measures and operand not in schema.derived:
                raise AnalyticsError(f"Derived measure '{name}' refers to unknown measure '{operand}'.")
            if operand == name:
                raise AnalyticsError(f"Derived measure '{name}' refers to itself.")
            if operand in schema.derived and not schema.derived[operand].additive:
                raise AnalyticsError(f"Derived measure '{name}' cannot be built from the ratio '{operand}'.")
