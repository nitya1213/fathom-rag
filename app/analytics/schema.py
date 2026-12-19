"""Dataset schema: which columns are dimensions, measures and derived measures.

A schema is read from an optional sidecar file ``<dataset>.schema.json`` next to the CSV. Without
one, it is inferred from the data: a date column, low-cardinality text columns as dimensions and
numeric columns as measures. Nothing about a particular business domain is hardcoded; the
analytics engine and parser work from this description only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pandas as pd

from app.core.exceptions import AnalyticsError

MAX_DIMENSION_VALUES = 200
_UNITS = {"currency", "percent", "count", "units", "number"}


def _words(name: str) -> str:
    return re.sub(r"[_\-]+", " ", name).strip().lower()


def _default_synonyms(name: str) -> list[str]:
    base = _words(name)
    variants = {base}
    if not base.endswith("s"):
        variants.add(base + "s")
    elif len(base) > 3:
        variants.add(base[:-1])
    return sorted(variants)


@dataclass
class FieldSpec:
    name: str
    label: str
    synonyms: list[str] = field(default_factory=list)
    unit: str = "number"
    description: str = ""

    @property
    def terms(self) -> list[str]:
        """All lower-case phrases that refer to this field."""
        terms = {_words(self.name), self.label.lower(), *(s.lower() for s in self.synonyms)}
        terms.update(_default_synonyms(self.name))
        return sorted(t for t in terms if t)


@dataclass
class DerivedMeasure(FieldSpec):
    kind: Literal["difference", "ratio"] = "ratio"
    left: str = ""  # minuend or numerator
    right: str = ""  # subtrahend or denominator

    @property
    def additive(self) -> bool:
        return self.kind == "difference"


@dataclass
class DatasetSchema:
    """Which columns are the date, dimensions, measures and derived measures, plus their synonyms."""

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
        return {**self.measures, **self.derived}

    def measure(self, name: str) -> FieldSpec:
        spec = self.all_measures.get(name)
        if spec is None:
            raise AnalyticsError(f"Unknown measure '{name}'. Available: {sorted(self.all_measures)}")
        return spec

    def dimension(self, name: str) -> FieldSpec:
        spec = self.dimensions.get(name)
        if spec is None:
            raise AnalyticsError(f"Unknown dimension '{name}'. Available: {sorted(self.dimensions)}")
        return spec

    def to_dict(self) -> dict:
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
    return dataset_path.with_name(f"{dataset_path.stem}.schema.json")


def _spec(name: str, raw: dict) -> FieldSpec:
    unit = raw.get("unit", "number")
    return FieldSpec(
        name=name,
        label=raw.get("label") or _words(name).capitalize(),
        synonyms=list(raw.get("synonyms", [])),
        unit=unit if unit in _UNITS else "number",
        description=raw.get("description", ""),
    )


def load_schema(dataset_path: Path, df: pd.DataFrame) -> DatasetSchema:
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
    sample = series.dropna().astype(str).head(200)
    if sample.empty:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="ISO8601")
    return parsed.notna().mean() >= 0.95


def _validate(schema: DatasetSchema, df: pd.DataFrame) -> None:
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
