"""Reference answers for the analytics evaluation questions on the bundled retail sales dataset.

Each function computes its answer with plain pandas, independently of the analytics engine, so
the expected values in ``analytics_questions.json`` can be reproduced and the engine can be
checked against them. Ratios are sum(numerator) / sum(denominator), matching the dataset schema.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

Answer = tuple[float, str | None]  # (value, label for "which ..." questions)


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df["profit"] = df["revenue"] - df["cost"]
    return df


def _between(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]


def a01(df: pd.DataFrame) -> Answer:
    return round(_between(df, "2025-01-01", "2025-12-31")["revenue"].sum(), 2), None


def a02(df: pd.DataFrame) -> Answer:
    by_region = df.groupby("region")["profit"].sum()
    return round(by_region.max(), 2), by_region.idxmax()


def a03(df: pd.DataFrame) -> Answer:
    online = df[df["channel"] == "Online"]
    return round(online["orders"].sum() / online["sessions"].sum() * 100, 2), None


def a04(df: pd.DataFrame) -> Answer:
    return round(df.loc[df["category"] == "Electronics", "revenue"].sum() / df["revenue"].sum() * 100, 2), None


def a05(df: pd.DataFrame) -> Answer:
    q3 = _between(df, "2025-07-01", "2025-09-30")["units_sold"].sum()
    q4 = _between(df, "2025-10-01", "2025-12-31")["units_sold"].sum()
    return float(q4 - q3), None


def a06(df: pd.DataFrame) -> Answer:
    enterprise = df[df["customer_segment"] == "Enterprise"]
    return round(enterprise["revenue"].sum() / enterprise["orders"].sum(), 2), None


def a07(df: pd.DataFrame) -> Answer:
    sums = df.groupby("category")[["profit", "revenue"]].sum()
    margin = sums["profit"] / sums["revenue"] * 100
    return round(margin.min(), 2), margin.idxmin()


def a08(df: pd.DataFrame) -> Answer:
    return float(df["product"].nunique()), None


def a09(df: pd.DataFrame) -> Answer:
    march = _between(df, "2025-03-01", "2025-03-31")
    return float(march.loc[march["product"] == "Laptop", "units_sold"].sum()), None


def a10(df: pd.DataFrame) -> Answer:
    by_month = df.groupby(df["date"].dt.strftime("%Y-%m"))["revenue"].sum()
    return round(by_month.max(), 2), by_month.idxmax()


def a11(df: pd.DataFrame) -> Answer:
    year = _between(df, "2025-01-01", "2025-12-31")
    return round(year.groupby(year["date"].dt.strftime("%Y-%m"))["revenue"].sum().mean(), 2), None


def a12(df: pd.DataFrame) -> Answer:
    sums = df.groupby("customer_segment")[["revenue", "orders"]].sum()
    aov = sums["revenue"] / sums["orders"]
    return round(aov.max(), 2), aov.idxmax()


def a13(df: pd.DataFrame) -> Answer:
    december = _between(df, "2025-12-01", "2025-12-31")
    return float(december.loc[december["region"] == "North", "orders"].sum()), None


def a14(df: pd.DataFrame) -> Answer:
    q2 = _between(df, "2025-04-01", "2025-06-30")
    store = q2[q2["channel"] == "In-Store"]
    return round(store["profit"].sum() / store["revenue"].sum() * 100, 2), None


REFERENCE: dict[str, Callable[[pd.DataFrame], Answer]] = {
    "A01": a01,
    "A02": a02,
    "A03": a03,
    "A04": a04,
    "A05": a05,
    "A06": a06,
    "A07": a07,
    "A08": a08,
    "A09": a09,
    "A10": a10,
    "A11": a11,
    "A12": a12,
    "A13": a13,
    "A14": a14,
}
