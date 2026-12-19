"""!
@file analytics_reference.py
@brief Reference answers for the analytics evaluation questions on the bundled retail sales dataset.
@details
Each function computes its answer with plain pandas, independently of the analytics engine, so
the expected values in ``analytics_questions.json`` can be reproduced and the engine can be
checked against them. Ratios are sum(numerator) / sum(denominator), matching the dataset schema.
Function aNN answers question ANN; REFERENCE maps question ids to these functions.
@author nitya
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

Answer = tuple[float, str | None]  # (value, label for "which ..." questions)


def load(path: Path) -> pd.DataFrame:
    """!
    @brief Load the retail sales CSV and add the derived profit column (revenue - cost).
    @param path Path to the CSV file.
    @return The dataset with "date" parsed as datetime.
    """
    df = pd.read_csv(path, parse_dates=["date"])
    df["profit"] = df["revenue"] - df["cost"]
    return df


def _between(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """!
    @brief Rows whose date lies in [start, end], both ends inclusive.
    @param df The dataset.
    @param start First day, ISO date string.
    @param end Last day, ISO date string.
    @return The filtered rows.
    """
    return df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]


def a01(df: pd.DataFrame) -> Answer:
    """!
    @brief A01: total revenue in 2025.
    @param df The dataset.
    @return (revenue, None).
    """
    return round(_between(df, "2025-01-01", "2025-12-31")["revenue"].sum(), 2), None


def a02(df: pd.DataFrame) -> Answer:
    """!
    @brief A02: region with the highest total profit.
    @param df The dataset.
    @return (profit, region).
    """
    by_region = df.groupby("region")["profit"].sum()
    return round(by_region.max(), 2), by_region.idxmax()


def a03(df: pd.DataFrame) -> Answer:
    """!
    @brief A03: conversion rate of the Online channel, sum(orders) / sum(sessions) in percent.
    @param df The dataset.
    @return (rate in %, None).
    """
    online = df[df["channel"] == "Online"]
    return round(online["orders"].sum() / online["sessions"].sum() * 100, 2), None


def a04(df: pd.DataFrame) -> Answer:
    """!
    @brief A04: share of total revenue from the Electronics category, in percent.
    @param df The dataset.
    @return (share in %, None).
    """
    return round(df.loc[df["category"] == "Electronics", "revenue"].sum() / df["revenue"].sum() * 100, 2), None


def a05(df: pd.DataFrame) -> Answer:
    """!
    @brief A05: units sold in Q4 2025 compared with Q3 2025.
    @param df The dataset.
    @return (Q4 units - Q3 units, None).
    """
    q3 = _between(df, "2025-07-01", "2025-09-30")["units_sold"].sum()
    q4 = _between(df, "2025-10-01", "2025-12-31")["units_sold"].sum()
    return float(q4 - q3), None


def a06(df: pd.DataFrame) -> Answer:
    """!
    @brief A06: average order value for Enterprise customers, sum(revenue) / sum(orders).
    @param df The dataset.
    @return (average order value, None).
    """
    enterprise = df[df["customer_segment"] == "Enterprise"]
    return round(enterprise["revenue"].sum() / enterprise["orders"].sum(), 2), None


def a07(df: pd.DataFrame) -> Answer:
    """!
    @brief A07: product category with the lowest profit margin, sum(profit) / sum(revenue) in percent.
    @param df The dataset.
    @return (margin in %, category).
    """
    sums = df.groupby("category")[["profit", "revenue"]].sum()
    margin = sums["profit"] / sums["revenue"] * 100
    return round(margin.min(), 2), margin.idxmin()


def a08(df: pd.DataFrame) -> Answer:
    """!
    @brief A08: number of distinct products.
    @param df The dataset.
    @return (count, None).
    """
    return float(df["product"].nunique()), None


def a09(df: pd.DataFrame) -> Answer:
    """!
    @brief A09: total units of Laptop sold in March 2025.
    @param df The dataset.
    @return (units, None).
    """
    march = _between(df, "2025-03-01", "2025-03-31")
    return float(march.loc[march["product"] == "Laptop", "units_sold"].sum()), None


def a10(df: pd.DataFrame) -> Answer:
    """!
    @brief A10: month (YYYY-MM) with the highest total revenue.
    @param df The dataset.
    @return (revenue, month).
    """
    by_month = df.groupby(df["date"].dt.strftime("%Y-%m"))["revenue"].sum()
    return round(by_month.max(), 2), by_month.idxmax()


def a11(df: pd.DataFrame) -> Answer:
    """!
    @brief A11: average monthly revenue in 2025 (revenue summed per month, then averaged).
    @param df The dataset.
    @return (average monthly revenue, None).
    """
    year = _between(df, "2025-01-01", "2025-12-31")
    return round(year.groupby(year["date"].dt.strftime("%Y-%m"))["revenue"].sum().mean(), 2), None


def a12(df: pd.DataFrame) -> Answer:
    """!
    @brief A12: customer segment with the highest average order value.
    @param df The dataset.
    @return (average order value, segment).
    """
    sums = df.groupby("customer_segment")[["revenue", "orders"]].sum()
    aov = sums["revenue"] / sums["orders"]
    return round(aov.max(), 2), aov.idxmax()


def a13(df: pd.DataFrame) -> Answer:
    """!
    @brief A13: total orders in the North region in December 2025.
    @param df The dataset.
    @return (orders, None).
    """
    december = _between(df, "2025-12-01", "2025-12-31")
    return float(december.loc[december["region"] == "North", "orders"].sum()), None


def a14(df: pd.DataFrame) -> Answer:
    """!
    @brief A14: profit margin of the In-Store channel in Q2 2025, in percent.
    @param df The dataset.
    @return (margin in %, None).
    """
    q2 = _between(df, "2025-04-01", "2025-06-30")
    store = q2[q2["channel"] == "In-Store"]
    return round(store["profit"].sum() / store["revenue"].sum() * 100, 2), None


## Question id (A01..A14) -> function computing its reference answer.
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
