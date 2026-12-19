"""Standard ranked-retrieval metrics (binary relevance)."""

from __future__ import annotations

from collections.abc import Sequence


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of the top-k slots filled with relevant items (denominator is k)."""
    if k <= 0:
        return 0.0
    return sum(1 for item in retrieved[:k] if item in relevant) / k


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of all relevant items that appear in the top k."""
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant item (0 if none). Averaged over queries this is MRR."""
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def hit_rate_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """1 if at least one relevant item is in the top k, else 0."""
    return 1.0 if set(retrieved[:k]) & relevant else 0.0


def retrieval_scores(retrieved: Sequence[str], relevant: set[str], k: int) -> dict[str, float]:
    return {
        f"precision@{k}": precision_at_k(retrieved, relevant, k),
        f"recall@{k}": recall_at_k(retrieved, relevant, k),
        "mrr": reciprocal_rank(retrieved, relevant),
        f"hit_rate@{k}": hit_rate_at_k(retrieved, relevant, k),
    }


def mean_scores(rows: list[dict[str, float | None]]) -> dict[str, float]:
    """Mean of each metric over the rows where it was calculated (missing and ``None`` values are skipped)."""
    keys = dict.fromkeys(key for row in rows for key in row)
    means = {}
    for key in keys:
        values = [row[key] for row in rows if row.get(key) is not None]
        if values:
            means[key] = round(sum(values) / len(values), 4)
    return means
