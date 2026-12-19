"""!
@file retrieval_metrics.py
@brief Standard ranked-retrieval metrics (binary relevance).
@author nitya
"""

from __future__ import annotations

from collections.abc import Sequence


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """!
    @brief Precision at k: share of the top-k slots filled with relevant items (denominator is k).
    @param retrieved Retrieved ids in rank order.
    @param relevant Ids judged relevant.
    @param k Cut-off rank.
    @return Precision in [0, 1]; 0 when k <= 0.
    """
    if k <= 0:
        return 0.0
    return sum(1 for item in retrieved[:k] if item in relevant) / k


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """!
    @brief Recall at k: share of all relevant items that appear in the top k.
    @param retrieved Retrieved ids in rank order.
    @param relevant Ids judged relevant.
    @param k Cut-off rank.
    @return Recall in [0, 1]; 0 when there are no relevant items.
    """
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    """!
    @brief 1 / rank of the first relevant item (0 if none). Averaged over queries this is MRR.
    @param retrieved Retrieved ids in rank order.
    @param relevant Ids judged relevant.
    @return The reciprocal rank.
    """
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def hit_rate_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """!
    @brief Hit rate at k: 1 if at least one relevant item is in the top k, else 0.
    @param retrieved Retrieved ids in rank order.
    @param relevant Ids judged relevant.
    @param k Cut-off rank.
    @return 1.0 or 0.0.
    """
    return 1.0 if set(retrieved[:k]) & relevant else 0.0


def retrieval_scores(retrieved: Sequence[str], relevant: set[str], k: int) -> dict[str, float]:
    """!
    @brief All retrieval metrics for one query.
    @param retrieved Retrieved ids in rank order.
    @param relevant Ids judged relevant.
    @param k Cut-off rank.
    @return ``precision at k``, ``recall at k``, ``mrr`` and ``hit_rate@k``.
    """
    return {
        f"precision@{k}": precision_at_k(retrieved, relevant, k),
        f"recall@{k}": recall_at_k(retrieved, relevant, k),
        "mrr": reciprocal_rank(retrieved, relevant),
        f"hit_rate@{k}": hit_rate_at_k(retrieved, relevant, k),
    }


def mean_scores(rows: list[dict[str, float | None]]) -> dict[str, float]:
    """!
    @brief Mean of each metric over the rows where it was calculated (missing and ``None`` values are skipped).
    @param rows One metrics dict per question.
    @return Mean per metric, rounded to 4 decimals (metrics never calculated are left out).
    """
    keys = dict.fromkeys(key for row in rows for key in row)
    means = {}
    for key in keys:
        values = [row[key] for row in rows if row.get(key) is not None]
        if values:
            means[key] = round(sum(values) / len(values), 4)
    return means
