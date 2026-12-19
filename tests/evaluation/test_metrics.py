"""!
@file test_metrics.py
@brief Retrieval and answer metric definitions.
@author nitya
"""

from __future__ import annotations

import pytest

from app.evaluation.answer_metrics import citation_correctness, keyword_recall
from app.evaluation.retrieval_metrics import (
    hit_rate_at_k,
    mean_scores,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    retrieval_scores,
)

RETRIEVED = ["a", "x", "b", "y", "z"]
RELEVANT = {"a", "b", "c"}


def test_precision_recall_mrr_hit():
    """! @brief precision@k, recall@k, reciprocal rank and hit rate@k on a fixed ranking."""
    assert precision_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(2 / 5)
    assert precision_at_k(RETRIEVED, RELEVANT, 1) == 1.0
    assert recall_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(2 / 3)
    assert reciprocal_rank(["x", "y", "b"], RELEVANT) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x"], RELEVANT) == 0.0
    assert hit_rate_at_k(["x", "y", "b"], RELEVANT, 2) == 0.0
    assert hit_rate_at_k(["x", "y", "b"], RELEVANT, 3) == 1.0


def test_precision_with_fewer_results_than_k_uses_k():
    """! @brief precision@k divides by k even when fewer than k results are returned."""
    assert precision_at_k(["a"], RELEVANT, 5) == pytest.approx(1 / 5)


def test_duplicate_retrievals_are_not_double_counted():
    """! @brief A relevant id retrieved several times counts once for recall."""
    assert recall_at_k(["a", "a", "a"], RELEVANT, 3) == pytest.approx(1 / 3)


def test_retrieval_scores_and_mean():
    """! @brief retrieval_scores() returns all four metrics and mean_scores() averages them per key."""
    s1 = retrieval_scores(["a"], {"a"}, 1)
    s2 = retrieval_scores(["x"], {"a"}, 1)
    assert s1 == {"precision@1": 1.0, "recall@1": 1.0, "mrr": 1.0, "hit_rate@1": 1.0}
    assert mean_scores([s1, s2]) == {"precision@1": 0.5, "recall@1": 0.5, "mrr": 0.5, "hit_rate@1": 0.5}


def test_answer_metrics():
    """! @brief keyword_recall() and citation_correctness(), which is None when nothing is cited."""
    assert keyword_recall("Paid on Wednesday via bank", ["wednesday", "bank", "cash"]) == pytest.approx(2 / 3)
    assert citation_correctness(["1", "2"], {"1"}) == pytest.approx(0.5)
    assert citation_correctness([], {"1"}) is None  # undefined when nothing is cited
