"""!
@file test_evaluation_runner.py
@brief Evaluation dataset integrity and the end-to-end evaluation runner (offline embeddings).
@author nitya
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter

import pytest

from app.api.dependencies import AppContainer
from app.core.config import PROJECT_ROOT
from app.core.exceptions import ValidationError
from app.evaluation.dataset import CATEGORY_COUNTS, MULTI_SOURCE_CATEGORIES, load_eval_dataset, plain
from app.evaluation.evaluation_runner import render_markdown_report
from tests.conftest import SAMPLE_DIR


@pytest.fixture(scope="module")
def dataset():
    """! @brief The evaluation dataset loaded once per module."""
    return load_eval_dataset(PROJECT_ROOT / "data" / "evaluation_dataset" / "eval_questions.json", PROJECT_ROOT)


def test_dataset_has_the_required_distribution(dataset):
    """! @brief The dataset has 80 unique questions with the required category, multi-source and analytics counts."""
    assert len(dataset.questions) == 80
    assert Counter(q.category for q in dataset.questions) == Counter(CATEGORY_COUNTS)
    assert len({q.id for q in dataset.questions}) == 80
    assert sum(len(q.relevant_document_ids) > 1 for q in dataset.questions) >= 20
    assert sum(len(q.relevant_chunk_ids) > 1 for q in dataset.questions) >= 10
    assert sum(q.is_analytics for q in dataset.questions) >= 5 and len(dataset.analytics) >= 10


def test_every_reference_resolves_and_evidence_is_verbatim(dataset):
    """! @brief Every referenced document exists and every text evidence quote appears verbatim in its document."""
    for doc_id, meta in dataset.documents.items():
        assert (SAMPLE_DIR / meta["file"]).exists(), doc_id
    texts = {
        doc_id: plain((SAMPLE_DIR / meta["file"]).read_text(encoding="utf-8"))
        for doc_id, meta in dataset.documents.items()
        if not meta["file"].endswith(".pdf")
    }
    for q in dataset.questions:
        assert set(q.relevant_document_ids) <= set(dataset.documents), q.id
        assert q.evidence_documents == set(q.relevant_document_ids), q.id
        for item in q.evidence:
            if item.doc_id in texts:  # PDF evidence is checked against extracted text by the validator
                assert plain(item.text) in texts[item.doc_id], (q.id, item.text)
        if q.category in MULTI_SOURCE_CATEGORIES:
            assert len(q.relevant_document_ids) >= 2, q.id


def test_unanswerable_questions_state_the_expected_behaviour(dataset):
    """! @brief The 5 unanswerable questions have no evidence and state the expected refusal."""
    unanswerable = [q for q in dataset.questions if not q.answerable]
    assert len(unanswerable) == 5
    for q in unanswerable:
        assert not q.relevant_document_ids and not q.evidence
        assert "sufficient" in (q.expected_behavior or "").lower()


def test_validation_script_passes():
    """! @brief scripts/validate_eval_dataset.py exits 0 and prints 'Validation passed.'."""
    result = subprocess.run(
        [sys.executable, "scripts/validate_eval_dataset.py"], cwd=PROJECT_ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Validation passed." in result.stdout


def test_runner_produces_bounded_metrics_and_saves_report(loaded_container: AppContainer):
    """!
    @brief A run returns metrics in [0, 1] for every configuration, correct analytics answers, and saves JSON,
           Markdown and database records.
    """
    categories = ["factual", "multi_document", "analytical", "unanswerable"]
    report = loaded_container.evaluation.run(k=5, include_answers=True, categories=categories)
    assert report["dataset"]["questions"] == 15 + 15 + 10 + 5
    assert report["corpus"]["missing_manifest_documents"] == []
    assert set(report["retrieval"]) == {
        "v1_semantic",
        "bm25_keyword",
        "hybrid_rrf",
        "hybrid_rrf_rerank",
        "graph_hybrid",
        "graph_hybrid_rerank",
    }
    document_questions = report["dataset"]["document_questions"]
    for config in report["retrieval"].values():
        assert config["questions_evaluated"] == document_questions
        assert all(0.0 <= value <= 1.0 for value in config["metrics"].values())
        assert set(config["by_category"]) == {"factual", "multi_document", "analytical"}
        assert sum(group["questions"] for group in config["by_domain"].values()) == document_questions
    for config in report["answers"].values():
        assert config["questions_evaluated"] == report["dataset"]["questions"]
        assert all(0.0 <= value <= 1.0 for value in config["metrics"].values() if value is not None)
        assert config["metrics"]["analytics_accuracy"] is not None
        assert set(config["by_category"]) == set(categories)
    analytics_rows = [r for r in report["answers"]["v2_advanced_rag"]["per_question"] if "analytics_correct" in r]
    assert len(analytics_rows) == 5
    assert all(r["analytics_correct"] == 1.0 and r["route_correct"] == 1.0 for r in analytics_rows), analytics_rows

    results_dir = loaded_container.settings.evaluation_results_path
    saved = json.loads((results_dir / "latest.json").read_text(encoding="utf-8"))
    assert saved["run_id"] == report["run_id"]
    assert (results_dir / "latest_report.md").exists()
    assert loaded_container.evaluations.latest(1)[0].run_id == report["run_id"]
    markdown = render_markdown_report(report)
    assert "| v1_semantic |" in markdown and "by question category" in markdown


def test_runner_requires_documents(container: AppContainer):
    """! @brief Running the evaluation on an empty knowledge base raises ValidationError."""
    with pytest.raises(ValidationError):
        container.evaluation.run(limit=1)


def test_runner_rejects_unknown_configurations(loaded_container: AppContainer):
    """! @brief An unknown retrieval configuration name raises ValidationError."""
    with pytest.raises(ValidationError):
        loaded_container.evaluation.run(retrieval_configs=["v9_magic"], include_answers=False)
