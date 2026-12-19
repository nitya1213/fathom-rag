"""!
@file test_real_models.py
@brief Optional checks with the real embedding model and cross-encoder (no LLM).
@details
Run with ``pytest -m slow``. The first run downloads ~170 MB of models from Hugging Face;
the tests are skipped when the models cannot be loaded (e.g. offline without a cache).
@author nitya
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from app.api.dependencies import AppContainer
from app.embeddings.provider import create_embedding_provider
from app.generation.prompts import INSUFFICIENT_EVIDENCE_MESSAGE
from app.retrieval.reranker import CrossEncoderReranker
from app.services.chat_service import ChatOptions
from app.services.document_service import DocumentService
from tests.conftest import SAMPLE_DIR, make_settings

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def real_container(tmp_path_factory) -> Iterator[AppContainer]:
    """!
    @brief Container with the real embedding model and cross-encoder and the sample corpus; skips the module if the
           models cannot load.
    """
    settings = make_settings(
        tmp_path_factory.mktemp("real"),
        embedding_provider="sentence_transformers",
        reranker_enabled=True,
        min_vector_score=0.30,
        min_rerank_score=0.0,
    )
    try:
        provider = create_embedding_provider(
            settings.embedding_provider,
            settings.embedding_model,
            settings.embedding_device,
            settings.embedding_batch_size,
            settings.embedding_dimension,
        )
        provider.embed(["warm up"])
        reranker = CrossEncoderReranker(settings.reranker_model)
        reranker.score("warm", ["up"])
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"Real models unavailable: {exc}")
    container = AppContainer(settings, embedding_provider=provider, llm=None, reranker=reranker)
    for path, category in DocumentService.folder_files(SAMPLE_DIR, settings.allowed_extensions):
        container.document_service.ingest_path(path, category=category)
    yield container
    container.close()


def test_cross_encoder_gate_refuses_unrelated_policy_question(real_container: AppContainer):
    """! @brief The V2 cross-encoder gate refuses a policy question the corpus does not cover."""
    # The corpus has operational policies but none about leave; V2's cross-encoder gate must refuse.
    response = real_container.chat_service.ask(
        "How many weeks of parental leave do employees get?", "real", ChatOptions(mode="v2"), persist=False
    )
    assert response["insufficient_evidence"], response["evidence"]
    assert response["evidence"]["signal"] == "rerank"
    assert response["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE


def test_paraphrased_question_is_answered_extractively(real_container: AppContainer):
    """! @brief A paraphrased question is answered extractively with a supported citation."""
    response = real_container.chat_service.ask(
        "What happens when a client sends too many requests to the API?",
        "real",
        ChatOptions(mode="v2"),
        persist=False,
    )
    assert not response["insufficient_evidence"]
    assert response["reranker"] == "applied"
    assert response["generator"] == "extractive"
    assert "429" in response["answer"] and "[1]" in response["answer"]
    assert response["citations"][0]["document_name"] == "rest_api_design_standards.md"
    assert response["validation"]["verdict"] == "supported"


@pytest.mark.parametrize(
    "question",
    [
        "What is the difference between a Python list and a tuple?",
        "How does fine-tuning differ from retrieval augmented generation?",
        "Compare monoliths and microservices. Which architecture is the recommended starting point?",
    ],
)
def test_comparison_answers_cover_every_item(real_container: AppContainer, question: str):
    """! @brief Comparison answers cover every item with full completeness and high faithfulness."""
    response = real_container.chat_service.ask(question, "real", ChatOptions(mode="v2"), persist=False)
    coverage = response["coverage"]
    assert coverage["checked"] and coverage["covered"] == coverage["total"], coverage
    quality = response["quality"]
    assert quality["completeness"]["value"] == 1.0, response["answer"]
    assert quality["faithfulness"]["calculated"] and quality["faithfulness"]["value"] >= 0.8


def test_missing_comparison_item_is_stated(real_container: AppContainer):
    """! @brief An item missing from the corpus is reported in coverage and stated in the answer."""
    response = real_container.chat_service.ask(
        "Compare REST APIs and GraphQL APIs", "real", ChatOptions(mode="v2"), persist=False
    )
    assert response["coverage"]["missing"] == ["GraphQL APIs"]
    assert "does not contain sufficient information about GraphQL APIs" in response["answer"]
    assert response["quality"]["completeness"]["value"] == 0.5


def test_partially_answerable_multi_part_question_is_answered(real_container: AppContainer):
    """! @brief A multi-part question is answered even when only some parts are covered."""
    response = real_container.chat_service.ask(
        "A project risk has a likelihood of 4 and an impact of 4. What level is it, to whom is it escalated, "
        "and how often does that body meet?",
        "real",
        ChatOptions(mode="v2"),
        persist=False,
    )
    assert not response["insufficient_evidence"]
    assert "steering committee" in response["answer"]
    assert response["quality"]["completeness"]["calculated"]
