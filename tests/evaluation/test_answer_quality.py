"""!
@file test_answer_quality.py
@brief Answer quality on the sample corpus: complete comparisons, multi-document answers, stated gaps, refusals.
@details
Offline: hashing embeddings, the lexical reranker and in-memory Qdrant. The extractive
container has no LLM; the LLM test uses the mock provider to check the structured prompt.
@author nitya
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from app.api.dependencies import AppContainer
from app.embeddings.provider import HashingEmbeddingProvider
from app.generation.llm_provider import MockLLMProvider
from app.retrieval.reranker import LexicalOverlapReranker
from app.services.chat_service import ChatOptions
from app.services.document_service import DocumentService
from tests.conftest import SAMPLE_DIR


def _load(container: AppContainer) -> AppContainer:
    """! @brief Ingest every sample document into the container and return it."""
    for path, category in DocumentService.folder_files(SAMPLE_DIR, container.settings.allowed_extensions):
        container.document_service.ingest_path(path, category=category)
    return container


@pytest.fixture
def extractive(settings) -> Iterator[AppContainer]:
    """! @brief Container with no LLM (extractive answers) and the sample corpus loaded."""
    c = AppContainer(
        settings, embedding_provider=HashingEmbeddingProvider(384), llm=None, reranker=LexicalOverlapReranker()
    )
    yield _load(c)
    c.close()


def _ask(container: AppContainer, question: str) -> dict:
    """! @brief Ask a V2 question without persisting the turn and return the response dict."""
    return container.chat_service.ask(question, "quality", ChatOptions(mode="v2"), persist=False)


def _sections(answer: str) -> list[str]:
    """! @brief Return the bold section headings (lines like **Heading**) of an answer."""
    return [line.strip("*") for line in answer.splitlines() if line.startswith("**") and line.endswith("**")]


# ------------------------------------------------------------ comparison
@pytest.mark.parametrize(
    ("question", "items"),
    [
        ("What is the difference between a Python list and a tuple?", ["Python list", "Tuple"]),
        ("How do HNSW and IVF indexes differ?", ["HNSW indexes", "IVF indexes"]),
        ("Compare ETL and ELT. Which approach is the default for new pipelines?", ["ETL", "ELT"]),
    ],
)
def test_comparison_covers_every_item(extractive: AppContainer, question: str, items: list[str]):
    """!
    @brief A comparison question is routed multi-document and gets one section per compared item with full
           completeness.
    """
    response = _ask(extractive, question)
    assert response["analysis"]["answer_type"] == "comparison"
    assert response["route"]["route"] == "multi_document"
    assert response["coverage"]["covered"] == response["coverage"]["total"]
    sections = _sections(response["answer"])
    for item in items:
        assert item in sections, response["answer"]
    quality = response["quality"]
    assert quality["completeness"]["value"] == 1.0
    assert quality["faithfulness"]["calculated"] and quality["faithfulness"]["basis"]


def test_comparison_follow_up_part_is_answered(extractive: AppContainer):
    """! @brief The follow-up part of a comparison question (which approach is the default) is answered too."""
    response = _ask(extractive, "Compare ETL and ELT. Which approach is the default for new pipelines?")
    assert "ELT is the default for new pipelines" in response["answer"]


# --------------------------------------------------------- multi-document
def test_multi_document_answer_cites_several_documents(extractive: AppContainer):
    """! @brief A three-part question is answered with citations from several documents."""
    question = (
        "A customer-facing API is returning 503 errors to all customers. Which incident severity applies, "
        "how quickly is a response required, and how much downtime per month does a 99.9% availability SLA allow?"
    )
    response = _ask(extractive, question)
    assert response["analysis"]["answer_type"] == "multi_part"
    assert len(response["coverage"]["aspects"]) == 3
    cited_docs = {s["document_name"] for s in response["sources"] if s["cited_markers"]}
    assert {"operational_policies_handbook.txt", "cloud_computing_fundamentals.md"} <= cited_docs
    assert "SEV1" in response["answer"]
    assert response["quality"]["completeness"]["calculated"]


def test_summary_has_a_section_per_topic(extractive: AppContainer):
    """! @brief A summary question gets one section per requested topic."""
    response = _ask(extractive, "Summarise the API rate limiting and versioning rules.")
    assert response["analysis"]["answer_type"] == "summarization"
    assert _sections(response["answer"]) == ["API rate limiting", "Versioning rules"]
    assert "1,000 requests per minute" in response["answer"]
    assert response["quality"]["completeness"]["value"] == 1.0


# ------------------------------------------------------- incomplete evidence
def test_missing_side_triggers_additional_retrieval_and_is_stated(extractive: AppContainer):
    """! @brief An uncovered comparison item triggers additional retrieval and is stated as missing in the answer."""
    response = _ask(extractive, "Compare a Python list and a Haskell monad.")
    aspects = {a["label"]: a for a in response["coverage"]["aspects"]}
    assert aspects["Python list"]["covered"]
    assert not aspects["Haskell monad"]["covered"]
    assert aspects["Haskell monad"]["additional_retrieval"]
    assert any(s["step"] == "Additional retrieval: Haskell monad" for s in response["reasoning"])
    assert "does not contain sufficient information about Haskell monad" in response["answer"]
    assert response["quality"]["completeness"]["value"] == 0.5
    assert response["quality"]["completeness"]["missing"] == ["Haskell monad"]
    assert not response["insufficient_evidence"]


# ------------------------------------------------------------ unanswerable
@pytest.mark.parametrize(
    "question",
    ["What is the capital city of Australia?", "Who won the 1998 football world cup final?"],
)
def test_unanswerable_question_is_refused_without_a_score(extractive: AppContainer, question: str):
    """! @brief Out-of-corpus questions are refused with no citations and no quality scores."""
    response = _ask(extractive, question)
    assert response["insufficient_evidence"]
    assert response["citations"] == []
    quality = response["quality"]
    assert quality["faithfulness"]["value"] is None and not quality["faithfulness"]["calculated"]
    assert quality["completeness"]["value"] is None


# ------------------------------------------------------------ observability
def test_response_reports_mode_strategy_and_tools(extractive: AppContainer):
    """!
    @brief The response exposes generation mode, reranker status, agent trace, reasoning steps and source fields.
    """
    response = _ask(extractive, "What is the difference between a Python list and a tuple?")
    generation = response["generation"]
    assert generation["mode"] == "extractive" and generation["limitations"]
    assert response["reranker"] in {"applied", "disabled", "unavailable"}
    assert response["agent_trace"] and all("summary" in t and "duration_ms" in t for t in response["agent_trace"])
    assert any(s["step"] == "Query analysis" for s in response["reasoning"])
    for source in response["sources"]:
        assert set(source) >= {"document_name", "markers", "cited_markers", "best_score"}


# --------------------------------------------------------------- LLM mode
def test_llm_comparison_prompt_asks_for_a_cited_table(settings):
    """! @brief In LLM mode a comparison prompt asks for a cited table and the table claims are validated per cell."""
    prompts: list[str] = []

    def responder(messages) -> str:
        """! @brief Record the prompt and return a cited comparison table."""
        prompts.append(messages[-1]["content"])
        return (
            "| Aspect | ETL | ELT |\n|---|---|---|\n"
            "| How it works | Data is transformed before it is loaded into the target system [1] | "
            "Raw data is loaded first and transformed inside the warehouse [1] |\n\n"
            "- ELT is the default for new pipelines because modern warehouses have ample compute [1]"
        )

    c = AppContainer(
        settings,
        embedding_provider=HashingEmbeddingProvider(384),
        llm=MockLLMProvider(responder),
        reranker=LexicalOverlapReranker(),
    )
    try:
        _load(c)
        response = _ask(c, "Compare ETL and ELT.")
    finally:
        c.close()
    assert prompts and "| Aspect | ETL | ELT |" in prompts[0]
    assert "Not stated in the sources" in prompts[0]
    assert response["generation"]["mode"] == "llm"
    claims = response["validation"]["claims"]
    assert {c["section"] for c in claims} >= {"ETL - How it works", "ELT - How it works"}
    assert all(c["citations"] == ["1"] for c in claims)
    assert response["quality"]["faithfulness"]["calculated"]
    assert response["quality"]["completeness"]["value"] == 1.0
