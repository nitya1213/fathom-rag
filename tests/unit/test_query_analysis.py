"""!
@file test_query_analysis.py
@brief Unit tests for deterministic query analysis: answer type, expected structure and the parts that need evidence.
@author nitya
"""

from __future__ import annotations

import json

import pytest

from app.agents.query_analysis import DEFAULT_COMPARISON_DIMENSIONS, analyze_question, term_set
from app.core.config import PROJECT_ROOT


@pytest.mark.parametrize(
    ("question", "subjects"),
    [
        ("What is the difference between a Python list and a tuple?", ["Python list", "tuple"]),
        ("Compare ETL and ELT.", ["ETL", "ELT"]),
        ("How do HNSW and IVF indexes differ?", ["HNSW indexes", "IVF indexes"]),
        ("Precision vs recall", ["Precision", "recall"]),
        ("How does fine-tuning differ from retrieval augmented generation?", None),
    ],
)
def test_comparison_subjects(question: str, subjects: list[str] | None):
    """! @brief Comparison questions are detected with their subjects, a table structure and default dimensions."""
    analysis = analyze_question(question)
    assert analysis.answer_type == "comparison"
    assert analysis.structure == "table"
    assert analysis.multi_aspect
    if subjects is not None:
        assert analysis.subjects == subjects
    assert len(analysis.subjects) >= 2
    assert all(a.kind == "subject" for a in analysis.aspects[: len(analysis.subjects)])
    assert analysis.dimensions == DEFAULT_COMPARISON_DIMENSIONS
    assert not analysis.dimensions_from_question


def test_comparison_dimensions_from_question():
    """! @brief Dimensions named in the question ("in terms of ...") replace the defaults."""
    analysis = analyze_question("Compare monoliths and microservices in terms of deployment and scaling.")
    assert analysis.subjects == ["monoliths", "microservices"]
    assert analysis.dimensions_from_question
    assert [d.lower() for d in analysis.dimensions] == ["deployment", "scaling"]


def test_comparison_with_follow_up_part():
    """! @brief A follow-up sentence after a comparison becomes an extra aspect."""
    analysis = analyze_question(
        "Compare monoliths and microservices. Which architecture is the recommended starting point?"
    )
    assert analysis.subjects == ["monoliths", "microservices"]
    labels = [a.label for a in analysis.aspects]
    assert "Which architecture is the recommended starting point" in labels


def test_enumeration_of_three_items():
    """! @brief A comparison of three listed items yields three subjects."""
    analysis = analyze_question("Compare last-touch, first-touch and position-based attribution.")
    assert analysis.answer_type == "comparison"
    assert len(analysis.subjects) == 3


def test_summary_retrieves_broader_context():
    """! @brief Summary questions use a sections structure and broad retrieval."""
    analysis = analyze_question("Summarise the stages of a retrieval augmented generation pipeline.")
    assert analysis.answer_type == "summarization"
    assert analysis.structure == "sections"
    assert analysis.breadth == "broad"


def test_summary_with_topics_is_multi_aspect():
    """! @brief A summary over several topics gets one aspect per topic."""
    analysis = analyze_question("Summarise the API rate limiting and versioning rules.")
    assert analysis.answer_type == "summarization"
    assert [a.label for a in analysis.aspects] == ["API rate limiting", "versioning rules"]


def test_multi_part_question_keeps_premise_for_retrieval():
    """! @brief Each part of a multi-part question is queried together with the shared premise."""
    question = (
        "A customer-facing API is returning 503 errors to all customers. Which incident severity applies, "
        "how quickly is a response required, and how much downtime per month does a 99.9% availability SLA allow?"
    )
    analysis = analyze_question(question)
    assert analysis.answer_type == "multi_part"
    assert analysis.premise and "503" in analysis.premise
    assert len(analysis.aspects) == 3
    assert all(a.query.startswith(analysis.premise) for a in analysis.aspects)


def test_follow_on_part_with_pronoun_gets_context():
    """! @brief A follow-on part that uses a pronoun is queried with the earlier part's subject."""
    analysis = analyze_question("When does a circuit breaker open, and when does it test whether it has recovered?")
    assert analysis.multi_aspect
    assert "circuit" in analysis.aspects[1].query.lower()


def test_instead_of_inside_a_question_is_not_a_comparison():
    """! @brief "instead of" alone does not make a comparison."""
    analysis = analyze_question("What does a pipeline do instead of publishing incorrect figures?")
    assert analysis.answer_type != "comparison"


def test_explicit_choice_is_a_comparison():
    """! @brief An "A or B" choice question is a two-subject comparison."""
    analysis = analyze_question("Should I use a relational database or a document database?")
    assert analysis.answer_type == "comparison"
    assert len(analysis.subjects) == 2


@pytest.mark.parametrize(
    "question",
    [
        "What is the default page size for list endpoints?",
        "What does rule DQ-004 check?",
        "Which region has the highest total revenue?",
        "How is the bronze layer related to the gold layer?",
    ],
)
def test_simple_questions_are_single_part(question: str):
    """! @brief Simple factual questions stay single-part with a direct or bullet structure."""
    analysis = analyze_question(question)
    assert analysis.answer_type != "comparison"
    assert not analysis.multi_aspect
    assert analysis.structure in {"direct", "bullets"}


def test_aspect_matching_subject_vs_part():
    """! @brief Parts accept word-form variants of their terms; subjects must match their own name."""
    analysis = analyze_question("Summarise the API rate limiting and versioning rules.")
    versioning = analysis.aspects[1]
    assert versioning.kind != "subject"
    # A part accepts word-form variants of its terms.
    assert versioning.matches(term_set("The major version is part of the URL path."))
    subject = analyze_question("Compare ETL and ELT.").aspects[0]
    assert subject.matches(term_set("ETL transforms data before loading it."))
    assert not subject.matches(term_set("ELT loads raw data first."))


def test_every_dataset_comparison_and_summary_is_recognised():
    """! @brief Every comparison and summarization question in the evaluation dataset is classified correctly."""
    data = json.loads(
        (PROJECT_ROOT / "data" / "evaluation_dataset" / "eval_questions.json").read_text(encoding="utf-8")
    )
    questions = data["questions"] if isinstance(data, dict) else data
    for item in questions:
        analysis = analyze_question(item["question"])
        if item["category"] == "comparison":
            assert analysis.answer_type == "comparison", item["id"]
            assert len(analysis.subjects) >= 2, item["id"]
        elif item["category"] == "summarization":
            assert analysis.answer_type == "summarization", item["id"]


def test_short_follow_on_part_is_about_the_previous_part():
    """! @brief A short follow-on part ("for each") borrows context terms from the previous part."""
    analysis = analyze_question("Summarise the data quality severity levels and the action taken for each.")
    action = analysis.aspects[1]
    assert action.context_terms  # "each" refers to the severity levels
    assert action.matches(term_set("A critical severity failure blocks promotion."))
    assert not action.matches(term_set("A critical severity failure blocks promotion."), own_only=True)
