"""!
@file test_answer_structure.py
@brief Unit tests for claim-level validation, faithfulness vs completeness and structured extractive answers.
@author nitya
"""

from __future__ import annotations

from app.agents.query_analysis import analyze_question
from app.core.models import RetrievedChunk
from app.generation.answer_generator import extractive_answer, generation_info
from app.generation.validator import AnswerValidator, refusal_report, split_claims
from app.retrieval.coverage import AspectEvidence, CoverageReport, answer_completeness
from tests.conftest import make_chunk

LIST_TEXT = (
    "A Python list is a mutable ordered sequence that can grow or shrink. "
    "Items can be appended to a Python list or removed from it at any time."
)
TUPLE_TEXT = (
    "A tuple is an immutable ordered sequence that cannot be changed after creation. "
    "A tuple can be used as a dictionary key when all of its items are hashable."
)


def _ctx(text: str, chunk_id: str, name: str) -> RetrievedChunk:
    """!
    @brief Wrap text in a retrieved chunk with score 1.0.
    @param text Chunk text.
    @param chunk_id Chunk id.
    @param name Document name, also used as document id.
    @return The retrieved chunk.
    """
    return RetrievedChunk(chunk=make_chunk(text, chunk_id=chunk_id, document_id=name, name=name), score=1.0)


def _coverage(analysis, contexts, covered: dict[str, list[int]]) -> CoverageReport:
    """!
    @brief Build a coverage report with chosen evidence per aspect.
    @param analysis Query analysis whose aspects are covered.
    @param contexts Retrieved contexts.
    @param covered Aspect label -> 1-based context numbers that cover it.
    @return The coverage report.
    """
    evidence = [AspectEvidence(a, [(contexts[m - 1], 5.0) for m in covered.get(a.label, [])]) for a in analysis.aspects]
    from app.retrieval.coverage import CoverageChecker

    return CoverageChecker.report(analysis, evidence, contexts)


# ----------------------------------------------------------------- claims
def test_split_claims_tables_headings_and_citation_fragments():
    """!
    @brief Claims are split per sentence and per table cell, with headings/columns as sections
    and trailing citations kept.
    """
    answer = (
        "### Mutability [1]\n"
        "Lists can change.\n\n"
        "| Aspect | list | tuple |\n"
        "| --- | --- | --- |\n"
        "| Mutable | Yes [1] | No [2] |\n"
        "| Hashable | Not stated in the sources | Yes [2] |\n\n"
        "A tuple is immutable. [2]"
    )
    claims = split_claims(answer)
    texts = [c[0] for c in claims]
    assert texts[0] == "Lists can change."
    assert claims[0][1] == ["1"] and claims[0][2] == "Mutability"
    # One claim per table cell, attributed to its column; header, separator and "not stated" cells are skipped.
    table = [c for c in claims if c[2] and " - " in c[2]]
    assert [(c[0], c[2]) for c in table] == [
        ("Mutable: Yes [1]", "list - Mutable"),
        ("Mutable: No [2]", "tuple - Mutable"),
        ("Hashable: Yes [2]", "tuple - Hashable"),
    ]
    assert not any(t.startswith("Aspect") for t in texts)
    # "Sentence. [2]" stays one claim with its citation.
    assert texts[-1] == "A tuple is immutable. [2]"


def test_table_answer_is_checked_per_row():
    """! @brief A table answer is validated cell by cell and every supported cell counts."""
    contexts = [_ctx(LIST_TEXT, "c1", "list.md"), _ctx(TUPLE_TEXT, "c2", "tuple.md")]
    answer = (
        "| Aspect | list | tuple |\n|---|---|---|\n"
        "| Mutability | A Python list is a mutable ordered sequence [1] | A tuple is an immutable ordered sequence [2] |\n"
        "| Dictionary key | Not stated in the sources | A tuple can be used as a dictionary key [2] |"
    )
    report = AnswerValidator().validate(answer, contexts).to_dict()
    assert report["faithfulness_calculated"] is True
    assert report["checked_claims"] == 3
    assert report["faithfulness"] == 1.0
    assert "3 of 3" in report["faithfulness_basis"]
    assert {c["section"] for c in report["claims"]} == {
        "list - Mutability",
        "tuple - Mutability",
        "tuple - Dictionary key",
    }


def test_heading_citation_is_inherited_by_claims_below():
    """! @brief A citation on a heading is inherited by the uncited claims under it."""
    contexts = [_ctx(LIST_TEXT, "c1", "list.md")]
    report = AnswerValidator().validate("**Python list** [1]\n- A Python list is a mutable ordered sequence.", contexts)
    check = report.claims[0]
    assert check.inherited_citations and check.supported
    assert report.to_dict()["uncited_claims"] == []


def test_unsupported_claim_lowers_faithfulness():
    """! @brief An unsupported claim brings faithfulness below 1.0."""
    contexts = [_ctx(LIST_TEXT, "c1", "list.md")]
    report = AnswerValidator().validate(
        "A Python list is a mutable ordered sequence. [1]\n- Lists are stored on the GPU in 512 byte blocks. [1]",
        contexts,
    )
    assert report.faithfulness is not None and report.faithfulness < 1.0


def test_refusals_have_no_faithfulness_score():
    """! @brief Refusals get no faithfulness score (None, not calculated)."""
    report = refusal_report().to_dict()
    assert report["faithfulness"] is None and report["faithfulness_calculated"] is False
    validated = AnswerValidator().validate(
        "The knowledge base does not contain sufficient information to answer this question.", []
    )
    assert validated.faithfulness is None


def test_no_checkable_claims_means_not_calculated():
    """! @brief An answer with only a heading has no checkable claims, so faithfulness is not calculated."""
    report = AnswerValidator().validate("### Python list [1]", [_ctx(LIST_TEXT, "c1", "list.md")])
    assert report.faithfulness is None
    assert report.to_dict()["faithfulness_calculated"] is False


# ----------------------------------------------------------- completeness
def test_completeness_is_separate_from_faithfulness():
    """! @brief A fully faithful answer that covers one of two subjects scores completeness 0.5."""
    analysis = analyze_question("Compare a Python list and a tuple.")
    contexts = [_ctx(LIST_TEXT, "c1", "list.md"), _ctx(TUPLE_TEXT, "c2", "tuple.md")]
    coverage = _coverage(analysis, contexts, {"Python list": [1], "tuple": [2]})
    # Fully supported, but only one side is answered.
    report = AnswerValidator().validate("A Python list is a mutable ordered sequence. [1]", contexts).to_dict()
    assert report["faithfulness"] == 1.0
    result = answer_completeness(analysis, coverage, report["claims"])
    assert result["calculated"] and result["value"] == 0.5
    assert result["missing"] == ["tuple"]


def test_completeness_credits_claims_under_a_matching_heading():
    """! @brief Claims under a heading that names an aspect count towards that aspect's completeness."""
    analysis = analyze_question("Summarise the API rate limiting and versioning rules.")
    contexts = [
        _ctx("Each API key may make up to 1,000 requests per minute.", "c1", "api.md"),
        _ctx("The major version is part of the URL path.", "c2", "api.md"),
    ]
    coverage = _coverage(analysis, contexts, {"API rate limiting": [1], "versioning rules": [2]})
    answer = (
        "**API rate limiting**\n- Each API key may make up to 1,000 requests per minute. [1]\n\n"
        "**Versioning rules**\n- The major version is part of the URL path. [2]"
    )
    claims = AnswerValidator().validate(answer, contexts).to_dict()["claims"]
    assert answer_completeness(analysis, coverage, claims)["value"] == 1.0


def test_single_part_questions_have_no_completeness_score():
    """! @brief Single-part questions get no completeness score."""
    analysis = analyze_question("What is the default page size?")
    contexts = [_ctx("The default page size is 50.", "c1", "api.md")]
    coverage = _coverage(analysis, contexts, {})
    coverage = CoverageReport(coverage.aspects, checked=False)
    assert answer_completeness(analysis, coverage, [])["calculated"] is False


# ------------------------------------------------------------- extractive
def test_extractive_comparison_has_a_cited_section_per_item():
    """! @brief An extractive comparison has one section per subject, every bullet cited."""
    analysis = analyze_question("Compare a Python list and a tuple.")
    contexts = [_ctx(LIST_TEXT, "c1", "list.md"), _ctx(TUPLE_TEXT, "c2", "tuple.md")]
    coverage = _coverage(analysis, contexts, {"Python list": [1], "tuple": [2]})
    answer = extractive_answer(analysis.question, contexts, analysis=analysis, coverage=coverage)
    assert "**Python list**" in answer and "**Tuple**" in answer
    bullets = [line for line in answer.splitlines() if line.startswith("- ")]
    assert bullets and all("[" in line for line in bullets)
    assert "grow or shrink. [1]" in answer and "after creation. [2]" in answer


def test_extractive_states_the_missing_side():
    """! @brief An extractive comparison says explicitly which subject the sources do not cover."""
    analysis = analyze_question("Compare a Python list and a Haskell monad.")
    contexts = [_ctx(LIST_TEXT, "c1", "list.md")]
    coverage = _coverage(analysis, contexts, {"Python list": [1]})
    answer = extractive_answer(analysis.question, contexts, analysis=analysis, coverage=coverage)
    assert "Not covered by the retrieved sources" in answer
    assert "does not contain sufficient information about Haskell monad" in answer


def test_extractive_converts_table_rows_into_sentences():
    """! @brief Table rows in a source are quoted as plain sentences, not as markdown table syntax."""
    table = "| Type | Mutable | Ordered |\n|---|---|---|\n| list | Yes | Yes |\n| tuple | No | Yes |"
    contexts = [_ctx(table, "c1", "types.md")]
    answer = extractive_answer("Is a tuple mutable?", contexts)
    assert "|" not in answer
    assert "Mutable: No" in answer


def test_generation_info_labels_extractive_mode():
    """! @brief generation_info labels extractive vs LLM mode and lists limitations."""
    info = generation_info("extractive", None)
    assert info["mode"] == "extractive"
    assert "Extractive" in info["label"]
    assert info["limitations"]
    assert generation_info("openai:gpt-4o-mini", None)["mode"] == "llm"


def test_bridge_terms_resolve_a_back_reference():
    """! @brief Bridge terms pull the referenced body (steering committee) from the previous part's evidence."""
    from app.retrieval.coverage import bridge_terms

    analysis = analyze_question(
        "What level is a risk with score 16, to whom is it escalated, and how often does that body meet?"
    )
    escalated = analysis.aspects[1]
    row = "| High | 15 to 25 | Owner, escalation to the project steering committee; review weekly |"
    terms = bridge_terms(AspectEvidence(escalated, [(_ctx(row, "c1", "risk.md"), 3.0)]))
    assert "steering" in terms and "committee" in terms
    assert bridge_terms(AspectEvidence(escalated, [])) == ""
