"""!
@file test_generation.py
@brief Unit tests for prompt construction, citation validation, hallucination checks and LLM providers.
@author nitya
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.core.exceptions import LLMNotConfiguredError, LLMProviderError
from app.generation.answer_generator import AnswerGenerator, extractive_answer
from app.generation.llm_provider import (
    MockLLMProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    create_llm_provider,
    parse_json_object,
)
from app.generation.prompts import INSUFFICIENT_EVIDENCE_MESSAGE, build_messages
from app.generation.validator import AnswerValidator, is_refusal, parse_citations
from tests.conftest import make_retrieved, make_settings

CONTEXTS = [
    make_retrieved("The Premium plan costs USD 700 per year for 40 to 59 user seats.", "c1"),
    make_retrieved("Invoices are sent every Wednesday for the previous week.", "c2"),
]


# --- prompts ------------------------------------------------------------------
def test_prompt_numbers_sources_and_includes_history():
    """! @brief The prompt has a grounding system message, the chat history and numbered sources."""
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    messages = build_messages("When are invoices sent?", CONTEXTS, history=history)
    assert messages[0]["role"] == "system" and "ONLY" in messages[0]["content"].upper()
    assert messages[1:3] == history
    user = messages[-1]["content"]
    assert "[1]" in user and "[2]" in user and "When are invoices sent?" in user


# --- citations / validation -----------------------------------------------------
def test_parse_citations_handles_lists_and_analytics():
    """! @brief Citation parsing handles single, comma-separated and analytics ([A1]) markers."""
    assert parse_citations("A [1] B [2, 3] C [A1]") == ["1", "2", "3", "A1"]


def test_sanitize_removes_out_of_range_citations():
    """! @brief Citations pointing past the number of contexts are removed and reported."""
    cleaned, invalid = AnswerValidator().sanitize("Sent Wednesday [2][7]. Premium [1, 9].", n_contexts=2)
    assert cleaned == "Sent Wednesday [2]. Premium [1]."
    assert invalid == ["7", "9"]


def test_supported_answer_passes_validation():
    """! @brief An answer copied from a cited source is validated as supported."""
    report = AnswerValidator().validate("Invoices are sent every Wednesday for the previous week [2].", CONTEXTS)
    assert report.verdict == "supported" and report.faithfulness == 1.0 and report.valid_citations == ["2"]


def test_fabricated_numbers_and_claims_are_flagged():
    """! @brief Invented numbers and claims are flagged and lower faithfulness."""
    answer = (
        "The Premium plan costs USD 900 for 40 user seats [1]. "
        "Customers also receive free hardware and airline miles monthly [2]."
    )
    report = AnswerValidator().validate(answer, CONTEXTS)
    assert "900" in report.unsupported_numbers
    assert report.faithfulness < 0.5
    assert report.verdict in {"unsupported", "partially_supported"}


def test_refusal_is_recognised():
    """! @brief The insufficient-evidence message is recognised as a refusal."""
    assert is_refusal(INSUFFICIENT_EVIDENCE_MESSAGE)
    assert AnswerValidator().validate(INSUFFICIENT_EVIDENCE_MESSAGE, CONTEXTS).verdict == "refused"


# --- answer generator -------------------------------------------------------------
def test_generator_with_mock_llm_cites_sources():
    """! @brief The generator with the mock LLM returns a cited, supported answer."""
    gen = AnswerGenerator(MockLLMProvider(), AnswerValidator())
    answer = gen.generate("How much is the Premium plan?", CONTEXTS)
    assert answer.generator == "mock:mock-1"
    assert "[1]" in answer.answer and answer.citations[0].chunk_id == "c1"
    assert answer.validation.verdict == "supported"


def test_generator_rejects_hallucinated_llm_answer():
    """! @brief A hallucinated LLM answer is rejected and replaced by the insufficient-evidence message."""
    hallucinating = MockLLMProvider(lambda _: "Customers get a company car, health insurance and stock options [1].")
    answer = AnswerGenerator(hallucinating, AnswerValidator()).generate("What benefits exist?", CONTEXTS)
    assert answer.validation.rejected
    assert answer.answer.startswith(INSUFFICIENT_EVIDENCE_MESSAGE)


def test_generator_without_contexts_refuses_without_calling_llm():
    """! @brief With no contexts the generator refuses without calling the LLM."""
    llm = MockLLMProvider()
    answer = AnswerGenerator(llm, AnswerValidator()).generate("Anything?", [])
    assert answer.answer == INSUFFICIENT_EVIDENCE_MESSAGE and not llm.calls


def test_extractive_mode_without_llm_quotes_sources():
    """! @brief Without an LLM the generator quotes cited sources and tells the user how to enable an LLM."""
    answer = AnswerGenerator(None, AnswerValidator()).generate("When are invoices sent?", CONTEXTS)
    assert answer.generator == "extractive"
    assert "Wednesday" in answer.answer and "[2]" in answer.answer
    assert answer.notice  # tells the user how to enable an LLM


def test_extractive_answer_covers_each_focus_question():
    """! @brief An extractive answer quotes evidence for every focus question."""
    text = extractive_answer(
        "Compare the Premium plan price and invoice timing",
        CONTEXTS,
        focus_questions=["How much is the Premium plan?", "When are invoices sent?"],
    )
    assert "[1]" in text and "[2]" in text


def test_continuation_sentences_are_scored_with_their_antecedent():
    """! @brief Continuation sentences ("therefore ...") are scored together with the preceding sentence."""
    contexts = [
        make_retrieved(
            "Order events can arrive late when devices are offline. The build_facts task therefore "
            "reprocesses a 3-day lookback window on every run.",
            "c1",
        ),
        make_retrieved("The analytics pipeline turns raw order events into curated tables.", "c2"),
    ]
    seen: list[str] = []

    def scorer(question: str, texts: list[str]) -> list[float]:
        """!
        @brief Fake relevance scorer that records the texts it sees and favours the late-events passage.
        @param question The question (unused).
        @param texts Candidate sentences.
        @return One score per text.
        """
        seen.extend(texts)
        return [5.0 if "arrive late" in t else -3.0 for t in texts]

    text = extractive_answer("How are late order events handled?", contexts, scorer=scorer)
    assert "3-day lookback" in text and "curated tables" not in text
    assert any(t.startswith("Order events can arrive late") and "therefore" in t for t in seen)


def test_quoted_continuation_brings_its_antecedent():
    """! @brief Quoting a continuation sentence also quotes the sentence it depends on, in order."""
    contexts = [
        make_retrieved(
            "Customer Acquisition Cost must stay at or below 8% of first-year revenue. If the guardrail is "
            "breached, the Finance team reviews the marketing budget.",
            "c1",
        )
    ]

    def scorer(question: str, texts: list[str]) -> list[float]:
        """!
        @brief Fake relevance scorer that only favours the "If the guardrail" sentence.
        @param question The question (unused).
        @param texts Candidate sentences.
        @return One score per text.
        """
        return [4.0 if t.startswith("If the guardrail") else -6.0 for t in texts]

    text = extractive_answer("What happens if acquisition spend exceeds the budget?", contexts, scorer=scorer)
    assert text.index("8% of first-year revenue") < text.index("Finance team reviews")


def test_streaming_yields_tokens_then_final_answer():
    """! @brief Streaming yields string tokens followed by the final validated answer."""
    items = list(
        AnswerGenerator(MockLLMProvider(), AnswerValidator()).stream("How much is the Premium plan?", CONTEXTS)
    )
    tokens, final = items[:-1], items[-1]
    assert tokens and all(isinstance(t, str) for t in tokens)
    assert "[1]" in final.answer


# --- providers ------------------------------------------------------------------
def test_parse_json_object_tolerates_code_fences():
    """! @brief JSON is parsed from code-fenced output; text without JSON raises LLMProviderError."""
    assert parse_json_object('```json\n{"route": "graph"}\n```') == {"route": "graph"}
    with pytest.raises(LLMProviderError):
        parse_json_object("no json here")


def test_openai_provider_requires_key_for_openai_host():
    """! @brief The OpenAI-compatible provider needs an API key when pointed at api.openai.com."""
    with pytest.raises(LLMNotConfiguredError):
        OpenAICompatibleProvider(None, "https://api.openai.com/v1", "gpt-4o-mini", 0.0, 100, 5)


def test_openai_compatible_provider_request_and_stream():
    """! @brief The OpenAI-compatible provider sends the right URL, auth and model, and parses SSE streams."""
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        """!
        @brief Mock transport handler: record the request and answer with JSON or an SSE stream.
        @param request The outgoing HTTP request.
        @return The mocked response.
        """
        body = json.loads(request.content)
        seen.update(url=str(request.url), auth=request.headers.get("authorization"), body=body)
        if body["stream"]:
            sse = 'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\ndata: {"choices":[{"delta":{"content":"lo"}}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "Hello [1]"}}]})

    provider = OpenAICompatibleProvider("sk-test", "http://llm.local/v1", "test-model", 0.1, 50, 5)
    provider._client = httpx.Client(
        base_url="http://llm.local/v1",
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer sk-test"},
    )
    assert provider.generate([{"role": "user", "content": "hi"}]) == "Hello [1]"
    assert seen["url"] == "http://llm.local/v1/chat/completions" and seen["auth"] == "Bearer sk-test"
    assert seen["body"]["model"] == "test-model"
    assert "".join(provider.stream([{"role": "user", "content": "hi"}])) == "Hello"


def test_provider_http_errors_become_llm_provider_error():
    """! @brief HTTP errors from a provider surface as LLMProviderError."""
    provider = OllamaProvider("http://ollama.local", "llama", 0.1, 50, 5)
    provider._client = httpx.Client(
        base_url="http://ollama.local", transport=httpx.MockTransport(lambda r: httpx.Response(500, text="boom"))
    )
    with pytest.raises(LLMProviderError):
        provider.generate([{"role": "user", "content": "hi"}])


def test_factory_returns_none_when_disabled(tmp_path):
    """! @brief The provider factory returns None for 'none' and an OllamaProvider for 'ollama'."""
    assert create_llm_provider(make_settings(tmp_path, llm_provider="none")) is None
    ollama = create_llm_provider(make_settings(tmp_path, llm_provider="ollama"))
    assert isinstance(ollama, OllamaProvider)
