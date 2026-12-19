"""!
@file answer_metrics.py
@brief Deterministic answer-quality metrics.
@details
- **answer_relevance** - cosine similarity between the answer and the reference answer
  (same embedding model as retrieval).
- **keyword_recall** - share of required key facts (phrases/numbers) present in the answer.
- **faithfulness** - share of answer sentences supported by the cited context (from the
  answer validator: lexical + numeric grounding).
- **citation_correctness** - share of citations pointing at a passage from a relevant document.
- **context_relevance** - share of the passages given to the generator that are relevant.
- **refusal accuracy** - unanswerable questions must be declined; answerable ones must not.
@author nitya
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np

_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    """!
    @brief Normalise text for keyword matching: lower case, no commas or bold markers, collapsed whitespace.
    @param text The text.
    @return The normalised text.
    """
    text = text.lower().replace(",", "").replace("**", "")
    return _WS.sub(" ", text)


def keyword_recall(answer: str, keywords: list[str]) -> float:
    """!
    @brief Share of required key facts (phrases/numbers) present in the answer.
    @param answer The answer text.
    @param keywords Required phrases or numbers.
    @return Recall in [0, 1]; 1.0 when no keywords are required.
    """
    if not keywords:
        return 1.0
    normalized = _norm(answer)
    return sum(1 for kw in keywords if _norm(kw) in normalized) / len(keywords)


def semantic_similarity(answer: str, reference: str, embed: Callable[[list[str]], np.ndarray]) -> float:
    """!
    @brief Cosine similarity between the answer and the reference answer.
    @param answer The generated answer.
    @param reference The expected answer.
    @param embed Function that embeds a list of texts (same model as retrieval).
    @return The cosine similarity; 0 if either text is empty or a vector is zero.
    """
    if not answer.strip() or not reference.strip():
        return 0.0
    vectors = embed([answer, reference])
    a, b = vectors[0], vectors[1]
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom else 0.0


def citation_correctness(cited_documents: list[str], relevant_documents: set[str]) -> float | None:
    """!
    @brief Share of citations pointing at a passage from a relevant document.
    @param cited_documents Document of each citation.
    @param relevant_documents Documents judged relevant.
    @return The share, or None when the answer has no citations.
    """
    if not cited_documents:
        return None
    return sum(1 for d in cited_documents if d in relevant_documents) / len(cited_documents)


def context_relevance(
    context_chunk_ids: list[str],
    relevant_chunk_ids: set[str],
    context_documents: list[str],
    relevant_documents: set[str],
) -> dict[str, float]:
    """!
    @brief Share of the passages given to the generator that are relevant, by document and by chunk.
    @param context_chunk_ids Chunk ids of the passages given to the generator.
    @param relevant_chunk_ids Chunk ids judged relevant.
    @param context_documents Document of each passage.
    @param relevant_documents Documents judged relevant.
    @return ``context_relevance_doc`` and ``context_relevance_chunk`` (both 0 without context).
    """
    if not context_chunk_ids:
        return {"context_relevance_doc": 0.0, "context_relevance_chunk": 0.0}
    return {
        "context_relevance_doc": sum(d in relevant_documents for d in context_documents) / len(context_documents),
        "context_relevance_chunk": sum(c in relevant_chunk_ids for c in context_chunk_ids) / len(context_chunk_ids),
    }
