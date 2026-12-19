"""!
@file text_utils.py
@brief Lightweight, dependency-free text utilities shared by several components.
@details Tokenising, a tiny plural stemmer, stopword removal, sentence splitting, number
extraction and query-term coverage.
@author nitya
"""

from __future__ import annotations

import re

## English stopwords plus question filler ("tell", "explain", "document", ...) ignored when matching terms.
STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after again against all am an and any are as at be because been before being below
    between both but by can could did do does doing down during each few for from further had has have
    having he her here hers herself him himself his how i if in into is it its itself just me more most
    my myself no nor not now of off on once only or other our ours ourselves out over own same she should
    so some such than that the their theirs them themselves then there these they this those through to
    too under until up very was we were what when where which while who whom why will with would you your
    yours yourself yourselves tell explain describe please according document documents knowledge base
    give show list does mean meaning also us via per using use used
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
_SENTENCE_RE = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[]|[a-z]+_[a-z])"  # sentence end (incl. sentences starting with snake_case ids)
    r"|\n{2,}|\n(?=\s*[-*•]|\s*\d+\.)"  # paragraph breaks and list items
)
_LIST_MARKER_ONLY = re.compile(r"^(?:\d+[.)]|[-*•])$")
_NUMBER_RE = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?%?")


def tokenize(text: str) -> list[str]:
    """!
    @brief Lower-case word tokens (keeps identifiers like ``dq-004`` intact).
    @param text Input text.
    @return Tokens in order of appearance.
    """
    return _TOKEN_RE.findall(text.lower())


def normalize_token(token: str) -> str:
    """!
    @brief Very small plural stemmer so 'documents' matches 'document'.
    @param token A lower-case token.
    @return The singular form ("ies" -> "y", "-sses/-xes/-ches/..." -> drop "es", "-s" -> drop "s").
    """
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("sses", "tuses", "xes", "ches", "shes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def content_terms(text: str) -> list[str]:
    """!
    @brief Normalised tokens with stopwords removed.
    @param text Input text.
    @return Singularised tokens longer than one character that are not stopwords.
    """
    return [normalize_token(tok) for tok in tokenize(text) if tok not in STOPWORDS and len(tok) > 1]


def split_sentences(text: str) -> list[str]:
    """!
    @brief Split text into sentences/bullets. Heuristic, but good enough for validation and extraction.
    @details Splits on sentence ends, blank lines and list items, then re-attaches bare list
    markers ("1.") to the item that follows them.
    @param text Input text.
    @return Non-empty, stripped sentences.
    """
    parts = [part.strip() for part in _SENTENCE_RE.split(text) if part and part.strip()]
    merged: list[str] = []
    for part in parts:
        if merged and _LIST_MARKER_ONLY.match(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"  # "1." split off from its list item
        else:
            merged.append(part)
    return merged


def extract_numbers(text: str) -> set[str]:
    """!
    @brief Numbers mentioned in text, normalised (commas removed, trailing .0 stripped).
    @param text Input text.
    @return Set of number strings without "%" signs.
    """
    numbers: set[str] = set()
    for match in _NUMBER_RE.findall(text):
        value = match.replace(",", "").rstrip("%")
        if value.endswith(".0"):
            value = value[:-2]
        if value and value not in {"-"}:
            numbers.add(value)
    return numbers


def term_coverage(query: str, text: str) -> float:
    """!
    @brief Fraction of the query's content terms that appear in ``text``.
    @param query The query.
    @param text Candidate passage.
    @return Coverage in [0, 1]; 0.0 when the query has no content terms.
    """
    query_terms = set(content_terms(query))
    if not query_terms:
        return 0.0
    text_terms = set(content_terms(text))
    return len(query_terms & text_terms) / len(query_terms)
