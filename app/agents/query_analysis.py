"""!
@file query_analysis.py
@brief Query analysis: which answer structure does a question expect, and which parts must it cover?
@details

The analysis is deterministic and domain-independent: it reads only the *grammar* of the
question (comparison phrases, enumerations, clauses, premises, summary verbs), never a
topic list. Its output drives

* retrieval - one search per aspect (each side of a comparison, each part of a question),
* the context-sufficiency check - every aspect needs its own supporting passage,
* the answer structure - a table for comparisons, sections for summaries and multi-part
  questions,
* answer completeness - the share of aspects the final answer addresses with citations.
@author nitya
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Literal

from app.core.text_utils import STOPWORDS, content_terms, normalize_token, tokenize

## Kind of answer the question expects.
AnswerType = Literal["comparison", "summarization", "multi_part", "relationship", "explanation", "factual"]
## Layout of the answer: comparison table, sections, bullet list or a direct sentence.
Structure = Literal["table", "sections", "bullets", "direct"]

## Comparison table rows used when the question names no dimensions of its own.
DEFAULT_COMPARISON_DIMENSIONS = [
    "What it is / how it works",
    "Strengths",
    "Limitations or trade-offs",
    "When to use it",
]

# Words that end a noun phrase when scanning outwards from "or" / "rather than".
_PHRASE_BREAKERS = STOPWORDS | {
    "choose", "chosen", "prefer", "preferred", "pick", "adopt", "apply", "applied", "select", "add", "added",
    "implement", "implemented", "build", "built", "deploy", "deployed", "run", "store", "stored", "handle",
    "handled", "be", "better", "worse", "best", "recommended", "suit", "suits", "suited", "go", "pay",
}  # fmt: skip
_COMPARISON_WORDS = {
    "difference", "different", "differ", "compare", "comparison", "contrast", "versu", "vs", "similarity",
    "distinction", "between", "rather", "instead", "better", "trade-off", "tradeoff",
}  # fmt: skip
_WH = r"(?:how|what|which|when|why|who|whom|where|whose|to whom|does|do|did|is|are|was|were|can|could|should|would|will|must|may)"
_IMPERATIVE = (
    r"(?:compare|contrast|summari[sz]e|describe|explain|list|outline|give|tell|show|name|identify|define|provide|walk)"
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.?!])\s+(?=[A-Z])")
_CLAUSE_SPLIT = re.compile(
    rf",?\s+(?:and|also|as well as|plus)\s+(?={_WH}\b)|,\s+(?=(?:how|what|when|why|who|whom|where|to whom)\b)",
    re.I,
)
_QUESTION_START = re.compile(rf"^\s*(?:{_WH}|{_IMPERATIVE})\b", re.I)
_SUBORDINATE_START = re.compile(
    r"^\s*(?:if|once|given|assuming|suppose|after|before|while|since|although|unless|"
    r"when\s+(?!(?:should|does|do|did|is|are|can|could|will|would|must|was|were)\b))",
    re.I,
)
_PRONOUN_REF = re.compile(r"\b(it|its|they|them|their|this|that|these|those|each|either|both)\b", re.I)
_SUMMARY = re.compile(
    r"^\s*(?:please\s+)?(?:summari[sz]e|give (?:me )?(?:an? )?(?:overview|summary) of|"
    r"provide (?:an? )?(?:overview|summary) of|(?:an? )?(?:overview|summary) of|outline|walk (?:me )?through|"
    r"what are the (?:main|key) (?=points|ideas|principles|practices|rules|steps|stages|components|"
    r"recommendations|takeaways|elements|themes))\s*",
    re.I,
)
_DIMENSION_TAIL = re.compile(
    r"\s+(?:in terms of|with respect to|with regard to|regarding|when it comes to)\s+(?P<dims>.+?)\s*[?.!]*$", re.I
)
_RELATIONSHIP = re.compile(
    r"\b(relat(?:ed|ionship|ionships|e|es)|connect(?:ed|ion|ions|s)?|depend(?:s|ency|encies)?|affects?|"
    r"impacts?|influences?|upstream|downstream|lineage|feeds? into|flows? into)\b",
    re.I,
)
_EXPLANATION = re.compile(r"^\s*(why|how (?:does|do|is|are|can|should|to)|explain|what happens)\b", re.I)

_PAIR_PATTERNS = [
    # "how does A differ from B"
    re.compile(
        r"^(?:how|in what ways?)\s+(?:do|does|did|is|are)\s+(?P<a>.+?)\s+(?:differ|different|vary)\s+from\s+"
        r"(?P<b>.+?)\s*[?.!]*$",
        re.I,
    ),
    # "is A better/faster/... than B"
    re.compile(
        r"\b(?:is|are)\s+(?P<a>.+?)\s+(?:better|worse|faster|slower|cheaper|safer|more \w+|less \w+)\s+than\s+"
        r"(?P<b>.+?)\s*[?.!]*$",
        re.I,
    ),
]
_LIST_PATTERNS = [
    re.compile(r"\b(?:compare|comparing|contrast|contrasting)\s+(?P<list>.+?)\s*[?.!]*$", re.I),
    re.compile(r"\b(?:differences?|similarities|distinctions?|trade-?offs?)\s+between\s+(?P<list>.+?)\s*[?.!]*$", re.I),
    re.compile(r"\bcomparison\s+(?:of|between)\s+(?P<list>.+?)\s*[?.!]*$", re.I),
    re.compile(
        r"^(?:how|in what ways?)\s+(?:do|does|did)\s+(?P<list>.+?)\s+(?:differ|compare|contrast|vary)\b.*$", re.I
    ),
    re.compile(r"^(?P<list>.+?\s+(?:vs\.?|versus)\s+.+?)\s*[?.!]*$", re.I),
]
_LIST_SPLIT = re.compile(r"\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or|with|to|vs\.?|versus)\s+", re.I)
_CHOICE = re.compile(r"\s+(?:rather than|instead of)\s+", re.I)
_CHOICE_START = re.compile(
    r"^\s*(?:should|which|would|when (?:should|would|is it better to)|is it better|do we|does|can|is|are)\b", re.I
)
_ENUMERATION = re.compile(r"(?P<items>[^,?]+(?:,\s*[^,?]+)+,?\s+(?:and|or)\s+[^,?]+)", re.I)
_LEADING_ARTICLE = re.compile(r"^(?:the|a|an|between|of)\s+", re.I)
_NOUN_SUFFIX = re.compile(r"(?:tion|sion|ment|ness|ity|ance|ence|ure|ism|ery|ics|ing|s)$")
_WH_AFTER_COMMA = re.compile(r",\s*(?:which|what|how|who|when|where|why)\b", re.I)
_FOCUS_KEEP = frozenset({"knowledge", "document", "documents", "list"})
_SUBJECT_STOP = frozenset({"the", "a", "an", "of", "and", "or", "for", "to", "in", "on", "with", "by"})


def refers_back(text: str) -> bool:
    """!
    @brief True when a question part points at something named in an earlier part ("that body").
    @param text A question part.
    @return Whether the part contains a back-referencing pronoun or determiner.
    """
    return bool(_PRONOUN_REF.search(text))


def _term_present(term: str, text_terms: set[str]) -> bool:
    """!
    @brief Loose term match: exact, or same 5-letter prefix for words of 5+ letters ("version"/"versioning").
    @param term Normalised aspect term.
    @param text_terms Normalised terms of a passage.
    @return Whether the term (or a word-form variant) is present.
    """
    if term in text_terms:
        return True
    return len(term) >= 5 and any(t[:5] == term[:5] and len(t) >= 5 for t in text_terms)


def term_set(text: str) -> set[str]:
    """!
    @brief Normalised tokens of ``text`` without stop-word removal, for matching aspect terms.
    @param text Input text.
    @return Set of singularised tokens.
    """
    return {normalize_token(t) for t in tokenize(text)}


def subject_terms(subject: str) -> list[str]:
    """!
    @brief Terms of a compared item; generic words ("list", "use") are kept because they name the item.
    @param subject A compared item, e.g. "HNSW indexes".
    @return Singularised tokens without articles/prepositions and single letters.
    """
    return [normalize_token(t) for t in tokenize(subject) if t not in _SUBJECT_STOP and len(t) > 1]


@dataclass
class Aspect:
    """!
    @brief One part of the question that the evidence and the answer must cover.
    @par Fields
    - label: Short text shown to the user.
    - query: Search query used to retrieve evidence for this aspect.
    - kind: "subject" (a compared item), "part" (a clause of the question) or "question" (the whole question).
    """

    label: str
    query: str
    kind: Literal["subject", "part", "question"]
    terms: list[str] = field(default_factory=list)  # content terms a passage must mention (lexical check)
    # A short follow-on part ("the action taken for each") is about the item of the part it refers to.
    context_terms: list[str] = field(default_factory=list)

    def matches(self, text_terms: set[str], own_only: bool = False) -> bool:
        """!
        @brief True when ``text_terms`` mention this aspect.
        @details A compared item must appear by name (at least half of its distinctive terms). A question
        part only needs one of its terms, allowing word-form variants ("version" / "versioning"),
        because its wording ("how quickly is a response required") rarely matches the source.
        An aspect without terms always matches.
        @param text_terms Normalised terms of a passage or answer sentence.
        @param own_only Ignore context_terms borrowed from the referenced part.
        @return Whether the text covers this aspect.
        """
        if not self.terms:
            return True
        if self.kind == "subject":
            hits = sum(term in text_terms for term in self.terms)
            return hits >= max(1, math.ceil(len(self.terms) / 2))
        terms = self.terms if own_only else [*self.terms, *self.context_terms]
        return any(_term_present(term, text_terms) for term in terms)

    def to_dict(self) -> dict:
        """!
        @brief Serialise the aspect for the API.
        @return Dict with label, query, kind and terms.
        """
        return {"label": self.label, "query": self.query, "kind": self.kind, "terms": self.terms}


@dataclass
class QueryAnalysis:
    """!
    @brief Result of analysing a question: answer type, structure and the aspects to cover.
    @par Fields
    - subjects: Compared items (comparison questions only).
    - dimensions: Comparison table rows: from the question when it names them, else the defaults.
    - breadth: "broad" for summaries (retrieve more context), else "focused".
    - premise: Leading statements/conditions that frame the question parts ("If a payment fails, ...").
    - reasons: Human-readable explanation of the classification.
    """

    question: str
    answer_type: AnswerType
    structure: Structure
    aspects: list[Aspect]
    subjects: list[str] = field(default_factory=list)
    dimensions: list[str] = field(default_factory=list)
    dimensions_from_question: bool = False
    breadth: Literal["focused", "broad"] = "focused"
    premise: str | None = None
    reasons: list[str] = field(default_factory=list)

    @property
    def multi_aspect(self) -> bool:
        """! @brief True when the question has more than one aspect to cover."""
        return len(self.aspects) > 1

    @property
    def sub_questions(self) -> list[str]:
        """! @brief Search query of every aspect, in order."""
        return [aspect.query for aspect in self.aspects]

    def to_dict(self) -> dict:
        """!
        @brief Serialise the analysis for the API.
        @return Dict with every field except the question; aspects are serialised too.
        """
        return {
            "answer_type": self.answer_type,
            "structure": self.structure,
            "subjects": self.subjects,
            "dimensions": self.dimensions,
            "dimensions_from_question": self.dimensions_from_question,
            "breadth": self.breadth,
            "premise": self.premise,
            "aspects": [a.to_dict() for a in self.aspects],
            "reasons": self.reasons,
        }


def analyze_question(question: str) -> QueryAnalysis:
    """!
    @brief Classify a question and split it into the aspects the evidence and answer must cover.
    @details Checked in order: comparison (in any part) -> summary request -> multi-part question ->
    relationship -> explanation -> single factual question.
    @param question The user's question.
    @return The analysis.
    """
    q = " ".join(question.strip().split())
    premise, parts = _split_parts(q)

    comparison = None
    for index, part in enumerate(parts):
        comparison = _comparison(part)
        if comparison:
            subjects, focus, dimensions = comparison
            extra_parts = [p for i, p in enumerate(parts) if i != index]
            return _comparison_analysis(q, subjects, focus, dimensions, extra_parts, premise)

    summary = _SUMMARY.match(q)
    if summary:
        if len(parts) > 1:
            topics = [_SUMMARY.sub("", p, count=1).strip(" ?.!") for p in parts]
        else:
            topics = _summary_topics(q[summary.end() :])
        aspects = (
            [_part_aspect(t, _with_context(t, i, topics), _referenced(t, i, topics)) for i, t in enumerate(topics)]
            if len(topics) > 1
            else [Aspect(q, q, "question")]
        )
        reason = f"Summary request covering {len(topics)} topic(s); retrieve broader context."
        return QueryAnalysis(q, "summarization", "sections", aspects, breadth="broad", reasons=[reason])

    if len(parts) > 1:
        aspects = []
        for i, part in enumerate(parts):
            query = _with_context(part, i, parts)
            aspects.append(_part_aspect(part, f"{premise} {query}" if premise else query, _referenced(part, i, parts)))
        reason = f"Question has {len(parts)} parts; each needs its own evidence."
        return QueryAnalysis(q, "multi_part", "sections", aspects, premise=premise, reasons=[reason])

    aspect = [Aspect(q, q, "question")]
    if _RELATIONSHIP.search(q):
        return QueryAnalysis(q, "relationship", "bullets", aspect, premise=premise, reasons=["Relationship question."])
    if _EXPLANATION.search(parts[0] if parts else q):
        return QueryAnalysis(q, "explanation", "bullets", aspect, premise=premise, reasons=["Explanation question."])
    return QueryAnalysis(q, "factual", "direct", aspect, premise=premise, reasons=["Single factual question."])


# ------------------------------------------------------------------ parts
def _split_parts(q: str) -> tuple[str | None, list[str]]:
    """!
    @brief Split into question parts; leading statements and conditions become the premise.
    @details Sentences are split into clauses; clauses under three words are merged into the previous
    one. Parts without terminal punctuation get a "?".
    @param q Whitespace-normalised question.
    @return (premise or None, parts); [q] as the only part when no clause looks like a question.
    """
    premise: list[str] = []
    parts: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(q):
        clauses = [c.strip(" ,;") for c in _CLAUSE_SPLIT.split(sentence) if c and c.strip(" ,;")]
        merged: list[str] = []
        for clause in clauses:
            if merged and len(clause.split()) < 3:
                merged[-1] = f"{merged[-1]} {clause}"  # too short to stand alone
            else:
                merged.append(clause)
        for clause in merged:
            is_question = bool(_QUESTION_START.match(clause) or _WH_AFTER_COMMA.search(clause)) or clause.endswith("?")
            if not parts and (_SUBORDINATE_START.match(clause) or not is_question):
                premise.append(clause.rstrip("?"))
            else:
                parts.append(clause if clause.endswith(("?", ".", "!")) else clause + "?")
    if not parts:
        return None, [q]
    return (" ".join(premise) or None), parts


def _part_aspect(label: str, query: str, context_terms: list[str] | None = None) -> Aspect:
    """!
    @brief Build a "part" aspect from a question clause.
    @param label The clause (trailing punctuation is stripped).
    @param query Search query for the clause.
    @param context_terms Terms borrowed from the part it refers back to.
    @return The aspect, with the clause's content terms as its terms.
    """
    return Aspect(label.rstrip("?.! "), query, "part", content_terms(label), context_terms or [])


def _referenced(part: str, index: int, parts: list[str]) -> list[str]:
    """!
    @brief Terms of the previous part, for a short part that refers back to it ("the action taken for each").
    @param part The current part.
    @param index Position of the part.
    @param parts All parts.
    @return Content terms of the previous part, or [] when the part stands on its own.
    """
    if index and _PRONOUN_REF.search(part) and len(content_terms(part)) <= 2:
        return content_terms(parts[index - 1])
    return []


def _with_context(part: str, index: int, parts: list[str]) -> str:
    """!
    @brief Follow-on parts ("who owns it?", "which is done in SQL?") borrow the previous part's terms.
    @param part The current part.
    @param index Position of the part.
    @param parts All parts.
    @return The part, with the previous part's content terms appended when it refers back or is short.
    """
    if index and (_PRONOUN_REF.search(part) or len(content_terms(part)) < 3):
        return f"{part} {' '.join(content_terms(parts[index - 1]))}"
    return part


def _summary_topics(topic: str) -> list[str]:
    """!
    @brief Split the object of a summary request into topics ("X, Y and Z").
    @param topic Text after the summary verb.
    @return The topics, or [topic] unless every piece has at least two words and a content term.
    """
    topic = topic.strip(" ?.!")
    pieces = [p.strip(" ,") for p in re.split(r",?\s+(?:and|including|as well as)\s+|,\s+", topic) if p.strip(" ,")]
    pieces = [_LEADING_ARTICLE.sub("", p) for p in pieces]
    if len(pieces) < 2 or any(len(content_terms(p)) < 1 or len(p.split()) < 2 for p in pieces):
        return [topic]
    return pieces


# ------------------------------------------------------------ comparison
def _comparison(part: str) -> tuple[list[str], str, list[str]] | None:
    """!
    @brief Return (subjects, focus words, explicit dimensions) when the clause compares two or more items.
    @details Tries, in order: pair patterns ("how does A differ from B"), list patterns ("compare A,
    B and C"), "A rather than B", "A or B" choices, then a plain enumeration. Rejects duplicate,
    long (> 6 words), numeric or content-free items.
    @param part One question clause.
    @return (subjects, focus words, dimensions), or None when the clause is not a comparison.
    """
    text = part.strip()
    dimensions: list[str] = []
    if tail := _DIMENSION_TAIL.search(text):
        dimensions = [d for d in _clean_items(_LIST_SPLIT.split(tail.group("dims"))) if d]
        text = text[: tail.start()]

    subjects: list[str] | None = None
    for pattern in _PAIR_PATTERNS:
        if match := pattern.search(text):
            subjects = _clean_items([match.group("a"), match.group("b")])
            break
    if subjects is None:
        for pattern in _LIST_PATTERNS:
            if match := pattern.search(text):
                subjects = _clean_items(_LIST_SPLIT.split(match.group("list")))
                break
    if subjects is None and _CHOICE_START.match(text) and (choice := _CHOICE.search(text)):
        subjects = _clean_items([_phrase_before(text[: choice.start()]), _phrase_after(text[choice.end() :])])
    if subjects is None and _CHOICE_START.match(text) and re.search(r"\s+or\s+", text):
        left, right = re.split(r"\s+or\s+", text, maxsplit=1)
        subjects = _clean_items([_phrase_before(left), _phrase_after(right)])
    if subjects is None:
        subjects = _enumeration(text)
    if not subjects or len(subjects) < 2 or len({s.lower() for s in subjects}) < len(subjects):
        return None
    if any(len(s.split()) > 6 or not content_terms(s) or re.fullmatch(r"[\d.,%\s]+", s) for s in subjects):
        return None

    subjects = _share_head_noun(subjects)
    item_terms = {t for s in subjects for t in subject_terms(s)}
    focus_words = [
        w
        for w in tokenize(text)
        if (w not in STOPWORDS or w in _FOCUS_KEEP)
        and normalize_token(w) not in item_terms
        and normalize_token(w) not in _COMPARISON_WORDS
        and w not in _COMPARISON_WORDS
    ]
    return subjects, " ".join(dict.fromkeys(focus_words)), dimensions


def _enumeration(text: str) -> list[str] | None:
    """!
    @brief Three or more short items ("A, B and C ...") in a question clause.
    @param text Question clause.
    @return The items (each at most four words), or None when there is no such enumeration.
    """
    match = _ENUMERATION.search(text)
    if not match or re.search(r"\d", match.group("items")):
        return None
    raw = [p for p in _LIST_SPLIT.split(match.group("items")) if p]
    if len(raw) < 3:
        return None
    first, *middle, last = raw
    first = _phrase_before(first)
    width = max(len(m.split()) for m in [first, *middle] if m) if first else 1
    words = last.split()
    tail = words[:width]
    if len(words) > width and _NOUN_SUFFIX.search(words[width].lower()) and words[width].islower():
        tail.append(words[width])  # shared head noun: "first-touch and position-based attribution"
    items = _clean_items([first, *middle, " ".join(tail)])
    if len(items) < 3 or any(len(i.split()) > 4 for i in items):
        return None
    return items


def _share_head_noun(subjects: list[str]) -> list[str]:
    """!
    @brief 'HNSW and IVF indexes' -> 'HNSW indexes', 'IVF indexes' (shared head noun on the last item).
    @param subjects Compared items.
    @return Items with the head noun distributed, or the input unchanged.
    """
    *earlier, last = subjects
    words = last.split()
    head = words[-1]
    if (
        len(words) == 2
        and all(len(s.split()) == 1 for s in earlier)
        and head.islower()
        and _NOUN_SUFFIX.search(head)
        and not any(head.lower() in s.lower() for s in earlier)
    ):
        return [f"{s} {head}" for s in earlier] + [last]
    return subjects


def _phrase_before(text: str) -> str:
    """!
    @brief Noun phrase ending at the end of ``text``, scanning backwards until a breaker word or comma.
    @param text Text before "or" / "rather than".
    @return Up to four words.
    """
    words: list[str] = []
    for word in reversed(text.replace(",", " , ").split()):
        clean = word.strip("?.!;:\"'()").lower()
        if word == "," or not clean or clean in _PHRASE_BREAKERS or len(words) >= 4:
            break
        words.insert(0, word.strip("?.!;:\"'()"))
    return " ".join(words)


def _phrase_after(text: str) -> str:
    """!
    @brief Noun phrase at the start of ``text``, skipping leading breaker words, ending at punctuation or a breaker.
    @param text Text after "or" / "rather than".
    @return Up to four words.
    """
    words: list[str] = []
    for word in text.split():
        clean = word.strip("?.!;:\"'(),").lower()
        if not words and clean in _PHRASE_BREAKERS:
            continue  # skip leading "with", "the", ...
        if not clean or clean in _PHRASE_BREAKERS or len(words) >= 4:
            break
        words.append(word.strip("?.!;:\"'(),"))
        if word.endswith((",", "?", ".", "!")):
            break
    return " ".join(words)


def _clean_items(items: list[str]) -> list[str]:
    """!
    @brief Strip punctuation, leading articles and a trailing "approach"/"option" from items.
    @param items Raw items.
    @return Non-empty cleaned items.
    """
    cleaned = []
    for item in items:
        item = item.strip(" ,;:?.!\"'")
        while _LEADING_ARTICLE.match(item):
            item = _LEADING_ARTICLE.sub("", item, count=1)
        item = re.sub(r"\s+(?:approach|option)$", "", item)
        if item:
            cleaned.append(item)
    return cleaned


def _comparison_analysis(
    q: str, subjects: list[str], focus: str, dimensions: list[str], extra_parts: list[str], premise: str | None
) -> QueryAnalysis:
    """!
    @brief Build the analysis for a comparison question.
    @details One "subject" aspect per item, matched on terms distinctive to that item; extra
    question parts become "part" aspects. Table dimensions come from the question or the defaults.
    @param q The full question.
    @param subjects Compared items.
    @param focus Focus words appended to each item's search query.
    @param dimensions Dimensions named in the question.
    @param extra_parts Other question parts.
    @param premise Leading statement/condition, if any.
    @return The comparison analysis.
    """
    term_lists = [subject_terms(s) for s in subjects]
    counts: dict[str, int] = {}
    for terms in term_lists:
        for t in set(terms):
            counts[t] = counts.get(t, 0) + 1
    aspects = []
    for subject, terms in zip(subjects, term_lists, strict=True):
        distinctive = [t for t in terms if counts[t] == 1] or terms
        query = f"{subject} {focus}".strip() if focus else f"What is {subject}?"
        aspects.append(Aspect(subject, query, "subject", distinctive))
    names = " ".join(subjects)
    for part in extra_parts:
        aspects.append(_part_aspect(part, f"{part} {names}"))
    explicit = dimensions + [p.rstrip("?.! ") for p in extra_parts]
    reason = f"Comparison of {', '.join(subjects)}; every item needs its own evidence."
    return QueryAnalysis(
        q,
        "comparison",
        "table",
        aspects,
        subjects=subjects,
        dimensions=explicit or list(DEFAULT_COMPARISON_DIMENSIONS),
        dimensions_from_question=bool(explicit),
        premise=premise,
        reasons=[reason],
    )
