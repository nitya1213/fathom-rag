"""!
@file entity_extractor.py
@brief Rule-based entity and relationship extraction.
@details
Why rules instead of an LLM? Extraction runs at ingestion time over every chunk; a
deterministic extractor is free, fast, reproducible and testable. It is tuned for
definitional/technical prose ("X is calculated using Y", "the dashboard contains Z").
An LLM extractor could be plugged in behind the same ``ExtractionResult`` contract.

Pipeline per document:
1. Candidate entities: headings, bold/backticked terms, acronym definitions, Title Case
   phrases, rule identifiers (e.g. ``DQ-004``) and noun phrases around relation verbs.
2. Relations: verb-pattern matching inside sentences -> (subject, relation, object).
3. Mentions: every sentence is scanned for known entities to record which chunks mention
   which entity, plus weak ``co_occurs_with`` edges for entities sharing a sentence.
4. Normalisation: lower-casing, determiner removal, plural folding and acronym aliasing
   so "KPIs", "the KPI" and "Key Performance Indicator (KPI)" map to one node.
@author nitya
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from app.core.models import Chunk
from app.core.text_utils import STOPWORDS, normalize_token, split_sentences

## (verb phrase, relation name) pairs, longest phrases first so "is calculated using" wins over "uses".
RELATION_PATTERNS: list[tuple[str, str]] = sorted(
    [
        ("is calculated using", "calculated_using"),
        ("is calculated from", "calculated_using"),
        ("is computed from", "calculated_using"),
        ("is computed using", "calculated_using"),
        ("is derived from", "derived_from"),
        ("is used to calculate", "used_to_calculate"),
        ("is used to compute", "used_to_calculate"),
        ("is an input to", "input_to"),
        ("is a component of", "part_of"),
        ("is part of", "part_of"),
        ("belongs to", "belongs_to"),
        ("depends on", "depends_on"),
        ("feeds into", "feeds_into"),
        ("feeds", "feeds_into"),
        ("reads from", "reads_from"),
        ("writes to", "writes_to"),
        ("is stored in", "stored_in"),
        ("is reported in", "reported_in"),
        ("is reported on", "reported_in"),
        ("is displayed on", "displayed_on"),
        ("is owned by", "owned_by"),
        ("is eligible for", "eligible_for"),
        ("qualifies for", "eligible_for"),
        ("is triggered by", "triggered_by"),
        ("is validated by", "validated_by"),
        ("is measured by", "measured_by"),
        ("measures", "measures"),
        ("contains", "contains"),
        ("includes", "includes"),
        ("defines", "defines"),
        ("uses", "uses"),
        ("triggers", "triggers"),
        ("affects", "affects"),
        ("impacts", "affects"),
        ("influences", "affects"),
        ("reduces", "reduces"),
        ("increases", "increases"),
        ("produces", "produces"),
        ("validates", "validates"),
        ("monitors", "monitors"),
        ("tracks", "tracks"),
        ("determines", "determines"),
        ("owns", "owns"),
        ("requires", "requires"),
        ("governs", "governs"),
        ("rewards", "rewards"),
    ],
    key=lambda item: -len(item[0]),
)
_RELATION_RE = re.compile(r"\b(" + "|".join(re.escape(p) for p, _ in RELATION_PATTERNS) + r")\b", re.IGNORECASE)
_RELATION_LOOKUP = {phrase: name for phrase, name in RELATION_PATTERNS}

_DETERMINERS = {
    "the",
    "a",
    "an",
    "each",
    "every",
    "all",
    "any",
    "our",
    "its",
    "their",
    "this",
    "these",
    "that",
    "those",
    "his",
    "her",
    "some",
    "such",
    "both",
    "which",
    "also",
    "only",
    "then",
    "it",
    "they",
    "must",
    "should",
    "following",
    "same",
    "other",
}
_TRAILING_NOUNS = {"table", "job", "task", "team", "led", "derived", "based"}
_PRONOUNS = {"it", "this", "that", "which", "they", "these", "those"}
_GENERIC_TERMS = {
    "overview",
    "introduction",
    "summary",
    "purpose",
    "scope",
    "note",
    "example",
    "definition",
    "background",
    "reference",
    "content",
    "faq",
    "detail",
    "section",
    "document",
    "value",
    "step",
    "question",
    "answer",
    "synthetic",
    "synthetic document",
    "version",
    "change log",
    "glossary",
    "table of content",
    "appendix",
    "critical",
    "warning",
    "high",
    "low",
    "medium",
    "severity",
    "yes",
    "no",
}
_MAX_COOCCURRING = 6
_QUESTION_HEADING = re.compile(r"^(how|what|why|when|where|who|which|can|do|does|is|are)\b", re.I)
_OBJECT_STOP = re.compile(
    r"\b(?:from|for|in|on|at|by|within|during|when|if|because|where|whose|while|so|than|over|after|"
    r"before|until|unless|via|across|into|to|with|without|whereas|since|who|which|that)\b",
    re.IGNORECASE,
)
_SUBJECT_SPLIT = re.compile(r"[,;:()\[\]]|\b(?:and|or|but|when|if|because|while|where|then)\b", re.IGNORECASE)
_SUBJECT_CUT = re.compile(
    r"\b(?:above|below|in|on|at|for|from|with|within|during|over|under|after|before|than|by|across)\b|\d"
)
_LEADING_FILLER = {"so", "thus", "therefore", "then", "also", "and", "but", "hence", "however"}
_TRAILING_FILLER = {
    "is",
    "are",
    "was",
    "were",
    "also",
    "directly",
    "typically",
    "usually",
    "always",
    "often",
    "only",
    "strongly",
    "negatively",
    "positively",
    "not",
    "never",
    "must",
    "should",
    "can",
    "will",
    "either",
    "therefore",
    "thus",
    "then",
    "both",
}
_CLAUSE_STARTERS = {
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "has",
    "have",
    "had",
    "can",
    "could",
    "will",
    "would",
    "must",
    "should",
    "may",
    "might",
    "do",
    "does",
    "did",
    "not",
    "but",
    "while",
    "although",
    "however",
    "yet",
    "so",
    "then",
    "how",
    "what",
    "when",
    "where",
    "why",
    "who",
    "which",
    "whether",
    "it",
    "they",
    "this",
    "these",
    "those",
    "expressed",
}
_OBJECT_PRONOUNS = {"them", "it", "its", "their", "they", "him", "her", "us"}
_LIST_SPLIT = re.compile(r",\s*(?:and\s+|or\s+)?|\s+(?:and|or)\s+", re.IGNORECASE)
_MD_MARKUP = re.compile(r"(\*\*|`|\*)")
_BOLD_RE = re.compile(r"\*\*([^*\n]{2,60})\*\*|`([^`\n]{2,60})`")
_ACRONYM_DEF_RE = re.compile(r"\b((?:[A-Z][a-z]+[\s-]){1,5}[A-Z][a-z]+)\s*\(([A-Z]{2,6})s?\)")
_TITLE_PHRASE_RE = re.compile(r"\b([A-Z][a-z]+(?:[\s-](?:of\s)?[A-Z][a-z]+){1,4})\b")
_RULE_ID_RE = re.compile(r"\b([A-Z]{2,5}-\d{2,4})\b")
_SNAKE_ID_RE = re.compile(r"\b([a-z]+(?:_[a-z0-9]+){1,5})\b")
_ACRONYM_RE = re.compile(r"\b([A-Z]{2,6})s?\b")
_IGNORED_ACRONYMS = {
    "INR",
    "USD",
    "UTC",
    "ID",
    "IDS",
    "API",
    "FAQ",
    "PDF",
    "CSV",
    "AND",
    "OR",
    "NOT",
    "SYNTHETIC",
    "NOTE",
}

_METRIC_WORDS = {
    "rate",
    "ratio",
    "count",
    "score",
    "kpi",
    "average",
    "total",
    "percentage",
    "revenue",
    "margin",
    "cost",
    "metric",
    "retention",
    "index",
    "latency",
    "utilization",
    "utilisation",
    "precision",
    "recall",
}
_DATA_WORDS = {
    "table",
    "dataset",
    "pipeline",
    "job",
    "dashboard",
    "report",
    "view",
    "warehouse",
    "source",
    "dag",
    "layer",
}
_RULE_WORDS = {"rule", "policy", "threshold", "guideline", "check", "sla", "requirement"}
_ROLE_WORDS = {
    "analyst",
    "team",
    "owner",
    "manager",
    "engineer",
    "partner",
    "lead",
    "director",
    "committee",
    "steward",
    "sponsor",
}


@dataclass
class Relation:
    """!
    @brief One extracted (source, relation, target) triple with its provenance.
    @par Fields
    - source: Entity key of the subject.
    - target: Entity key of the object.
    - sentence: The sentence it was found in (first 300 characters), kept as evidence.
    """

    source: str
    relation: str
    target: str
    chunk_id: str
    document_id: str
    sentence: str


@dataclass
class EntityInfo:
    """!
    @brief An extracted entity.
    @par Fields
    - key: Canonical (normalised) entity key, used as the graph node id.
    - label: Display label: the most common surface form in the document.
    - entity_type: One of rule, data_asset, metric, actor, concept.
    - chunk_ids: Chunks that mention the entity.
    - mentions: Number of sentence mentions found in pass 3.
    """

    key: str
    label: str
    entity_type: str
    chunk_ids: set[str] = field(default_factory=set)
    mentions: int = 0


@dataclass
class ExtractionResult:
    """!
    @brief Everything extracted from one document.
    @par Fields
    - entities: Entities by key.
    - aliases: Acronym key -> expansion key (e.g. "kpi" -> "key performance indicator").
    """

    document_id: str
    entities: dict[str, EntityInfo] = field(default_factory=dict)
    relations: list[Relation] = field(default_factory=list)
    aliases: dict[str, str] = field(default_factory=dict)


def strip_markup(text: str) -> str:
    """!
    @brief Remove list markers, heading hashes and bold/code markup from Markdown text.
    @param text Markdown text.
    @return Plain text.
    """
    text = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    return _MD_MARKUP.sub("", text)


def normalize_entity(text: str) -> str | None:
    """!
    @brief Canonical key for an entity mention, or ``None`` if it is not a plausible entity.
    @details Lower-cases, strips punctuation, leading determiners/numbers, trailing stopwords and trailing
    nouns like "table" or "team", and folds plurals. Rejects empty, over-long (more than 6 words), numeric
    and generic terms.
    @param text The surface form.
    @return The key, or None.
    """
    text = _MD_MARKUP.sub("", text)
    text = re.sub(r"[^\w\s-]", " ", text.lower())
    tokens = text.split()
    while tokens and (tokens[0] in _DETERMINERS or tokens[0].isdigit()):
        tokens.pop(0)
    while tokens and (tokens[-1] in _DETERMINERS or tokens[-1] in STOPWORDS):
        tokens.pop()
    if not tokens or len(tokens) > 6:
        return None
    if all(t in STOPWORDS or t in _DETERMINERS for t in tokens):
        return None
    while len(tokens) > 1 and tokens[-1] in _TRAILING_NOUNS:
        tokens.pop()  # "fact_orders table" / "data platform team" -> same node as the bare name
    key = " ".join(normalize_token(t) if "_" not in t and "-" not in t else t for t in tokens)
    if len(key) < 3 or len(key) > 60 or key.replace(" ", "").isdigit() or key in _GENERIC_TERMS:
        return None
    return key


def classify_entity(key: str) -> str:
    """!
    @brief Guess an entity type from its words.
    @param key Entity key.
    @return ``"rule"``, ``"data_asset"``, ``"metric"``, ``"actor"`` or ``"concept"`` (checked in that order).
    """
    tokens = set(key.replace("-", " ").replace("_", " ").split())
    if _RULE_ID_RE.match(key.upper()) or tokens & _RULE_WORDS:
        return "rule"
    if "_" in key or tokens & _DATA_WORDS:
        return "data_asset"
    if tokens & _METRIC_WORDS:
        return "metric"
    if tokens & _ROLE_WORDS:
        return "actor"
    return "concept"


class EntityExtractor:
    """!
    @brief Finds entities and typed relations in a document's chunks for the knowledge graph.
    @details Entry point is extract().
    """

    def __init__(self, max_objects: int = 6) -> None:
        """!
        @brief Create the extractor.
        @param max_objects Maximum number of objects taken from one relation's list ("contains A, B and C").
        """
        self.max_objects = max_objects

    # ----------------------------------------------------------------- API
    def extract(self, document_id: str, chunks: list[Chunk]) -> ExtractionResult:
        """!
        @brief Run the three extraction passes over a document.
        @details Pass 1 collects acronym aliases, pass 2 candidate entities and explicit relations, pass 3
        mentions and co-occurrence edges (only for sentences with at most _MAX_COOCCURRING entities and pairs
        without an explicit relation).
        @param document_id The document id.
        @param chunks The document's chunks.
        @return Entities, relations and aliases of the document.
        """
        result = ExtractionResult(document_id=document_id)
        labels: dict[str, Counter[str]] = {}

        def add_entity(surface: str, chunk_id: str | None = None) -> str | None:
            """!
            @brief Normalise a surface form, record it as a label and register the entity.
            @param surface The text as it appears in the document.
            @param chunk_id Chunk the mention came from, if any.
            @return The (alias-resolved) entity key, or None if it is not a plausible entity.
            """
            key = normalize_entity(surface)
            if key is None:
                return None
            key = result.aliases.get(key, key)
            labels.setdefault(key, Counter())[_clean_label(surface)] += 1
            info = result.entities.setdefault(key, EntityInfo(key=key, label=key, entity_type=classify_entity(key)))
            if chunk_id:
                info.chunk_ids.add(chunk_id)
            return key

        # Pass 1: aliases (acronym definitions) so later mentions resolve to the expansion.
        for chunk in chunks:
            for long_form, acronym in _ACRONYM_DEF_RE.findall(chunk.text):
                long_key, short_key = normalize_entity(long_form), normalize_entity(acronym)
                if long_key and short_key and long_key != short_key:
                    result.aliases[short_key] = long_key

        # Pass 2: candidate entities and explicit relations.
        for chunk in chunks:
            heading = chunk.section.split(" > ")[-1] if chunk.section else None
            section_entity = None
            if heading and len(heading.split()) <= 5 and not _QUESTION_HEADING.match(heading):
                section_entity = add_entity(heading, chunk.chunk_id)
            for candidate in self._candidates(chunk.text):
                add_entity(candidate, chunk.chunk_id)
            for sentence in split_sentences(strip_markup(chunk.text)):
                for subject, relation, obj in self._relations_in_sentence(sentence, section_entity):
                    s_key, o_key = add_entity(subject, chunk.chunk_id), add_entity(obj, chunk.chunk_id)
                    if s_key and o_key and s_key != o_key:
                        result.relations.append(
                            Relation(s_key, relation, o_key, chunk.chunk_id, document_id, sentence[:300])
                        )

        # Pass 3: mentions + co-occurrence using the document's entity vocabulary.
        matcher = _EntityMatcher(set(result.entities) | set(result.aliases), result.aliases)
        explicit_pairs = {(r.source, r.target) for r in result.relations}
        for chunk in chunks:
            for sentence in split_sentences(strip_markup(chunk.text)):
                found = matcher.find(sentence)
                for key in found:
                    info = result.entities[key]
                    info.chunk_ids.add(chunk.chunk_id)
                    info.mentions += 1
                ordered = sorted(found) if len(found) <= _MAX_COOCCURRING else []
                for i, a in enumerate(ordered):
                    for b in ordered[i + 1 :]:
                        if (a, b) not in explicit_pairs and (b, a) not in explicit_pairs:
                            result.relations.append(
                                Relation(a, "co_occurs_with", b, chunk.chunk_id, document_id, sentence[:300])
                            )

        for key, info in result.entities.items():
            if labels.get(key):
                info.label = labels[key].most_common(1)[0][0]
        return result

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _candidates(text: str) -> list[str]:
        """!
        @brief Candidate entity surface forms in a chunk.
        @details Bold/backticked terms, acronym long forms, Title Case phrases, rule ids (``DQ-004``),
        snake_case identifiers and acronyms.
        @param text The chunk text (with Markdown).
        @return The candidates (may contain duplicates and non-entities; normalize_entity filters them).
        """
        candidates: list[str] = []
        for bold, code in _BOLD_RE.findall(text):
            candidates.append(re.sub(r"\s*\([^)]*\)", "", bold or code))  # "Customer Acquisition Cost (CAC)"
        candidates.extend(long_form for long_form, _ in _ACRONYM_DEF_RE.findall(text))
        plain = strip_markup(text)
        for sentence in split_sentences(plain):
            for match in _TITLE_PHRASE_RE.finditer(sentence):
                phrase = match.group(1)
                # Skip a phrase that only exists because a sentence starts with a capital.
                if match.start() == 0 and len(phrase.split()) == 2 and phrase.split()[0].lower() in STOPWORDS:
                    continue
                if _QUESTION_HEADING.match(phrase):
                    continue
                candidates.append(phrase)
        candidates.extend(_RULE_ID_RE.findall(text))
        candidates.extend(_SNAKE_ID_RE.findall(text))
        candidates.extend(a for a in _ACRONYM_RE.findall(text) if a not in _IGNORED_ACRONYMS)
        return candidates

    def _relations_in_sentence(self, sentence: str, section_entity: str | None) -> list[tuple[str, str, str]]:
        """!
        @brief Extract (subject, relation, object) triples.
        @details Each relation's object span ends where the next relation phrase starts, and a missing
        subject ("... reads from X and writes to Y") is inherited from the previous relation.
        Relative pronouns ("..., which feeds Y") resolve to the previous object; other pronouns resolve to
        the section entity.
        @param sentence The sentence (markup removed).
        @param section_entity Entity key of the chunk's section heading, if any.
        @return The triples as surface forms.
        """
        triples: list[tuple[str, str, str]] = []
        matches = list(_RELATION_RE.finditer(sentence))
        last_subject: str | None = None
        last_objects: list[str] = []
        for i, match in enumerate(matches):
            relation = _RELATION_LOOKUP[match.group(1).lower()]
            segment_start = matches[i - 1].end() if i else 0
            subject = self._subject(sentence[segment_start : match.start()])
            if subject in {"which", "that"}:
                subject = last_objects[0] if last_objects else section_entity
            elif subject in _PRONOUNS:
                subject = section_entity
            elif subject is None:
                subject = last_subject
            end = matches[i + 1].start() if i + 1 < len(matches) else len(sentence)
            objects = self._objects(sentence[match.end() : end])
            if subject:
                triples.extend((subject, relation, obj) for obj in objects)
                last_subject = subject
            last_objects = objects
        return triples

    @staticmethod
    def _subject(segment: str) -> str | None:
        """!
        @brief Head noun phrase of the clause right before the relation phrase (``None`` if empty).
        @param segment Text between the previous relation phrase (or sentence start) and this one.
        @return Up to the last 5 words of the head phrase, a lower-cased pronoun, or None.
        """
        clause = _SUBJECT_SPLIT.split(segment)[-1].strip()
        head = _SUBJECT_CUT.split(clause, maxsplit=1)[0].strip()
        words = head.split()
        while words and words[0].lower() in _LEADING_FILLER:
            words.pop(0)
        while words and words[-1].lower() in _TRAILING_FILLER:
            words.pop()
        words = words[-5:]
        if not words:
            return None
        if len(words) == 1 and words[0].lower() in _PRONOUNS:
            return words[0].lower()
        return " ".join(words)

    def _objects(self, span: str) -> list[str]:
        """!
        @brief Object noun phrases after a relation phrase, split on list separators ("A, B and C").
        @details Stops at a new clause, a pronoun or a long trailing piece; each object is cut at prepositions
        and limited to 5 words.
        @param span Text from the end of the relation phrase to the next relation phrase.
        @return Up to max_objects objects.
        """
        span = re.split(r"[.;:()\[\]]", span, maxsplit=1)[0]
        objects: list[str] = []
        for index, piece in enumerate(_LIST_SPLIT.split(span)):
            piece = piece.strip()
            first = piece.split()[0].lower() if piece else ""
            if not piece or first in _CLAUSE_STARTERS:
                break  # a new clause starts here, not another list item
            piece = _OBJECT_STOP.split(piece, maxsplit=1)[0].strip()
            words = piece.split()
            if not words or any(w.lower() in _OBJECT_PRONOUNS for w in words):
                break
            if index > 0 and len(words) > 5:
                break  # long trailing piece is a clause ("..., and a failure stops the DAG")
            objects.append(" ".join(words[:5]))
            if len(objects) >= self.max_objects:
                break
        return objects


def _clean_label(surface: str) -> str:
    """!
    @brief Display label from a surface form.
    @details Removes markup, extra whitespace, edge punctuation and leading determiners.
    @param surface The text as it appears in the document.
    @return The label (falls back to the cleaned text if every word was a determiner).
    """
    label = re.sub(r"\s+", " ", _MD_MARKUP.sub("", surface)).strip(" .,:;-")
    words = label.split()
    while words and words[0].lower() in _DETERMINERS:
        words.pop(0)
    return " ".join(words) or label


class _EntityMatcher:
    """! @brief Finds known entity keys inside text via normalised n-gram lookup (longest match first)."""

    def __init__(self, keys: set[str], aliases: dict[str, str]) -> None:
        """!
        @brief Create the matcher.
        @param keys Entity keys and alias keys to look for.
        @param aliases Alias key -> canonical key, applied to matches.
        """
        self.keys = keys
        self.aliases = aliases
        self.max_len = max((len(k.split()) for k in keys), default=1)

    def find(self, text: str) -> set[str]:
        """!
        @brief Canonical keys of all known entities in a text (single stopwords are not matched).
        @param text The sentence to scan.
        @return The matched entity keys.
        """
        tokens = [
            normalize_token(t) if "_" not in t and "-" not in t else t
            for t in re.sub(r"[^\w\s-]", " ", text.lower()).split()
        ]
        found: set[str] = set()
        i = 0
        while i < len(tokens):
            matched = False
            for n in range(min(self.max_len, len(tokens) - i), 0, -1):
                gram = " ".join(tokens[i : i + n])
                if gram in self.keys and not (n == 1 and gram in STOPWORDS):
                    found.add(self.aliases.get(gram, gram))
                    i += n
                    matched = True
                    break
            if not matched:
                i += 1
        return found
