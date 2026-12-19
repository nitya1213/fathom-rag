"""!
@file validator.py
@brief Post-generation answer validation.
@details
Checks (all deterministic):
1. **Citation validity** - every ``[n]`` / ``[An]`` marker must reference a passage or
   dataset result that was actually provided. Invalid markers are removed and reported.
2. **Sentence support** - each factual sentence is compared with the passages it cites
   (or all passages if uncited): the share of its content words found in the evidence.
3. **Numeric grounding** - every number in the answer must appear in the evidence;
   invented numbers are a common, detectable hallucination.
4. **Verdict / rejection** - answers with too little support are rejected and replaced by
   the insufficient-evidence message.

Claims are sentences, list items and Markdown table rows. Headings are not claims; a
citation on a heading (``**Pricing** [2]``) applies to the uncited claims below it, so
citations may be given per claim or per section.

Faithfulness is reported only when it was actually computed (``None`` for refusals and
for answers without checkable claims). It measures support, not completeness: a faithful
answer can still leave parts of the question unanswered.

Limitations: lexical support cannot detect a claim that reuses source words with a
different meaning, and penalises heavy paraphrasing. It is a guard-rail, not a proof.
@author nitya
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.core.models import RetrievedChunk
from app.core.text_utils import content_terms, extract_numbers, split_sentences
from app.generation.prompts import INSUFFICIENT_EVIDENCE_MESSAGE

_CITATION_RE = re.compile(r"\[\s*(A?\d+(?:\s*[,;]\s*A?\d+)*)\s*\]")
_REFUSAL_PATTERNS = re.compile(
    r"does not contain sufficient information|not contain enough information|insufficient (?:information|evidence)|"
    r"cannot (?:be )?answer(?:ed)? (?:this|that|the question)|no (?:relevant )?information (?:is )?(?:available|provided)|"
    r"not (?:mentioned|covered|specified) in the (?:context|documents|knowledge base)",
    re.IGNORECASE,
)
_LIST_MARKER = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")
_HEADING = re.compile(r"^\s*(?:#{1,6}\s+.*|\*\*[^*]+\*\*:?\s*(?:\[[^\]]+\])?\s*:?)\s*$")
_NOT_STATED = re.compile(r"\bnot (?:stated|covered|mentioned|specified)(?: in the (?:sources|passages))?\b", re.I)

## User-facing explanation of the faithfulness score.
FAITHFULNESS_EXPLANATION = (
    "Share of the answer's factual claims (sentences, list items and table cells) whose content words and "
    "numbers are found in the passages they cite. It is a lexical check: it catches invented facts and "
    "numbers, but not every change of meaning, and it says nothing about whether the answer is complete."
)


@dataclass
class SentenceCheck:
    """!
    @brief Support check result for one claim of the answer.
    @par Fields
    - sentence: The claim text.
    - support: Share of the claim's content words found in its evidence (0..1).
    - citations: Markers the claim was checked against (its own or its section heading's).
    - unsupported_numbers: Numbers in the claim that do not appear in any evidence.
    - inherited_citations: True when the citations come from the section heading, not the claim.
    - section: Heading (or "<column> - <row>" for table cells) the claim sits under.
    """

    sentence: str
    support: float
    supported: bool
    citations: list[str]
    unsupported_numbers: list[str] = field(default_factory=list)
    inherited_citations: bool = False
    section: str | None = None

    def to_dict(self) -> dict:
        """! @brief The check as a dict for the API (support rounded to 3 decimals)."""
        return {
            "claim": self.sentence,
            "section": self.section,
            "citations": self.citations,
            "support": round(self.support, 3),
            "supported": self.supported,
            "unsupported_numbers": self.unsupported_numbers,
            "section_citation": self.inherited_citations,
        }


@dataclass
class ValidationReport:
    """!
    @brief Result of validating one answer.
    @par Fields
    - verdict: supported | partially_supported | unsupported | refused | no_answer.
    - faithfulness: Share of checked claims that are supported; None when not computed.
    - rejected: True when the answer must be replaced by the rejection message.
    - not_calculated_reason: Why faithfulness was not computed, when it is None.
    """

    verdict: str  # supported | partially_supported | unsupported | refused | no_answer
    faithfulness: float | None  # None when not computed (refusal, no checkable claims)
    has_citations: bool
    valid_citations: list[str]
    invalid_citations: list[str]
    unsupported_sentences: list[str]
    unsupported_numbers: list[str]
    rejected: bool
    warnings: list[str] = field(default_factory=list)
    claims: list[SentenceCheck] = field(default_factory=list)
    not_calculated_reason: str | None = None

    @property
    def uncited_claims(self) -> list[str]:
        """! @brief Checked claims that have no citation."""
        return [c.sentence for c in self.claims if not c.citations]

    def to_dict(self) -> dict:
        """! @brief The report as a dict for the API, including per-claim checks and the faithfulness basis."""
        supported = sum(c.supported for c in self.claims)
        return {
            "verdict": self.verdict,
            "faithfulness": None if self.faithfulness is None else round(self.faithfulness, 3),
            "faithfulness_calculated": self.faithfulness is not None,
            "faithfulness_basis": (
                f"{supported} of {len(self.claims)} checked claims supported by their cited passages"
                if self.faithfulness is not None
                else self.not_calculated_reason
            ),
            "checked_claims": len(self.claims),
            "supported_claims": supported,
            "uncited_claims": self.uncited_claims,
            "claims": [c.to_dict() for c in self.claims],
            "has_citations": self.has_citations,
            "valid_citations": self.valid_citations,
            "invalid_citations": self.invalid_citations,
            "unsupported_sentences": self.unsupported_sentences,
            "unsupported_numbers": self.unsupported_numbers,
            "rejected": self.rejected,
            "warnings": self.warnings,
        }


def refusal_report(
    reason: str = "Not calculated: the answer is a refusal, so there are no claims to check.",
) -> ValidationReport:
    """!
    @brief Report for a refusal answer (faithfulness not calculated).
    @param reason Text stored as ``not_calculated_reason``.
    @return A report with verdict ``"refused"``.
    """
    return ValidationReport("refused", None, False, [], [], [], [], False, not_calculated_reason=reason)


def split_claims(answer: str) -> list[tuple[str, list[str], str | None]]:
    """!
    @brief Claims of an answer with the citations and text of the section heading above them.
    @details Table header and separator
    rows, headings and "not stated" cells are skipped. Each table cell is one claim whose
    heading is "<column> - <row>", so a comparison cell is attributed to the item it describes.
    A bare citation following a sentence ("Sentence. [2]") is attached to that sentence.
    @param answer The answer text.
    @return ``(claim_text, heading_citations, heading)`` triples.
    """
    claims: list[tuple[str, list[str], str | None]] = []
    section_citations: list[str] = []
    heading: str | None = None
    header: list[str] = []
    lines = answer.splitlines()
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            header = []
            continue
        if _TABLE_ROW.match(stripped):
            if _TABLE_SEPARATOR.match(stripped):
                continue
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if i + 1 < len(lines) and _TABLE_SEPARATOR.match(lines[i + 1].strip()):
                header = [_CITATION_RE.sub("", c).strip(" *") for c in cells]
                continue
            row = _CITATION_RE.sub("", cells[0]).strip(" *")
            for j, cell in enumerate(cells[1:], 1):
                if not cell or _NOT_STATED.search(cell):
                    continue
                text = cell if len(content_terms(_CITATION_RE.sub("", cell))) >= 3 else f"{row}: {cell}"
                column = header[j] if j < len(header) else None
                claims.append((text, section_citations, f"{column} - {row}" if column else heading))
            continue
        if _HEADING.match(stripped):
            section_citations = parse_citations(stripped)
            heading = _CITATION_RE.sub("", stripped).strip(" #*:")
            continue
        for sentence in split_sentences(_LIST_MARKER.sub("", stripped)):
            if claims and not _CITATION_RE.sub("", sentence).strip(" .;,"):
                claims[-1] = (f"{claims[-1][0]} {sentence}", *claims[-1][1:])  # "Sentence. [2]"
            else:
                claims.append((sentence, section_citations, heading))
    return claims


def parse_citations(text: str) -> list[str]:
    """!
    @brief All citation markers in a text, in order of first appearance, without duplicates.
    @param text Text containing markers such as ``[1]``, ``[2, 3]`` or ``[A1]``.
    @return The markers, e.g. ``["1", "2", "A1"]``.
    """
    markers: list[str] = []
    for group in _CITATION_RE.findall(text):
        for marker in re.split(r"\s*[,;]\s*", group):
            if marker and marker not in markers:
                markers.append(marker)
    return markers


def is_refusal(text: str) -> bool:
    """!
    @brief Whether the text says the information is missing ("does not contain sufficient information", ...).
    @param text The sentence or answer to check.
    @return True if a refusal phrase is found.
    """
    return bool(_REFUSAL_PATTERNS.search(text))


class AnswerValidator:
    """!
    @brief Checks a drafted answer against its sources.
    @details sanitize() drops invalid citations, validate() scores each claim.
    """

    def __init__(self, sentence_support_threshold: float = 0.5, reject_below: float = 0.34) -> None:
        """!
        @brief Create the validator.
        @param sentence_support_threshold Minimum share of a claim's content words found in its evidence.
        @param reject_below Faithfulness below which the answer is rejected as unsupported.
        """
        self.sentence_support_threshold = sentence_support_threshold
        self.reject_below = reject_below

    def sanitize(self, answer: str, n_contexts: int, n_analytics: int = 0) -> tuple[str, list[str]]:
        """!
        @brief Remove citation markers that do not point at provided evidence.
        @param answer The raw answer text.
        @param n_contexts Number of passages provided ([1]..[n]).
        @param n_analytics Number of analytics results provided ([A1]..[An]).
        @return ``(cleaned answer, invalid markers)``.
        """
        invalid: list[str] = []

        def _fix(match: re.Match) -> str:
            """!
            @brief Rewrite one citation group, keeping only valid markers and recording the rest.
            @param match Regex match of a citation group.
            @return The rewritten group, or an empty string when no marker is valid.
            """
            kept = []
            for marker in re.split(r"\s*[,;]\s*", match.group(1)):
                if _marker_valid(marker, n_contexts, n_analytics):
                    kept.append(marker)
                elif marker not in invalid:
                    invalid.append(marker)
            return f"[{', '.join(kept)}]" if kept else ""

        return _CITATION_RE.sub(_fix, answer), invalid

    def validate(
        self,
        answer: str,
        contexts: list[RetrievedChunk],
        analytics_texts: list[str] | None = None,
        invalid_citations: list[str] | None = None,
    ) -> ValidationReport:
        """!
        @brief Score every claim of the answer against its cited evidence.
        @details A claim is supported when enough of its content words are in the cited passages and all of its
        numbers appear in the evidence. Verdict: supported (faithfulness >= 0.8), partially_supported
        (>= reject_below) or unsupported (rejected). Short answers that start with a refusal get a refusal report.
        @param answer The sanitised answer.
        @param contexts Retrieved passages in prompt order.
        @param analytics_texts Text of each analytics result ([A1], [A2], ...).
        @param invalid_citations Markers already removed by sanitize(), carried into the report.
        @return The validation report.
        """
        analytics_texts = analytics_texts or []
        invalid = list(invalid_citations or [])
        if not answer.strip():
            report = ValidationReport("no_answer", None, False, [], invalid, [], [], True, ["Empty answer."])
            report.not_calculated_reason = "Not calculated: the answer is empty."
            return report
        citations = parse_citations(answer)
        valid = [c for c in citations if _marker_valid(c, len(contexts), len(analytics_texts))]
        invalid += [c for c in citations if c not in valid and c not in invalid]

        first = split_sentences(answer)[0] if answer.strip() else ""
        if is_refusal(first) and len(content_terms(answer)) < 40:
            report = refusal_report()
            report.has_citations, report.valid_citations, report.invalid_citations = bool(valid), valid, invalid
            return report

        evidence_by_marker = {str(i): c.chunk.searchable_text for i, c in enumerate(contexts, 1)}
        evidence_by_marker.update({f"A{i}": t for i, t in enumerate(analytics_texts, 1)})
        all_evidence = "\n".join(evidence_by_marker.values())
        evidence_numbers = extract_numbers(all_evidence)

        checks: list[SentenceCheck] = []
        for sentence, heading_citations, heading in split_claims(answer):
            terms = content_terms(_CITATION_RE.sub("", sentence))
            if len(terms) < 3 or is_refusal(sentence):
                continue  # connectives, "In summary:", stated limitations etc.
            own = [m for m in parse_citations(sentence) if m in evidence_by_marker]
            inherited = not own and any(m in evidence_by_marker for m in heading_citations)
            cited = own or [m for m in heading_citations if m in evidence_by_marker]
            evidence = "\n".join(evidence_by_marker[m] for m in cited) if cited else all_evidence
            evidence_terms = set(content_terms(evidence))
            support = sum(t in evidence_terms for t in terms) / len(terms)
            if cited and support < self.sentence_support_threshold:
                # Fall back to all evidence: the claim may be supported but mis-cited.
                all_terms = set(content_terms(all_evidence))
                support = max(support, 0.9 * sum(t in all_terms for t in terms) / len(terms))
            numbers = extract_numbers(_CITATION_RE.sub("", sentence))
            bad_numbers = sorted(n for n in numbers if n not in evidence_numbers)
            supported = support >= self.sentence_support_threshold and not bad_numbers
            checks.append(SentenceCheck(sentence, support, supported, cited, bad_numbers, inherited, heading))

        if not checks:
            report = ValidationReport("supported", None, bool(valid), valid, invalid, [], [], False)
            report.not_calculated_reason = "Not calculated: the answer contains no checkable factual claims."
            return report
        faithfulness = sum(c.supported for c in checks) / len(checks)
        unsupported = [c.sentence for c in checks if not c.supported]
        bad_numbers = sorted({n for c in checks for n in c.unsupported_numbers})
        warnings: list[str] = []
        if not valid:
            warnings.append("The answer contains no valid citations.")
        uncited = [c for c in checks if not c.citations]
        if valid and uncited:
            warnings.append(f"{len(uncited)} of {len(checks)} claims have no citation.")
        if invalid:
            warnings.append(f"Removed citations to non-existent sources: {', '.join(invalid)}.")
        if bad_numbers:
            warnings.append(f"Numbers not found in the sources: {', '.join(bad_numbers)}.")
        if faithfulness >= 0.8:
            verdict = "supported"
        elif faithfulness >= self.reject_below:
            verdict = "partially_supported"
        else:
            verdict = "unsupported"
        rejected = verdict == "unsupported"
        return ValidationReport(
            verdict, faithfulness, bool(valid), valid, invalid, unsupported, bad_numbers, rejected, warnings, checks
        )


def _marker_valid(marker: str, n_contexts: int, n_analytics: int) -> bool:
    """!
    @brief Whether a marker points at provided evidence.
    @param marker ``"n"`` for a passage or ``"An"`` for an analytics result.
    @param n_contexts Number of passages.
    @param n_analytics Number of analytics results.
    @return True if the number is in range.
    """
    if marker.startswith("A"):
        return marker[1:].isdigit() and 1 <= int(marker[1:]) <= n_analytics
    return marker.isdigit() and 1 <= int(marker) <= n_contexts


def rejection_message(report: ValidationReport) -> str:
    """!
    @brief Message shown instead of an answer the validator rejected.
    @param report The validation report (for the supported-claims count).
    @return The insufficient-evidence message plus why the draft was withheld.
    """
    supported = sum(c.supported for c in report.claims)
    return (
        f"{INSUFFICIENT_EVIDENCE_MESSAGE} A draft answer was generated but could not be verified against the "
        f"retrieved sources (only {supported} of {len(report.claims)} claims were supported), so it was withheld."
    )
