"""Post-generation answer validation.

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

FAITHFULNESS_EXPLANATION = (
    "Share of the answer's factual claims (sentences, list items and table cells) whose content words and "
    "numbers are found in the passages they cite. It is a lexical check: it catches invented facts and "
    "numbers, but not every change of meaning, and it says nothing about whether the answer is complete."
)


@dataclass
class SentenceCheck:
    sentence: str
    support: float
    supported: bool
    citations: list[str]
    unsupported_numbers: list[str] = field(default_factory=list)
    inherited_citations: bool = False
    section: str | None = None

    def to_dict(self) -> dict:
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
        return [c.sentence for c in self.claims if not c.citations]

    def to_dict(self) -> dict:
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
    return ValidationReport("refused", None, False, [], [], [], [], False, not_calculated_reason=reason)


def split_claims(answer: str) -> list[tuple[str, list[str], str | None]]:
    """Claims of an answer with the citations and text of the section heading above them.

    Returns ``(claim_text, heading_citations, heading)`` triples. Table header and separator
    rows, headings and "not stated" cells are skipped. Each table cell is one claim whose
    heading is "<column> - <row>", so a comparison cell is attributed to the item it describes.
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
    markers: list[str] = []
    for group in _CITATION_RE.findall(text):
        for marker in re.split(r"\s*[,;]\s*", group):
            if marker and marker not in markers:
                markers.append(marker)
    return markers


def is_refusal(text: str) -> bool:
    return bool(_REFUSAL_PATTERNS.search(text))


class AnswerValidator:
    """Checks a drafted answer against its sources: ``sanitize`` drops invalid citations, ``validate`` scores each claim."""

    def __init__(self, sentence_support_threshold: float = 0.5, reject_below: float = 0.34) -> None:
        self.sentence_support_threshold = sentence_support_threshold
        self.reject_below = reject_below

    def sanitize(self, answer: str, n_contexts: int, n_analytics: int = 0) -> tuple[str, list[str]]:
        """Remove citation markers that do not point at provided evidence."""
        invalid: list[str] = []

        def _fix(match: re.Match) -> str:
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
    if marker.startswith("A"):
        return marker[1:].isdigit() and 1 <= int(marker[1:]) <= n_analytics
    return marker.isdigit() and 1 <= int(marker) <= n_contexts


def rejection_message(report: ValidationReport) -> str:
    supported = sum(c.supported for c in report.claims)
    return (
        f"{INSUFFICIENT_EVIDENCE_MESSAGE} A draft answer was generated but could not be verified against the "
        f"retrieved sources (only {supported} of {len(report.claims)} claims were supported), so it was withheld."
    )
