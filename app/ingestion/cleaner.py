"""Text cleaning that removes extraction artefacts while preserving useful structure.

Kept deliberately conservative: Markdown headings, bullet lists and paragraph breaks
are preserved because the chunker relies on them.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from app.ingestion.loaders.base import PageText

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_MULTI_SPACE = re.compile(r"[ \t\u00a0]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_PAGE_NUMBER_LINE = re.compile(r"^\s*(page\s*)?\d+(\s*(of|/)\s*\d+)?\s*$", re.IGNORECASE)
_BULLET_GLYPHS = re.compile(r"^[\u2022\u25cf\u25aa\u2023\u2043]\s*", re.MULTILINE)


def clean_text(text: str) -> str:
    """Normalise unicode, whitespace and common PDF artefacts."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _BULLET_GLYPHS.sub("- ", text)
    lines = [_MULTI_SPACE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def remove_repeated_lines(pages: list[PageText], min_ratio: float = 0.6) -> list[PageText]:
    """Drop running headers/footers and bare page numbers that repeat across PDF pages."""
    if len(pages) < 3:
        return [PageText(_strip_page_numbers(p.text), p.page_number) for p in pages]
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update({line.strip() for line in page.text.split("\n") if line.strip()})
    threshold = max(2, int(len(pages) * min_ratio))
    repeated = {line for line, count in counts.items() if count >= threshold and len(line) < 120}
    cleaned = []
    for page in pages:
        kept = [line for line in page.text.split("\n") if line.strip() not in repeated]
        cleaned.append(PageText(_strip_page_numbers("\n".join(kept)), page.page_number))
    return cleaned


def _strip_page_numbers(text: str) -> str:
    return "\n".join(line for line in text.split("\n") if not _PAGE_NUMBER_LINE.match(line))


def clean_pages(pages: list[PageText], document_type: str) -> list[PageText]:
    if document_type == "pdf":
        pages = remove_repeated_lines(pages)
    return [PageText(clean_text(page.text), page.page_number) for page in pages]
