"""Structure-aware recursive chunker.

Strategy (in priority order):
1. Split each page into sections at headings (Markdown ``#`` headings, or heading-like
   lines in plain text/PDF). Chunks never cross page or section boundaries, which keeps
   citations precise (page numbers stay correct).
2. Pack whole paragraphs into chunks up to ``chunk_size`` characters.
3. Paragraphs that are too long are split into sentences, and over-long sentences into words.
4. Consecutive chunks inside a section share ``chunk_overlap`` characters of trailing
   sentences so that facts spanning a boundary remain retrievable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.text_utils import split_sentences
from app.ingestion.loaders.base import PageText

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_MIN_CHUNK_CHARS = 25


@dataclass
class ChunkDraft:
    text: str
    page_number: int | None
    section: str | None


@dataclass
class _Section:
    title: str | None
    body: str
    page_number: int | None


class TextChunker:
    def __init__(self, chunk_size: int = 900, chunk_overlap: int = 150) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ------------------------------------------------------------------ API
    def chunk(self, pages: list[PageText], document_type: str) -> list[ChunkDraft]:
        drafts: list[ChunkDraft] = []
        for section in self._sections(pages, markdown=document_type == "markdown"):
            for text in self._split_section(section.body):
                if len(text.strip()) >= _MIN_CHUNK_CHARS:
                    drafts.append(ChunkDraft(text=text.strip(), page_number=section.page_number, section=section.title))
        return drafts

    # ------------------------------------------------------------ sections
    def _sections(self, pages: list[PageText], markdown: bool) -> list[_Section]:
        sections: list[_Section] = []
        heading_path: list[tuple[int, str]] = []
        for page in pages:
            current_title = _join_path(heading_path)
            buffer: list[str] = []
            lines = page.text.split("\n")
            for i, line in enumerate(lines):
                level_title = self._heading(line, lines, i, markdown)
                if level_title is None:
                    buffer.append(line)
                    continue
                if "\n".join(buffer).strip():
                    sections.append(_Section(current_title, "\n".join(buffer).strip(), page.page_number))
                buffer = []
                level, title = level_title
                heading_path = [(lvl, t) for lvl, t in heading_path if lvl < level] + [(level, title)]
                current_title = _join_path(heading_path)
            if "\n".join(buffer).strip():
                sections.append(_Section(current_title, "\n".join(buffer).strip(), page.page_number))
        return sections

    @staticmethod
    def _heading(line: str, lines: list[str], index: int, markdown: bool) -> tuple[int, str] | None:
        stripped = line.strip()
        if match := _MD_HEADING.match(stripped):
            return len(match.group(1)), match.group(2).strip()
        if markdown or not stripped or len(stripped) > 70:
            return None
        # Plain text / PDF: short standalone line, no terminal punctuation, Title or UPPER case,
        # followed by text directly or after one blank line (PDF text blocks are blank-separated).
        prev_blank = index == 0 or not lines[index - 1].strip()
        next_has_text = index + 1 < len(lines) and bool(lines[index + 1].strip())
        if not next_has_text and index + 2 < len(lines) and not lines[index + 1].strip():
            next_has_text = bool(lines[index + 2].strip())
        words = stripped.split()
        looks_like_title = (
            stripped[-1] not in ".,;:!?)"
            and len(words) <= 8
            and (stripped.isupper() or sum(w[0].isupper() for w in words if w[0].isalpha()) >= max(1, len(words) - 1))
            and not stripped.startswith(("-", "*"))
            and "|" not in stripped
            and not re.match(r"^\d+[.)]\s", stripped)
        )
        if prev_blank and next_has_text and looks_like_title:
            return 2, stripped.title() if stripped.isupper() else stripped
        return None

    # ------------------------------------------------------------- packing
    def _split_section(self, body: str) -> list[str]:
        units: list[str] = []
        for paragraph in re.split(r"\n\s*\n", body):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            if len(paragraph) <= self.chunk_size:
                units.append(paragraph)
            else:
                units.extend(self._split_long(paragraph))
        return self._pack(units)

    def _split_long(self, paragraph: str) -> list[str]:
        pieces: list[str] = []
        for sentence in split_sentences(paragraph):
            if len(sentence) <= self.chunk_size:
                pieces.append(sentence)
                continue
            words, current = sentence.split(), ""
            for word in words:
                if current and len(current) + len(word) + 1 > self.chunk_size:
                    pieces.append(current)
                    current = word
                else:
                    current = f"{current} {word}".strip()
            if current:
                pieces.append(current)
        return pieces

    def _pack(self, units: list[str]) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        length = 0
        for unit in units:
            added = len(unit) + (2 if current else 0)
            if current and length + added > self.chunk_size:
                chunks.append("\n\n".join(current))
                overlap = self._overlap_tail(current)
                current = [overlap] if overlap else []
                length = len(overlap)
                added = len(unit) + (2 if current else 0)
            current.append(unit)
            length += added
        if current:
            chunks.append("\n\n".join(current))
        return chunks

    def _overlap_tail(self, units: list[str]) -> str:
        """Trailing whole sentences of the previous chunk, up to ``chunk_overlap`` characters."""
        if self.chunk_overlap <= 0:
            return ""
        sentences = split_sentences("\n\n".join(units))
        tail: list[str] = []
        total = 0
        for sentence in reversed(sentences):
            if total + len(sentence) > self.chunk_overlap:
                break
            tail.insert(0, sentence)
            total += len(sentence) + 1
        return " ".join(tail)


def _join_path(path: list[tuple[int, str]]) -> str | None:
    return " > ".join(title for _, title in path) if path else None
