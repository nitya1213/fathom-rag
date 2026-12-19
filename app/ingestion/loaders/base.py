"""Loader interface and the parsed-document model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class PageText:
    """Text of one logical page (PDF page) or the whole file for page-less formats."""

    text: str
    page_number: int | None = None


@dataclass
class ParsedDocument:
    filename: str
    document_type: str
    pages: list[PageText]
    metadata: dict = field(default_factory=dict)

    @property
    def page_count(self) -> int | None:
        if self.document_type == "pdf":
            return len(self.pages)
        return None


class DocumentLoader(ABC):
    """Extracts raw text from file bytes. Loaders must not perform cleaning or chunking."""

    document_type: str
    extensions: tuple[str, ...]

    @abstractmethod
    def load(self, content: bytes, filename: str) -> ParsedDocument: ...


def decode_text(content: bytes) -> str:
    """Decode bytes as UTF-8 (with BOM handling), falling back to latin-1."""
    encodings = ["utf-8-sig"]
    if content[:2] in (b"\xff\xfe", b"\xfe\xff"):
        encodings.insert(0, "utf-16")
    for encoding in encodings:
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1")
