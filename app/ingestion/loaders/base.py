"""!
@file base.py
@brief Loader interface and the parsed-document model.
@author nitya
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class PageText:
    """!
    @brief Text of one logical page (PDF page) or the whole file for page-less formats.
    @par Fields
    - page_number: 1-based PDF page number, or None for page-less formats.
    """

    text: str
    page_number: int | None = None


@dataclass
class ParsedDocument:
    """!
    @brief Output of a loader: raw page texts plus file metadata.
    @par Fields
    - document_type: "pdf", "txt" or "markdown".
    - metadata: Format-specific metadata (PDF info fields, Markdown title).
    """

    filename: str
    document_type: str
    pages: list[PageText]
    metadata: dict = field(default_factory=dict)

    @property
    def page_count(self) -> int | None:
        """!
        @brief Number of pages for PDFs.
        @return The page count, or None for page-less formats.
        """
        if self.document_type == "pdf":
            return len(self.pages)
        return None


class DocumentLoader(ABC):
    """!
    @brief Extracts raw text from file bytes. Loaders must not perform cleaning or chunking.
    @par Fields
    - document_type: Type name stored with the document.
    - extensions: Lower-case file extensions this loader handles (with the dot).
    """

    document_type: str
    extensions: tuple[str, ...]

    @abstractmethod
    def load(self, content: bytes, filename: str) -> ParsedDocument:
        """!
        @brief Extract the text of a file.
        @param content Raw file bytes.
        @param filename Original file name (used in metadata and error messages).
        @return The parsed document.
        """
        ...


def decode_text(content: bytes) -> str:
    """!
    @brief Decode bytes as UTF-8 (with BOM handling), falling back to latin-1.
    @details A UTF-16 byte order mark makes UTF-16 the first attempt.
    @param content Raw file bytes.
    @return The decoded text (latin-1 never fails, so this always returns).
    """
    encodings = ["utf-8-sig"]
    if content[:2] in (b"\xff\xfe", b"\xfe\xff"):
        encodings.insert(0, "utf-16")
    for encoding in encodings:
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1")
