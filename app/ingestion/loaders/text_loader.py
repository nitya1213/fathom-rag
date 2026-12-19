"""Plain text and Markdown loaders."""

from __future__ import annotations

import re

from app.ingestion.loaders.base import DocumentLoader, PageText, ParsedDocument, decode_text

_MD_TITLE_RE = re.compile(r"^\s*#\s+(.+)$", re.MULTILINE)


class TextLoader(DocumentLoader):
    document_type = "txt"
    extensions = (".txt",)

    def load(self, content: bytes, filename: str) -> ParsedDocument:
        text = decode_text(content)
        return ParsedDocument(filename=filename, document_type=self.document_type, pages=[PageText(text)])


class MarkdownLoader(DocumentLoader):
    """Keeps Markdown syntax so the chunker can use headings as structure."""

    document_type = "markdown"
    extensions = (".md", ".markdown")

    def load(self, content: bytes, filename: str) -> ParsedDocument:
        text = decode_text(content)
        metadata = {}
        if match := _MD_TITLE_RE.search(text):
            metadata["title"] = match.group(1).strip()
        return ParsedDocument(
            filename=filename, document_type=self.document_type, pages=[PageText(text)], metadata=metadata
        )
