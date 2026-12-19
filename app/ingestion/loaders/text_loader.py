"""!
@file text_loader.py
@brief Plain text and Markdown loaders.
@author nitya
"""

from __future__ import annotations

import re

from app.ingestion.loaders.base import DocumentLoader, PageText, ParsedDocument, decode_text

_MD_TITLE_RE = re.compile(r"^\s*#\s+(.+)$", re.MULTILINE)


class TextLoader(DocumentLoader):
    """!
    @brief Loads a plain text file as a single page without a page number.
    """

    document_type = "txt"
    extensions = (".txt",)

    def load(self, content: bytes, filename: str) -> ParsedDocument:
        """!
        @brief Decode a text file.
        @param content Raw file bytes.
        @param filename Original file name.
        @return A document with one page holding the whole text.
        """
        text = decode_text(content)
        return ParsedDocument(filename=filename, document_type=self.document_type, pages=[PageText(text)])


class MarkdownLoader(DocumentLoader):
    """!
    @brief Keeps Markdown syntax so the chunker can use headings as structure.
    """

    document_type = "markdown"
    extensions = (".md", ".markdown")

    def load(self, content: bytes, filename: str) -> ParsedDocument:
        """!
        @brief Decode a Markdown file and pick up its title.
        @param content Raw file bytes.
        @param filename Original file name.
        @return A document with one page holding the raw Markdown; metadata["title"] is the first
        level-1 heading when there is one.
        """
        text = decode_text(content)
        metadata = {}
        if match := _MD_TITLE_RE.search(text):
            metadata["title"] = match.group(1).strip()
        return ParsedDocument(
            filename=filename, document_type=self.document_type, pages=[PageText(text)], metadata=metadata
        )
