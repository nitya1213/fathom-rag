"""!
@file parser.py
@brief File validation and loader dispatch.
@author nitya
"""

from __future__ import annotations

from pathlib import Path

from app.core.exceptions import EmptyDocumentError, FileTooLargeError, UnsupportedFileTypeError
from app.ingestion.loaders import DocumentLoader, MarkdownLoader, ParsedDocument, PdfLoader, TextLoader


class DocumentParser:
    """!
    @brief Validates uploads and routes them to the right loader by extension.
    """

    def __init__(self, allowed_extensions: tuple[str, ...], max_bytes: int) -> None:
        """!
        @brief Register the built-in loaders by extension.
        @param allowed_extensions Extensions accepted by configuration (e.g. ".pdf"); case-insensitive.
        @param max_bytes Maximum upload size in bytes.
        """
        self.allowed_extensions = tuple(ext.lower() for ext in allowed_extensions)
        self.max_bytes = max_bytes
        self._loaders: dict[str, DocumentLoader] = {}
        for loader in (PdfLoader(), TextLoader(), MarkdownLoader()):
            for ext in loader.extensions:
                self._loaders[ext] = loader

    def validate(self, filename: str, content: bytes) -> str:
        """!
        @brief Return the normalised extension or raise a validation error.
        @param filename Original file name (only its extension is used).
        @param content Raw file bytes.
        @return The lower-case extension, e.g. ".pdf".
        @throws UnsupportedFileTypeError If the extension is not allowed or has no loader.
        @throws EmptyDocumentError If the file is empty.
        @throws FileTooLargeError If the file is larger than max_bytes.
        """
        ext = Path(filename).suffix.lower()
        if ext not in self.allowed_extensions or ext not in self._loaders:
            allowed = ", ".join(sorted(self.allowed_extensions))
            raise UnsupportedFileTypeError(f"Unsupported file type '{ext or 'none'}'. Allowed: {allowed}.")
        if len(content) == 0:
            raise EmptyDocumentError(f"'{filename}' is empty.")
        if len(content) > self.max_bytes:
            raise FileTooLargeError(
                f"'{filename}' is {len(content) / 1_048_576:.1f} MB; the limit is "
                f"{self.max_bytes / 1_048_576:.1f} MB."
            )
        return ext

    def parse(self, filename: str, content: bytes) -> ParsedDocument:
        """!
        @brief Validate a file and extract its text with the matching loader.
        @param filename Original file name.
        @param content Raw file bytes.
        @return The parsed document (pages of text plus metadata).
        @throws ValidationError Any error from validate(), or DocumentParsingError for unreadable files.
        """
        ext = self.validate(filename, content)
        return self._loaders[ext].load(content, filename)
