"""File validation and loader dispatch."""

from __future__ import annotations

from pathlib import Path

from app.core.exceptions import EmptyDocumentError, FileTooLargeError, UnsupportedFileTypeError
from app.ingestion.loaders import DocumentLoader, MarkdownLoader, ParsedDocument, PdfLoader, TextLoader


class DocumentParser:
    """Validates uploads and routes them to the right loader by extension."""

    def __init__(self, allowed_extensions: tuple[str, ...], max_bytes: int) -> None:
        self.allowed_extensions = tuple(ext.lower() for ext in allowed_extensions)
        self.max_bytes = max_bytes
        self._loaders: dict[str, DocumentLoader] = {}
        for loader in (PdfLoader(), TextLoader(), MarkdownLoader()):
            for ext in loader.extensions:
                self._loaders[ext] = loader

    def validate(self, filename: str, content: bytes) -> str:
        """Return the normalised extension or raise a validation error."""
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
        ext = self.validate(filename, content)
        return self._loaders[ext].load(content, filename)
