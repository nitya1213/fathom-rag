"""PDF loader based on PyMuPDF."""

from __future__ import annotations

import fitz  # PyMuPDF

from app.core.exceptions import DocumentParsingError
from app.ingestion.loaders.base import DocumentLoader, PageText, ParsedDocument


class PdfLoader(DocumentLoader):
    document_type = "pdf"
    extensions = (".pdf",)

    def load(self, content: bytes, filename: str) -> ParsedDocument:
        if not content.startswith(b"%PDF"):
            raise DocumentParsingError(f"'{filename}' does not look like a valid PDF file.")
        try:
            with fitz.open(stream=content, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise DocumentParsingError(f"'{filename}' is password protected.")
                pages = [PageText(text=_page_text(page), page_number=index + 1) for index, page in enumerate(pdf)]
                metadata = {k: v for k, v in (pdf.metadata or {}).items() if v}
        except DocumentParsingError:
            raise
        except Exception as exc:  # PyMuPDF raises several internal error types
            raise DocumentParsingError(f"Could not read PDF '{filename}': {exc}") from exc
        return ParsedDocument(filename=filename, document_type=self.document_type, pages=pages, metadata=metadata)


def _page_text(page: fitz.Page) -> str:
    """Text blocks in reading order, separated by blank lines so paragraphs and headings stay distinct."""
    blocks = page.get_text("blocks", sort=True)
    texts = [block[4].strip() for block in blocks if block[6] == 0 and block[4].strip()]
    return "\n\n".join(texts)
