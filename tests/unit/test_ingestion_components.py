"""!
@file test_ingestion_components.py
@brief Unit tests for text extraction, cleaning, chunking and metadata creation.
@author nitya
"""

from __future__ import annotations

from datetime import UTC, datetime

import fitz
import pytest

from app.core.exceptions import EmptyDocumentError, FileTooLargeError, UnsupportedFileTypeError
from app.ingestion.chunker import TextChunker
from app.ingestion.cleaner import clean_pages, clean_text, remove_repeated_lines
from app.ingestion.loaders import PageText, PdfLoader
from app.ingestion.loaders.base import decode_text
from app.ingestion.parser import DocumentParser
from app.ingestion.pipeline import make_chunk_id, make_document_id


def _pdf_bytes(pages: list[str]) -> bytes:
    """!
    @brief Build an in-memory PDF with one page per text.
    @param pages Text of each page.
    @return The PDF file bytes.
    """
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 550, 800), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


# --- extraction -------------------------------------------------------------
def test_pdf_loader_extracts_text_per_page():
    """! @brief The PDF loader returns one numbered page of text per PDF page."""
    parsed = PdfLoader().load(_pdf_bytes(["First page about churn.", "Second page about pricing."]), "a.pdf")
    assert parsed.document_type == "pdf"
    assert [p.page_number for p in parsed.pages] == [1, 2]
    assert "churn" in parsed.pages[0].text and "pricing" in parsed.pages[1].text
    assert parsed.page_count == 2


def test_pdf_loader_rejects_non_pdf_bytes():
    """! @brief Non-PDF bytes raise DocumentParsingError."""
    from app.core.exceptions import DocumentParsingError

    with pytest.raises(DocumentParsingError):
        PdfLoader().load(b"not a pdf", "fake.pdf")


def test_parser_dispatches_markdown_and_extracts_title():
    """! @brief The parser picks the Markdown loader by extension and takes the title from the first heading."""
    parser = DocumentParser((".md", ".txt", ".pdf"), 1_000_000)
    parsed = parser.parse("notes.md", b"# My Title\n\nSome body text.")
    assert parsed.document_type == "markdown"
    assert parsed.metadata["title"] == "My Title"


def test_parser_validation_errors():
    """! @brief Unsupported extensions, empty files and oversized files are rejected with specific errors."""
    parser = DocumentParser((".md", ".txt", ".pdf"), max_bytes=10)
    with pytest.raises(UnsupportedFileTypeError):
        parser.validate("file.docx", b"abc")
    with pytest.raises(EmptyDocumentError):
        parser.validate("file.txt", b"")
    with pytest.raises(FileTooLargeError):
        parser.validate("file.txt", b"x" * 11)


def test_decode_text_handles_bom_and_latin1():
    """! @brief Text decoding strips a UTF-8 BOM and falls back to Latin-1."""
    assert decode_text("\ufeffhello".encode()) == "hello"
    assert decode_text("café".encode("latin-1")) == "café"


# --- cleaning ---------------------------------------------------------------
def test_clean_text_normalises_whitespace_and_hyphenation():
    """! @brief Cleaning joins hyphenated line breaks, collapses whitespace and removes control characters."""
    raw = "Server   utili-\nzation\r\n\n\n\nis\t measured.\x00"
    assert clean_text(raw) == "Server utilization\n\nis measured."


def test_clean_text_preserves_markdown_structure():
    """! @brief Cleaning leaves Markdown headings and lists unchanged."""
    raw = "# Title\n\n- item one\n- item two"
    assert clean_text(raw) == raw


def test_remove_repeated_headers_and_page_numbers():
    """! @brief Headers repeated on every page and 'Page i of n' lines are removed."""
    pages = [PageText(f"ACME Header\nContent {i}\nPage {i} of 3", i) for i in range(1, 4)]
    cleaned = remove_repeated_lines(pages)
    for page in cleaned:
        assert "ACME Header" not in page.text
        assert "Page" not in page.text
        assert "Content" in page.text


def test_clean_pages_only_strips_headers_for_pdf():
    """! @brief Repeated-line removal only applies to PDFs."""
    pages = [PageText("Same\nA"), PageText("Same\nB"), PageText("Same\nC")]
    assert all("Same" in p.text for p in clean_pages(pages, "markdown"))


# --- chunking ---------------------------------------------------------------
def test_chunker_respects_size_and_tracks_sections():
    """! @brief Chunks stay within size + overlap and carry their heading path as section."""
    body = " ".join(f"Sentence number {i} explains the churn metric in detail." for i in range(40))
    text = f"# Doc\n\n## Churn\n\n{body}\n\n## Pricing\n\nThe Premium plan costs USD 700 for 40 seats."
    drafts = TextChunker(chunk_size=300, chunk_overlap=60).chunk([PageText(text)], "markdown")
    assert len(drafts) > 3
    assert all(len(d.text) <= 300 + 60 for d in drafts)
    assert drafts[0].section == "Doc > Churn"
    assert drafts[-1].section == "Doc > Pricing"
    assert "Premium plan" in drafts[-1].text


def test_chunker_overlap_repeats_trailing_sentences():
    """! @brief Each chunk starts with the trailing sentence of the previous chunk (overlap)."""
    sentences = [f"Fact {i} is an important statement about customers." for i in range(20)]
    drafts = TextChunker(chunk_size=200, chunk_overlap=80).chunk([PageText(" ".join(sentences))], "txt")
    assert len(drafts) >= 2
    last_sentence_of_first = drafts[0].text.split("\n\n")[-1]
    assert drafts[1].text.startswith(last_sentence_of_first)


def test_chunker_never_crosses_pages():
    """! @brief A chunk never spans two pages."""
    pages = [
        PageText("Alpha content on page one is long enough.", 1),
        PageText("Beta content on page two is long enough.", 2),
    ]
    drafts = TextChunker(500, 50).chunk(pages, "pdf")
    assert [(d.page_number, d.text.split()[0]) for d in drafts] == [(1, "Alpha"), (2, "Beta")]


def test_chunker_detects_plain_text_headings():
    """! @brief Upper-case lines in plain text are treated as headings."""
    text = "INTRODUCTION SECTION\nThe body of the introduction is here and long enough."
    drafts = TextChunker(500, 50).chunk([PageText(text)], "txt")
    assert drafts[0].section == "Introduction Section"


def test_chunker_rejects_invalid_overlap():
    """! @brief An overlap not smaller than the chunk size raises ValueError."""
    with pytest.raises(ValueError):
        TextChunker(chunk_size=200, chunk_overlap=200)


# --- metadata ---------------------------------------------------------------
def test_ids_are_deterministic_and_unique():
    """! @brief Document ids derive from the content hash; chunk ids are stable and unique per index."""
    doc_id = make_document_id("a" * 64)
    assert doc_id == "doc_" + "a" * 16
    assert make_chunk_id(doc_id, 0) == make_chunk_id(doc_id, 0)
    assert make_chunk_id(doc_id, 0) != make_chunk_id(doc_id, 1)


def test_pipeline_builds_chunks_with_full_metadata(container):
    """! @brief The pipeline fills every chunk metadata field and prefixes searchable text with the section."""
    parsed = container.pipeline.parser.parse(
        "guide.md", b"# Guide\n\n## Rules\n\nRule DQ-001 requires unique order ids."
    )
    uploaded = datetime(2026, 2, 1, tzinfo=UTC)
    chunks = container.pipeline.build_chunks(parsed, "doc_x", "guide.md", "doc_x.md", uploaded, "ops", ["dq"])
    chunk = chunks[0]
    assert chunk.document_id == "doc_x" and chunk.document_name == "guide.md"
    assert chunk.chunk_index == 0 and chunk.section == "Guide > Rules"
    assert chunk.category == "ops" and chunk.tags == ["dq"]
    assert chunk.uploaded_at == uploaded and chunk.document_type == "markdown"
    assert chunk.searchable_text.startswith("Guide > Rules")


def test_allowed_extensions_reads_comma_separated_env(monkeypatch):
    """! @brief ALLOWED_EXTENSIONS is read as a comma-separated, lowercased list."""
    from app.core.config import Settings

    monkeypatch.setenv("ALLOWED_EXTENSIONS", ".PDF, .md")
    assert Settings(_env_file=None).allowed_extensions == (".pdf", ".md")
