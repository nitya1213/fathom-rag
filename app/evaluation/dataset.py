"""Evaluation dataset model, evidence matching and offline chunking.

Questions reference documents by stable IDs from the dataset's ``documents`` manifest (for
example ``TECH-04`` -> ``technology/rest_api_design_standards.md``). Evidence items are verbatim
excerpts; a chunk is relevant to a question when it belongs to a relevant document and contains
one of that document's evidence excerpts. Matching ignores whitespace, case and Markdown
emphasis, so the same excerpt matches Markdown, plain-text and PDF-extracted text.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from app.core.exceptions import ValidationError
from app.ingestion.chunker import TextChunker
from app.ingestion.cleaner import clean_pages
from app.ingestion.parser import DocumentParser
from app.ingestion.pipeline import make_chunk_id, make_document_id

CATEGORY_COUNTS = {
    "factual": 15,
    "conceptual": 10,
    "multi_document": 15,
    "comparison": 10,
    "summarization": 10,
    "analytical": 10,
    "multi_hop": 5,
    "unanswerable": 5,
}
MULTI_SOURCE_CATEGORIES = {"multi_document", "multi_hop"}
DIFFICULTIES = {"easy", "medium", "hard"}


@dataclass
class Evidence:
    doc_id: str
    text: str


@dataclass
class EvalQuestion:
    id: str
    question: str
    expected_answer: str
    category: str = "factual"
    domain: str = "general"
    difficulty: str = "medium"
    answerable: bool = True
    relevant_document_ids: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    answer_keywords: list[str] = field(default_factory=list)
    expected_behavior: str | None = None
    relevant_chunk_ids: list[str] = field(default_factory=list)
    expected_route: str | None = None
    analytics_id: str | None = None
    requires_calculation: bool = False

    @property
    def is_analytics(self) -> bool:
        return self.analytics_id is not None

    @property
    def evidence_documents(self) -> set[str]:
        return {e.doc_id for e in self.evidence}


@dataclass
class EvalDataset:
    path: Path
    documents: dict[str, dict]
    questions: list[EvalQuestion]
    analytics: dict[str, dict] = field(default_factory=dict)
    analytics_tolerance: float = 0.01
    raw: dict = field(default_factory=dict)

    def file_name(self, doc_id: str) -> str:
        return Path(self.documents[doc_id]["file"]).name


def load_eval_dataset(path: Path, root: Path | None = None) -> EvalDataset:
    if not path.exists():
        raise ValidationError(f"Evaluation dataset not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    questions = []
    for item in raw["questions"]:
        data = dict(item)
        data["evidence"] = [Evidence(**e) for e in data.get("evidence", [])]
        questions.append(EvalQuestion(**data))
    analytics: dict[str, dict] = {}
    tolerance = 0.01
    if raw.get("analytics_questions"):
        analytics_path = (root or path.parents[2]) / raw["analytics_questions"]
        if analytics_path.exists():
            analytics_raw = json.loads(analytics_path.read_text(encoding="utf-8"))
            analytics = {q["id"]: q for q in analytics_raw["questions"]}
            tolerance = float(analytics_raw.get("tolerance", tolerance))
    return EvalDataset(path, raw.get("documents", {}), questions, analytics, tolerance, raw)


_WS = re.compile(r"\s+")


def plain(text: str) -> str:
    """Normalised text for evidence matching: no Markdown emphasis, collapsed whitespace, lower case."""
    return _WS.sub(" ", text.replace("**", "").replace("`", "")).strip().lower()


@dataclass
class OfflineChunk:
    chunk_id: str
    document_id: str
    index: int
    text: str
    section: str | None
    page_number: int | None


@dataclass
class OfflineDocument:
    doc_id: str
    path: Path
    document_id: str
    text: str
    chunks: list[OfflineChunk]


def chunk_documents(
    dataset: EvalDataset,
    documents_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    extensions: Iterable[str],
    max_bytes: int,
) -> dict[str, OfflineDocument]:
    """Parse and chunk every manifest document exactly as the ingestion pipeline does (no indexing)."""
    parser = DocumentParser(tuple(extensions), max_bytes)
    chunker = TextChunker(chunk_size, chunk_overlap)
    out: dict[str, OfflineDocument] = {}
    for doc_id, meta in dataset.documents.items():
        path = documents_dir / meta["file"]
        if not path.exists():
            continue
        content = path.read_bytes()
        parsed = parser.parse(path.name, content)
        document_id = make_document_id(hashlib.sha256(content).hexdigest())
        pages = clean_pages(parsed.pages, parsed.document_type)
        drafts = chunker.chunk(pages, parsed.document_type)
        chunks = [
            OfflineChunk(make_chunk_id(document_id, i), document_id, i, d.text, d.section, d.page_number)
            for i, d in enumerate(drafts)
        ]
        text = "\n\n".join(p.text for p in pages)
        out[doc_id] = OfflineDocument(doc_id, path, document_id, text, chunks)
    return out
