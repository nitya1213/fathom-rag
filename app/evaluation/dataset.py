"""!
@file dataset.py
@brief Evaluation dataset model, evidence matching and offline chunking.
@details
Questions reference documents by stable IDs from the dataset's ``documents`` manifest (for
example ``TECH-04`` -> ``technology/rest_api_design_standards.md``). Evidence items are verbatim
excerpts; a chunk is relevant to a question when it belongs to a relevant document and contains
one of that document's evidence excerpts. Matching ignores whitespace, case and Markdown
emphasis, so the same excerpt matches Markdown, plain-text and PDF-extracted text.
@author nitya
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

## Expected number of questions per category in the dataset.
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
## Categories whose questions need evidence from more than one document.
MULTI_SOURCE_CATEGORIES = {"multi_document", "multi_hop"}
## Allowed difficulty values.
DIFFICULTIES = {"easy", "medium", "hard"}


@dataclass
class Evidence:
    """!
    @brief A verbatim excerpt that supports a question's answer.
    @par Fields
    - doc_id: Manifest id of the document containing the excerpt (e.g. ``TECH-04``).
    """

    doc_id: str
    text: str


@dataclass
class EvalQuestion:
    """!
    @brief One evaluation question with its expected answer and relevance judgements.
    @par Fields
    - relevant_document_ids: Manifest ids of the documents relevant to the question.
    - answer_keywords: Key facts (phrases/numbers) the answer must contain.
    - relevant_chunk_ids: Chunk ids filled in by evidence matching after chunking.
    - analytics_id: Id of the matching analytics question, for dataset (pandas) questions.
    """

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
        """! @brief Whether the question is answered from the structured dataset."""
        return self.analytics_id is not None

    @property
    def evidence_documents(self) -> set[str]:
        """! @brief Manifest ids of the documents that hold the evidence excerpts."""
        return {e.doc_id for e in self.evidence}


@dataclass
class EvalDataset:
    """!
    @brief The loaded evaluation dataset.
    @par Fields
    - documents: Manifest: document id -> metadata (``file`` path relative to the documents folder, ...).
    - analytics: Analytics questions by id, with their expected values.
    - analytics_tolerance: Relative tolerance for comparing computed analytics values.
    - raw: The dataset JSON as loaded.
    """

    path: Path
    documents: dict[str, dict]
    questions: list[EvalQuestion]
    analytics: dict[str, dict] = field(default_factory=dict)
    analytics_tolerance: float = 0.01
    raw: dict = field(default_factory=dict)

    def file_name(self, doc_id: str) -> str:
        """!
        @brief File name of a manifest document.
        @param doc_id Manifest id.
        @return The file name without directories.
        """
        return Path(self.documents[doc_id]["file"]).name


def load_eval_dataset(path: Path, root: Path | None = None) -> EvalDataset:
    """!
    @brief Load the dataset JSON and, if referenced, the analytics questions file.
    @param path Path of the evaluation dataset JSON.
    @param root Directory the ``analytics_questions`` path is relative to; defaults to ``path.parents[2]``.
    @return The dataset.
    @throws ValidationError If the dataset file does not exist.
    """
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
    """!
    @brief Normalised text for evidence matching: no Markdown emphasis, collapsed whitespace, lower case.
    @param text The text.
    @return The normalised text.
    """
    return _WS.sub(" ", text.replace("**", "").replace("`", "")).strip().lower()


@dataclass
class OfflineChunk:
    """! @brief A chunk produced offline, with the same id the ingestion pipeline would give it."""

    chunk_id: str
    document_id: str
    index: int
    text: str
    section: str | None
    page_number: int | None


@dataclass
class OfflineDocument:
    """!
    @brief A manifest document parsed and chunked offline.
    @par Fields
    - doc_id: Manifest id (e.g. ``TECH-04``).
    - document_id: Content-hash document id, as assigned by the ingestion pipeline.
    - text: Full cleaned text of the document.
    """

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
    """!
    @brief Parse and chunk every manifest document exactly as the ingestion pipeline does (no indexing).
    @param dataset The evaluation dataset (its manifest lists the documents).
    @param documents_dir Folder the manifest file paths are relative to.
    @param chunk_size Chunk size, as in the settings.
    @param chunk_overlap Chunk overlap, as in the settings.
    @param extensions Allowed file extensions.
    @param max_bytes Maximum file size.
    @return Offline documents by manifest id (missing files are skipped).
    """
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
