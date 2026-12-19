"""!
@file pipeline.py
@brief End-to-end ingestion pipeline (shared by the API and the CLI scripts).
@details
validate -> extract -> clean -> chunk -> persist chunks (SQLite) -> embed -> index (Qdrant)
-> extract entities/relations -> update knowledge graph -> mark document indexed.

Safety properties:
* CPU-only steps (parsing, cleaning, chunking) run before any state is written, so invalid
  files never leave partial records.
* Identical content (SHA-256) is detected and skipped unless ``force=True``.
* Uploading a new version of a file with the same name indexes the new version first and
  only then removes the old one (no window with the document missing).
* On failure the document is marked ``failed`` and its partial vectors/graph data removed.
@author nitya
"""

from __future__ import annotations

import functools
import hashlib
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from app.core.config import Settings
from app.core.exceptions import AppError, EmptyDocumentError, NotFoundError
from app.core.logging import get_logger
from app.core.models import Chunk, DocumentStatus
from app.embeddings.embedding_service import EmbeddingService
from app.graph.entity_extractor import EntityExtractor
from app.graph.graph_builder import NetworkXGraphStore
from app.ingestion.chunker import TextChunker
from app.ingestion.cleaner import clean_pages
from app.ingestion.loaders.base import ParsedDocument
from app.ingestion.parser import DocumentParser
from app.persistence.orm import DocumentRow
from app.persistence.repositories import DocumentRepository
from app.retrieval.vector_store import QdrantVectorStore

logger = get_logger(__name__)
CHUNK_NAMESPACE = uuid.UUID("6f1c2a52-6d1e-4b8e-9d0a-6c1f3b2f8a11")


@dataclass
class IngestionResult:
    """!
    @brief Outcome of ingesting one file, returned to the API and the CLI.
    @par Fields
    - status: "indexed", "duplicate" or "failed".
    - entities: Number of graph entities linked to the document.
    - pages: Page count for PDFs, None for page-less formats.
    - replaced_document_ids: Ids of older documents with the same file name that were removed.
    """

    document_id: str
    name: str
    status: str  # indexed | duplicate | failed
    chunks: int = 0
    entities: int = 0
    pages: int | None = None
    message: str = ""
    replaced_document_ids: list[str] = field(default_factory=list)
    duration_ms: float = 0.0

    def to_dict(self) -> dict:
        """!
        @brief Plain dict copy of the result.
        @return All fields as a dict.
        """
        return self.__dict__.copy()


def make_document_id(content_hash: str) -> str:
    """!
    @brief Document id derived from the content hash, so identical files get the same id.
    @param content_hash SHA-256 hex digest of the file bytes.
    @return "doc_" followed by the first 16 hex characters of the hash.
    """
    return f"doc_{content_hash[:16]}"


def make_chunk_id(document_id: str, index: int) -> str:
    """!
    @brief Deterministic UUID (Qdrant point IDs must be UUIDs or integers).
    @param document_id Owning document id.
    @param index Position of the chunk in the document.
    @return UUIDv5 string derived from the document id and chunk index.
    """
    return str(uuid.uuid5(CHUNK_NAMESPACE, f"{document_id}:{index}"))


def _serialized(method):
    """!
    @brief Decorator: run one write operation at a time, because API routes execute in a threadpool.
    @param method IngestionPipeline method to guard with the instance's _write_lock.
    @return The wrapped method.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        """!
        @brief Call the wrapped method while holding the write lock.
        @param args Positional arguments passed through.
        @param kwargs Keyword arguments passed through.
        @return Whatever the wrapped method returns.
        """
        with self._write_lock:
            return method(self, *args, **kwargs)

    return wrapper


class IngestionPipeline:
    """!
    @brief Ingests, deletes and re-indexes documents across SQLite, Qdrant and the knowledge graph.
    @details All public write methods are serialised with a re-entrant lock.
    """

    def __init__(
        self,
        settings: Settings,
        repository: DocumentRepository,
        embeddings: EmbeddingService,
        vector_store: QdrantVectorStore,
        graph: NetworkXGraphStore,
        extractor: EntityExtractor | None = None,
    ) -> None:
        """!
        @brief Wire the pipeline to its stores.
        @param settings Application settings (allowed extensions, size limit, chunking, upload path).
        @param repository Document and chunk repository (SQLite).
        @param embeddings Embedding service used for chunk vectors.
        @param vector_store Qdrant vector store.
        @param graph Knowledge graph store.
        @param extractor Entity/relation extractor; a default EntityExtractor when None.
        """
        self.settings = settings
        self.repo = repository
        self.embeddings = embeddings
        self.store = vector_store
        self.graph = graph
        self.extractor = extractor or EntityExtractor()
        self.parser = DocumentParser(settings.allowed_extensions, settings.max_upload_bytes)
        self.chunker = TextChunker(settings.chunk_size, settings.chunk_overlap)
        self._write_lock = threading.RLock()  # re-entrant: ingest() calls delete()

    # ------------------------------------------------------------ chunks
    def build_chunks(
        self,
        parsed: ParsedDocument,
        document_id: str,
        name: str,
        source_file: str,
        uploaded_at: datetime,
        category: str | None = None,
        tags: list[str] | None = None,
    ) -> list[Chunk]:
        """!
        @brief Clean and chunk a parsed document into Chunk models (no state is written).
        @param parsed Loader output.
        @param document_id Id of the document the chunks belong to.
        @param name Display name of the document.
        @param source_file File name of the stored copy under the upload folder.
        @param uploaded_at Upload timestamp copied onto every chunk.
        @param category Optional category label.
        @param tags Optional tags.
        @return Chunks with deterministic ids, in document order.
        @throws EmptyDocumentError If no chunk could be produced (e.g. a scanned PDF without OCR).
        """
        pages = clean_pages(parsed.pages, parsed.document_type)
        drafts = self.chunker.chunk(pages, parsed.document_type)
        if not drafts:
            raise EmptyDocumentError(
                f"No extractable text found in '{name}'. Scanned/image-only PDFs need OCR, which is not enabled."
            )
        return [
            Chunk(
                chunk_id=make_chunk_id(document_id, i),
                document_id=document_id,
                document_name=name,
                source_file=source_file,
                chunk_index=i,
                text=draft.text,
                page_number=draft.page_number,
                section=draft.section,
                document_type=parsed.document_type,
                category=category,
                tags=tags or [],
                uploaded_at=uploaded_at,
            )
            for i, draft in enumerate(drafts)
        ]

    # ------------------------------------------------------------ ingest
    @_serialized
    def ingest(
        self,
        content: bytes,
        filename: str,
        *,
        category: str | None = None,
        tags: list[str] | None = None,
        force: bool = False,
    ) -> IngestionResult:
        """!
        @brief Ingest one file end to end.
        @details Identical content that is already indexed is skipped (status "duplicate") unless
        force is set. Older documents with the same file name are deleted after the new one is indexed.
        @param content Raw file bytes.
        @param filename Original file name (any directory part is dropped).
        @param category Optional category label.
        @param tags Optional tags.
        @param force Re-ingest even if identical content is already indexed.
        @return The ingestion result.
        @throws ValidationError If the file is rejected or has no extractable text.
        @throws Exception Any indexing error is re-raised after the document is marked failed.
        """
        started = time.perf_counter()
        name = Path(filename).name
        parsed = self.parser.parse(name, content)
        content_hash = hashlib.sha256(content).hexdigest()
        document_id = make_document_id(content_hash)

        existing = self.repo.find_by_hash(content_hash)
        if existing and existing.status == DocumentStatus.INDEXED.value and not force:
            return IngestionResult(
                existing.document_id,
                existing.name,
                "duplicate",
                existing.chunk_count,
                existing.entity_count,
                existing.page_count,
                "Identical content is already indexed; skipped. Use force=true to re-ingest.",
            )
        if existing:
            self.delete(existing.document_id)

        uploaded_at = datetime.now(UTC)
        stored_path = self.settings.upload_path / f"{document_id}{Path(name).suffix.lower()}"
        chunks = self.build_chunks(parsed, document_id, name, str(stored_path.name), uploaded_at, category, tags)

        stored_path.parent.mkdir(parents=True, exist_ok=True)
        stored_path.write_bytes(content)
        self.repo.create_document(
            DocumentRow(
                document_id=document_id,
                name=name,
                source_file=stored_path.name,
                document_type=parsed.document_type,
                content_hash=content_hash,
                size_bytes=len(content),
                status=DocumentStatus.PROCESSING.value,
                category=category,
                tags=tags or [],
                page_count=parsed.page_count,
                uploaded_at=uploaded_at,
            )
        )
        try:
            entities = self._index(document_id, chunks)
        except Exception as exc:
            self._cleanup_failed(document_id, exc)
            raise

        replaced = [d.document_id for d in self.repo.find_by_name(name) if d.document_id != document_id]
        for old_id in replaced:
            self.delete(old_id)
        duration = (time.perf_counter() - started) * 1000
        logger.info(
            "Document indexed",
            extra={
                "data": {
                    "document_id": document_id,
                    "name": name,
                    "chunks": len(chunks),
                    "entities": entities,
                    "ms": round(duration),
                }
            },
        )
        message = f"Indexed {len(chunks)} chunks and {entities} graph entities."
        if replaced:
            message += f" Replaced {len(replaced)} previous version(s)."
        return IngestionResult(
            document_id,
            name,
            "indexed",
            len(chunks),
            entities,
            parsed.page_count,
            message,
            replaced,
            round(duration, 1),
        )

    def _index(self, document_id: str, chunks: list[Chunk]) -> int:
        """!
        @brief Store chunks, embed and upsert them, rebuild the document's graph data, mark it indexed.
        @param document_id Document to index.
        @param chunks All chunks of the document.
        @return Number of graph entities linked to the document.
        """
        self.repo.replace_chunks(document_id, chunks)
        vectors = self.embeddings.embed_documents([c.searchable_text for c in chunks])
        self.store.delete_document(document_id)
        self.store.upsert(chunks, vectors)
        self.graph.remove_document(document_id)
        self.graph.add_extraction(self.extractor.extract(document_id, chunks))
        self.graph.save()
        entities = self.graph.entity_count_for_document(document_id)
        self.repo.update_status(
            document_id,
            DocumentStatus.INDEXED,
            chunk_count=len(chunks),
            entity_count=entities,
            indexed_at=datetime.now(UTC),
            error=None,
        )
        return entities

    def _cleanup_failed(self, document_id: str, exc: Exception) -> None:
        """!
        @brief Remove partial vectors/graph data of a failed ingestion and mark the document failed.
        @param document_id Document whose indexing failed.
        @param exc The error; its message (max 2000 chars) is stored on the document.
        """
        message = exc.message if isinstance(exc, AppError) else f"{type(exc).__name__}: {exc}"
        logger.error("Ingestion failed", extra={"data": {"document_id": document_id, "error": message}})
        for step in (
            lambda: self.store.delete_document(document_id),
            lambda: self.graph.remove_document(document_id),
            self.graph.save,
        ):
            try:
                step()
            except Exception:  # cleanup is best effort; the original error is re-raised
                logger.warning("Cleanup step failed", exc_info=True)
        self.repo.update_status(document_id, DocumentStatus.FAILED, error=message[:2000])

    # ------------------------------------------------------- maintenance
    @_serialized
    def delete(self, document_id: str) -> None:
        """!
        @brief Delete a document from Qdrant, the graph, SQLite and the upload folder.
        @param document_id Document to delete.
        @throws NotFoundError If the document does not exist.
        """
        row = self.repo.get(document_id)
        if row is None:
            raise NotFoundError(f"Document '{document_id}' not found.")
        self.store.delete_document(document_id)
        self.graph.remove_document(document_id)
        self.graph.save()
        self.repo.delete_document(document_id)
        stored = self.settings.upload_path / row.source_file
        if stored.exists():
            stored.unlink()
        logger.info("Document deleted", extra={"data": {"document_id": document_id, "name": row.name}})

    @_serialized
    def reindex(self, document_ids: list[str] | None = None, *, recreate: bool = False, rechunk: bool = False) -> dict:
        """!
        @brief Re-embed (and optionally re-chunk) documents; ``recreate`` rebuilds the collection from scratch.
        @details Documents still in "processing" are skipped. Documents without stored chunks are always
        re-chunked from the stored file. A failure marks that document failed and the loop continues.
        @param document_ids Documents to re-index; None or empty means all documents.
        @param recreate Drop and recreate the vector collection and clear the graph first (re-indexes all).
        @param rechunk Re-parse and re-chunk the stored files instead of reusing stored chunks.
        @return Dict with "reindexed" ids, "failed" entries, "recreated_collection" and "duration_ms".
        @throws NotFoundError If any of document_ids is unknown.
        """
        started = time.perf_counter()
        rows = [r for r in self.repo.list_documents() if r.status != DocumentStatus.PROCESSING.value]
        if recreate:
            self.store.recreate()
            self.graph.clear()
        elif document_ids:
            missing = set(document_ids) - {r.document_id for r in rows}
            if missing:
                raise NotFoundError(f"Unknown document ids: {sorted(missing)}")
            rows = [r for r in rows if r.document_id in document_ids]
        done, failed = [], []
        for row in rows:
            try:
                if rechunk or row.chunk_count == 0:
                    content = (self.settings.upload_path / row.source_file).read_bytes()
                    parsed = self.parser.parse(row.name, content)
                    chunks = self.build_chunks(
                        parsed,
                        row.document_id,
                        row.name,
                        row.source_file,
                        row.uploaded_at,
                        row.category,
                        list(row.tags or []),
                    )
                else:
                    chunks = self.repo.chunks_for_document(row.document_id)
                self._index(row.document_id, chunks)
                done.append(row.document_id)
            except Exception as exc:
                failed.append({"document_id": row.document_id, "error": str(exc)})
                self.repo.update_status(row.document_id, DocumentStatus.FAILED, error=str(exc)[:2000])
        return {
            "reindexed": done,
            "failed": failed,
            "recreated_collection": recreate,
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        }
