"""!
@file document_service.py
@brief Document management use-cases (thin layer over the ingestion pipeline and repository).
@author nitya
"""

from __future__ import annotations

from pathlib import Path

from app.core.exceptions import NotFoundError
from app.ingestion.pipeline import IngestionPipeline, IngestionResult
from app.persistence.orm import DocumentRow
from app.persistence.repositories import DocumentRepository
from app.retrieval.vector_store import QdrantVectorStore


def document_to_dict(row: DocumentRow) -> dict:
    """!
    @brief JSON-ready summary of a document row.
    @param row Document row.
    @return Document fields with timestamps as ISO strings.
    """
    return {
        "document_id": row.document_id,
        "name": row.name,
        "document_type": row.document_type,
        "status": row.status,
        "error": row.error,
        "category": row.category,
        "tags": list(row.tags or []),
        "size_bytes": row.size_bytes,
        "page_count": row.page_count,
        "chunk_count": row.chunk_count,
        "entity_count": row.entity_count,
        "uploaded_at": row.uploaded_at.isoformat() if row.uploaded_at else None,
        "indexed_at": row.indexed_at.isoformat() if row.indexed_at else None,
    }


class DocumentService:
    """!
    @brief Upload, list, inspect, delete and re-index documents.
    """

    def __init__(self, pipeline: IngestionPipeline, repository: DocumentRepository, store: QdrantVectorStore) -> None:
        """!
        @brief Wire the service.
        @param pipeline Ingestion pipeline (all writes go through it).
        @param repository Document repository for reads.
        @param store Vector store, used to report vector counts.
        """
        self.pipeline = pipeline
        self.repo = repository
        self.store = store

    def upload(
        self,
        content: bytes,
        filename: str,
        category: str | None = None,
        tags: list[str] | None = None,
        force: bool = False,
    ) -> IngestionResult:
        """!
        @brief Ingest an uploaded file.
        @param content Raw file bytes.
        @param filename Original file name.
        @param category Optional category label.
        @param tags Optional tags.
        @param force Re-ingest even if identical content is already indexed.
        @return The ingestion result.
        """
        return self.pipeline.ingest(content, filename, category=category, tags=tags, force=force)

    def ingest_path(self, path: Path, category: str | None = None, force: bool = False) -> IngestionResult:
        """!
        @brief Ingest a file from disk (used by the CLI scripts).
        @param path File to ingest.
        @param category Optional category label.
        @param force Re-ingest even if identical content is already indexed.
        @return The ingestion result.
        """
        return self.pipeline.ingest(path.read_bytes(), path.name, category=category, force=force)

    @staticmethod
    def folder_files(folder: Path, extensions: tuple[str, ...]) -> list[tuple[Path, str | None]]:
        """!
        @brief Supported files below ``folder`` with their category: the first sub-folder name, if any.
        @param folder Root folder, searched recursively.
        @param extensions Lower-case extensions to include (with the dot).
        @return Sorted (path, category) pairs; category is None for files directly in folder.
        """
        files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in extensions)
        return [(p, p.relative_to(folder).parts[0] if len(p.relative_to(folder).parts) > 1 else None) for p in files]

    def list_documents(self) -> list[dict]:
        """!
        @brief All documents, newest first.
        @return Document summaries.
        """
        return [document_to_dict(row) for row in self.repo.list_documents()]

    def get_document(self, document_id: str, include_chunks: bool = False) -> dict:
        """!
        @brief Details of one document, including its vector count.
        @param document_id Document id.
        @param include_chunks Also return the document's chunks.
        @return Document summary plus "vector_count" and optionally "chunks".
        @throws NotFoundError If the document does not exist.
        """
        row = self.repo.get(document_id)
        if row is None:
            raise NotFoundError(f"Document '{document_id}' not found.")
        data = document_to_dict(row)
        data["vector_count"] = self.store.count(document_id)
        if include_chunks:
            data["chunks"] = [
                {
                    "chunk_id": c.chunk_id,
                    "chunk_index": c.chunk_index,
                    "page_number": c.page_number,
                    "section": c.section,
                    "text": c.text,
                }
                for c in self.repo.chunks_for_document(document_id)
            ]
        return data

    def delete(self, document_id: str) -> None:
        """!
        @brief Delete a document everywhere.
        @param document_id Document id.
        @throws NotFoundError If the document does not exist.
        """
        self.pipeline.delete(document_id)

    def reindex(self, document_ids: list[str] | None = None, recreate: bool = False, rechunk: bool = False) -> dict:
        """!
        @brief Re-embed documents (see IngestionPipeline.reindex).
        @param document_ids Documents to re-index; all when None.
        @param recreate Rebuild the vector collection and graph from scratch.
        @param rechunk Re-parse and re-chunk the stored files.
        @return Re-index summary (reindexed, failed, recreated_collection, duration_ms).
        """
        return self.pipeline.reindex(document_ids, recreate=recreate, rechunk=rechunk)
