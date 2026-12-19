"""Document management use-cases (thin layer over the ingestion pipeline and repository)."""

from __future__ import annotations

from pathlib import Path

from app.core.exceptions import NotFoundError
from app.ingestion.pipeline import IngestionPipeline, IngestionResult
from app.persistence.orm import DocumentRow
from app.persistence.repositories import DocumentRepository
from app.retrieval.vector_store import QdrantVectorStore


def document_to_dict(row: DocumentRow) -> dict:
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
    def __init__(self, pipeline: IngestionPipeline, repository: DocumentRepository, store: QdrantVectorStore) -> None:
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
        return self.pipeline.ingest(content, filename, category=category, tags=tags, force=force)

    def ingest_path(self, path: Path, category: str | None = None, force: bool = False) -> IngestionResult:
        return self.pipeline.ingest(path.read_bytes(), path.name, category=category, force=force)

    @staticmethod
    def folder_files(folder: Path, extensions: tuple[str, ...]) -> list[tuple[Path, str | None]]:
        """Supported files below ``folder`` with their category: the first sub-folder name, if any."""
        files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in extensions)
        return [(p, p.relative_to(folder).parts[0] if len(p.relative_to(folder).parts) > 1 else None) for p in files]

    def list_documents(self) -> list[dict]:
        return [document_to_dict(row) for row in self.repo.list_documents()]

    def get_document(self, document_id: str, include_chunks: bool = False) -> dict:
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
        self.pipeline.delete(document_id)

    def reindex(self, document_ids: list[str] | None = None, recreate: bool = False, rechunk: bool = False) -> dict:
        return self.pipeline.reindex(document_ids, recreate=recreate, rechunk=rechunk)
