"""Repositories encapsulating all SQL access."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import delete, func, select

from app.core.models import Chunk, DocumentStatus
from app.persistence.database import Database
from app.persistence.orm import ChatMessageRow, ChunkRow, DocumentRow, EvaluationRunRow


def _aware(value: datetime) -> datetime:
    """SQLite drops tzinfo; treat stored datetimes as UTC."""
    return value if value.tzinfo else value.replace(tzinfo=UTC)


class DocumentRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def corpus_fingerprint(self) -> tuple:
        """Cheap signature of the indexed corpus, used to invalidate in-memory indexes (e.g. BM25).

        Derived from the database rather than process memory so changes made by other
        processes (CLI ingestion scripts) are detected too.
        """
        with self.db.session() as session:
            indexed = DocumentRow.status == DocumentStatus.INDEXED.value
            count = session.scalar(select(func.count()).select_from(DocumentRow).where(indexed)) or 0
            last = session.scalar(select(func.max(DocumentRow.indexed_at)).where(indexed))
            ids = session.scalar(select(func.group_concat(DocumentRow.document_id)).where(indexed))
        return (count, str(last), hash(ids))

    # --- documents -----------------------------------------------------
    def create_document(self, row: DocumentRow) -> DocumentRow:
        with self.db.session() as session:
            session.add(row)
        return row

    def get(self, document_id: str) -> DocumentRow | None:
        with self.db.session() as session:
            return session.get(DocumentRow, document_id)

    def find_by_hash(self, content_hash: str) -> DocumentRow | None:
        with self.db.session() as session:
            return session.scalars(select(DocumentRow).where(DocumentRow.content_hash == content_hash)).first()

    def find_by_name(self, name: str) -> list[DocumentRow]:
        with self.db.session() as session:
            return list(session.scalars(select(DocumentRow).where(DocumentRow.name == name)))

    def list_documents(self) -> list[DocumentRow]:
        with self.db.session() as session:
            return list(session.scalars(select(DocumentRow).order_by(DocumentRow.uploaded_at.desc())))

    def update_status(self, document_id: str, status: DocumentStatus, **fields) -> None:
        with self.db.session() as session:
            row = session.get(DocumentRow, document_id)
            if row is None:
                return
            row.status = status.value
            for key, value in fields.items():
                setattr(row, key, value)

    def delete_document(self, document_id: str) -> bool:
        with self.db.session() as session:
            session.execute(delete(ChunkRow).where(ChunkRow.document_id == document_id))
            result = session.execute(delete(DocumentRow).where(DocumentRow.document_id == document_id))
            deleted = result.rowcount > 0
        return deleted

    # --- chunks --------------------------------------------------------
    def replace_chunks(self, document_id: str, chunks: list[Chunk]) -> None:
        with self.db.session() as session:
            session.execute(delete(ChunkRow).where(ChunkRow.document_id == document_id))
            session.add_all(
                ChunkRow(
                    chunk_id=c.chunk_id,
                    document_id=document_id,
                    chunk_index=c.chunk_index,
                    text=c.text,
                    page_number=c.page_number,
                    section=c.section,
                )
                for c in chunks
            )

    def _to_chunk(self, row: ChunkRow, doc: DocumentRow) -> Chunk:
        return Chunk(
            chunk_id=row.chunk_id,
            document_id=doc.document_id,
            document_name=doc.name,
            source_file=doc.source_file,
            chunk_index=row.chunk_index,
            text=row.text,
            page_number=row.page_number,
            section=row.section,
            document_type=doc.document_type,
            category=doc.category,
            tags=list(doc.tags or []),
            uploaded_at=_aware(doc.uploaded_at),
        )

    def all_chunks(self, indexed_only: bool = True) -> list[Chunk]:
        with self.db.session() as session:
            stmt = select(ChunkRow, DocumentRow).join(DocumentRow)
            if indexed_only:
                stmt = stmt.where(DocumentRow.status == DocumentStatus.INDEXED.value)
            stmt = stmt.order_by(DocumentRow.name, ChunkRow.chunk_index)
            return [self._to_chunk(c, d) for c, d in session.execute(stmt)]

    def chunks_for_document(self, document_id: str) -> list[Chunk]:
        with self.db.session() as session:
            stmt = (
                select(ChunkRow, DocumentRow)
                .join(DocumentRow)
                .where(ChunkRow.document_id == document_id)
                .order_by(ChunkRow.chunk_index)
            )
            return [self._to_chunk(c, d) for c, d in session.execute(stmt)]

    def get_chunks(self, chunk_ids: list[str]) -> list[Chunk]:
        if not chunk_ids:
            return []
        with self.db.session() as session:
            stmt = select(ChunkRow, DocumentRow).join(DocumentRow).where(ChunkRow.chunk_id.in_(chunk_ids))
            by_id = {c.chunk_id: self._to_chunk(c, d) for c, d in session.execute(stmt)}
        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    def stats(self) -> dict[str, int]:
        with self.db.session() as session:
            docs = session.scalar(select(func.count()).select_from(DocumentRow)) or 0
            chunks = session.scalar(select(func.count()).select_from(ChunkRow)) or 0
        return {"documents": docs, "chunks": chunks}


class ChatRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def add_message(self, session_id: str, role: str, content: str, payload: dict | None = None) -> None:
        with self.db.session() as session:
            session.add(ChatMessageRow(session_id=session_id, role=role, content=content, payload=payload or {}))

    def history(self, session_id: str, limit: int | None = None) -> list[ChatMessageRow]:
        with self.db.session() as session:
            stmt = select(ChatMessageRow).where(ChatMessageRow.session_id == session_id)
            stmt = stmt.order_by(ChatMessageRow.id.desc())
            if limit:
                stmt = stmt.limit(limit)
            rows = list(session.scalars(stmt))
        rows.reverse()
        return rows

    def clear(self, session_id: str) -> int:
        with self.db.session() as session:
            result = session.execute(delete(ChatMessageRow).where(ChatMessageRow.session_id == session_id))
            return result.rowcount


class EvaluationRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def save(self, row: EvaluationRunRow) -> None:
        with self.db.session() as session:
            session.add(row)

    def latest(self, limit: int = 10) -> list[EvaluationRunRow]:
        with self.db.session() as session:
            stmt = select(EvaluationRunRow).order_by(EvaluationRunRow.created_at.desc()).limit(limit)
            return list(session.scalars(stmt))
