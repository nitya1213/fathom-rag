"""!
@file repositories.py
@brief Repositories encapsulating all SQL access.
@author nitya
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import delete, func, select

from app.core.models import Chunk, DocumentStatus
from app.persistence.database import Database
from app.persistence.orm import ChatMessageRow, ChunkRow, DocumentRow, EvaluationRunRow


def _aware(value: datetime) -> datetime:
    """!
    @brief SQLite drops tzinfo; treat stored datetimes as UTC.
    @param value Datetime read from the database.
    @return The same datetime, with UTC attached if it was naive.
    """
    return value if value.tzinfo else value.replace(tzinfo=UTC)


class DocumentRepository:
    """!
    @brief SQL access for documents and their chunks.
    """

    def __init__(self, db: Database) -> None:
        """!
        @brief Bind the repository to a database.
        @param db Database providing sessions.
        """
        self.db = db

    def corpus_fingerprint(self) -> tuple:
        """!
        @brief Cheap signature of the indexed corpus, used to invalidate in-memory indexes (e.g. BM25).
        @details Derived from the database rather than process memory so changes made by other
        processes (CLI ingestion scripts) are detected too.
        @return (number of indexed documents, latest indexed_at as text, hash of the indexed ids).
        """
        with self.db.session() as session:
            indexed = DocumentRow.status == DocumentStatus.INDEXED.value
            count = session.scalar(select(func.count()).select_from(DocumentRow).where(indexed)) or 0
            last = session.scalar(select(func.max(DocumentRow.indexed_at)).where(indexed))
            ids = session.scalar(select(func.group_concat(DocumentRow.document_id)).where(indexed))
        return (count, str(last), hash(ids))

    # --- documents -----------------------------------------------------
    def create_document(self, row: DocumentRow) -> DocumentRow:
        """!
        @brief Insert a document row.
        @param row The new document.
        @return The same row after commit.
        """
        with self.db.session() as session:
            session.add(row)
        return row

    def get(self, document_id: str) -> DocumentRow | None:
        """!
        @brief Load a document by id.
        @param document_id Document id.
        @return The row, or None if it does not exist.
        """
        with self.db.session() as session:
            return session.get(DocumentRow, document_id)

    def find_by_hash(self, content_hash: str) -> DocumentRow | None:
        """!
        @brief Find a document with identical content.
        @param content_hash SHA-256 hex digest of the file bytes.
        @return The first matching row, or None.
        """
        with self.db.session() as session:
            return session.scalars(select(DocumentRow).where(DocumentRow.content_hash == content_hash)).first()

    def find_by_name(self, name: str) -> list[DocumentRow]:
        """!
        @brief Find all documents with a given file name (used to replace older versions).
        @param name Document file name.
        @return Matching rows.
        """
        with self.db.session() as session:
            return list(session.scalars(select(DocumentRow).where(DocumentRow.name == name)))

    def list_documents(self) -> list[DocumentRow]:
        """!
        @brief All documents, any status.
        @return Rows ordered by upload time, newest first.
        """
        with self.db.session() as session:
            return list(session.scalars(select(DocumentRow).order_by(DocumentRow.uploaded_at.desc())))

    def update_status(self, document_id: str, status: DocumentStatus, **fields) -> None:
        """!
        @brief Set a document's status and any other columns; does nothing if the document is gone.
        @param document_id Document id.
        @param status New status.
        @param fields Extra column values to set (e.g. chunk_count, error, indexed_at).
        """
        with self.db.session() as session:
            row = session.get(DocumentRow, document_id)
            if row is None:
                return
            row.status = status.value
            for key, value in fields.items():
                setattr(row, key, value)

    def delete_document(self, document_id: str) -> bool:
        """!
        @brief Delete a document and its chunks.
        @param document_id Document id.
        @return True if a document row was deleted.
        """
        with self.db.session() as session:
            session.execute(delete(ChunkRow).where(ChunkRow.document_id == document_id))
            result = session.execute(delete(DocumentRow).where(DocumentRow.document_id == document_id))
            deleted = result.rowcount > 0
        return deleted

    # --- chunks --------------------------------------------------------
    def replace_chunks(self, document_id: str, chunks: list[Chunk]) -> None:
        """!
        @brief Replace all stored chunks of a document in one transaction.
        @param document_id Document id.
        @param chunks The new chunks.
        """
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
        """!
        @brief Build a Chunk model from a chunk row and its document row.
        @param row Chunk row.
        @param doc Owning document row (supplies name, type, category, tags, upload time).
        @return The Chunk model.
        """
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
        """!
        @brief All chunks of the corpus.
        @param indexed_only Only include chunks of documents with status "indexed".
        @return Chunks ordered by document name and chunk index.
        """
        with self.db.session() as session:
            stmt = select(ChunkRow, DocumentRow).join(DocumentRow)
            if indexed_only:
                stmt = stmt.where(DocumentRow.status == DocumentStatus.INDEXED.value)
            stmt = stmt.order_by(DocumentRow.name, ChunkRow.chunk_index)
            return [self._to_chunk(c, d) for c, d in session.execute(stmt)]

    def chunks_for_document(self, document_id: str) -> list[Chunk]:
        """!
        @brief All chunks of one document.
        @param document_id Document id.
        @return Chunks in document order.
        """
        with self.db.session() as session:
            stmt = (
                select(ChunkRow, DocumentRow)
                .join(DocumentRow)
                .where(ChunkRow.document_id == document_id)
                .order_by(ChunkRow.chunk_index)
            )
            return [self._to_chunk(c, d) for c, d in session.execute(stmt)]

    def get_chunks(self, chunk_ids: list[str]) -> list[Chunk]:
        """!
        @brief Load chunks by id.
        @param chunk_ids Chunk ids.
        @return Chunks in the order of chunk_ids; unknown ids are skipped.
        """
        if not chunk_ids:
            return []
        with self.db.session() as session:
            stmt = select(ChunkRow, DocumentRow).join(DocumentRow).where(ChunkRow.chunk_id.in_(chunk_ids))
            by_id = {c.chunk_id: self._to_chunk(c, d) for c, d in session.execute(stmt)}
        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    def stats(self) -> dict[str, int]:
        """!
        @brief Row counts.
        @return {"documents": n, "chunks": n}, counting every status.
        """
        with self.db.session() as session:
            docs = session.scalar(select(func.count()).select_from(DocumentRow)) or 0
            chunks = session.scalar(select(func.count()).select_from(ChunkRow)) or 0
        return {"documents": docs, "chunks": chunks}


class ChatRepository:
    """!
    @brief SQL access for chat history.
    """

    def __init__(self, db: Database) -> None:
        """!
        @brief Bind the repository to a database.
        @param db Database providing sessions.
        """
        self.db = db

    def add_message(self, session_id: str, role: str, content: str, payload: dict | None = None) -> None:
        """!
        @brief Append a message to a conversation.
        @param session_id Conversation id.
        @param role Message role ("user" or "assistant").
        @param content Message text.
        @param payload Optional extra data stored as JSON.
        """
        with self.db.session() as session:
            session.add(ChatMessageRow(session_id=session_id, role=role, content=content, payload=payload or {}))

    def history(self, session_id: str, limit: int | None = None) -> list[ChatMessageRow]:
        """!
        @brief Messages of a conversation.
        @param session_id Conversation id.
        @param limit Only the most recent N messages; None or 0 for all.
        @return Messages in chronological order (oldest first).
        """
        with self.db.session() as session:
            stmt = select(ChatMessageRow).where(ChatMessageRow.session_id == session_id)
            stmt = stmt.order_by(ChatMessageRow.id.desc())
            if limit:
                stmt = stmt.limit(limit)
            rows = list(session.scalars(stmt))
        rows.reverse()
        return rows

    def clear(self, session_id: str) -> int:
        """!
        @brief Delete all messages of a conversation.
        @param session_id Conversation id.
        @return Number of deleted messages.
        """
        with self.db.session() as session:
            result = session.execute(delete(ChatMessageRow).where(ChatMessageRow.session_id == session_id))
            return result.rowcount


class EvaluationRepository:
    """!
    @brief SQL access for stored evaluation runs.
    """

    def __init__(self, db: Database) -> None:
        """!
        @brief Bind the repository to a database.
        @param db Database providing sessions.
        """
        self.db = db

    def save(self, row: EvaluationRunRow) -> None:
        """!
        @brief Store an evaluation run.
        @param row The run to insert.
        """
        with self.db.session() as session:
            session.add(row)

    def latest(self, limit: int = 10) -> list[EvaluationRunRow]:
        """!
        @brief Most recent evaluation runs.
        @param limit Maximum number of runs.
        @return Runs ordered newest first.
        """
        with self.db.session() as session:
            stmt = select(EvaluationRunRow).order_by(EvaluationRunRow.created_at.desc()).limit(limit)
            return list(session.scalars(stmt))
