"""!
@file orm.py
@brief Relational schema (SQLite by default).
@author nitya
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    """!
    @brief Column default for timestamps.
    @return The current time as a timezone-aware UTC datetime.
    """
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """! @brief Declarative base of all ORM tables."""

    pass


class DocumentRow(Base):
    """!
    @brief One uploaded document and its indexing state ("documents" table).
    @par Fields
    - source_file: File name of the stored copy under the upload folder.
    - content_hash: SHA-256 of the file bytes, used for duplicate detection.
    - status: Value of DocumentStatus (processing, indexed, failed).
    - error: Last ingestion error message, if the document failed.
    - page_count: Page count for PDFs, None for page-less formats.
    - entity_count: Number of knowledge graph entities linked to the document.
    """

    __tablename__ = "documents"

    document_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(512), index=True)
    source_file: Mapped[str] = mapped_column(String(1024))
    document_type: Mapped[str] = mapped_column(String(32))
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    size_bytes: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(32), index=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    category: Mapped[str | None] = mapped_column(String(128), nullable=True)
    tags: Mapped[list] = mapped_column(JSON, default=list)
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    entity_count: Mapped[int] = mapped_column(Integer, default=0)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    chunks: Mapped[list[ChunkRow]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )


class ChunkRow(Base):
    """!
    @brief One text chunk of a document ("chunks" table); deleted together with its document.
    @par Fields
    - section: Heading path the chunk came from, or None.
    """

    __tablename__ = "chunks"

    chunk_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.document_id", ondelete="CASCADE"), index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    section: Mapped[str | None] = mapped_column(String(512), nullable=True)

    document: Mapped[DocumentRow] = relationship(back_populates="chunks")


class ChatMessageRow(Base):
    """!
    @brief One chat turn message ("chat_messages" table).
    @par Fields
    - role: "user" or "assistant".
    - payload: Extra data stored with the message (e.g. the full assistant response).
    """

    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class EvaluationRunRow(Base):
    """!
    @brief One stored evaluation run ("evaluation_runs" table).
    @par Fields
    - config: Settings the run was executed with.
    - results: Metrics and per-question results.
    """

    __tablename__ = "evaluation_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    duration_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    config: Mapped[dict] = mapped_column(JSON, default=dict)
    results: Mapped[dict] = mapped_column(JSON, default=dict)
