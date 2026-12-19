"""Shared domain models used across ingestion, retrieval and generation."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class DocumentStatus(StrEnum):
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class Chunk(BaseModel):
    """A retrievable unit of text plus the metadata needed for citations."""

    chunk_id: str
    document_id: str
    document_name: str
    source_file: str
    chunk_index: int
    text: str
    page_number: int | None = None
    section: str | None = None
    document_type: str
    category: str | None = None
    tags: list[str] = Field(default_factory=list)
    uploaded_at: datetime

    @property
    def searchable_text(self) -> str:
        """Text used for embedding and keyword indexing (section heading adds context)."""
        if self.section and not self.text.lstrip("# ").startswith(self.section):
            return f"{self.section}\n{self.text}"
        return self.text

    def to_payload(self) -> dict:
        payload = self.model_dump(mode="json")
        payload["uploaded_at"] = self.uploaded_at.isoformat()
        return payload

    @classmethod
    def from_payload(cls, payload: dict) -> Chunk:
        return cls.model_validate(payload)


class RetrievedChunk(BaseModel):
    """A chunk returned by a retriever, with per-stage scores for transparency."""

    chunk: Chunk
    score: float
    scores: dict[str, float] = Field(default_factory=dict)
    retriever: str = "vector"

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id


class RetrievalStrategy(StrEnum):
    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"
    GRAPH = "graph"


class GraphFact(BaseModel):
    """A relationship triple from the knowledge graph with its supporting evidence."""

    source: str
    relation: str
    target: str
    hop: int = 1
    weight: float = 1.0
    chunk_ids: list[str] = Field(default_factory=list)
    evidence: str | None = None
    on_path: bool = False  # part of a shortest path connecting two entities named in the query
    path_ids: list[int] = Field(default_factory=list)  # indexes into GraphSearchResult.paths

    def as_text(self) -> str:
        return f"{self.source} --{self.relation}--> {self.target}"
