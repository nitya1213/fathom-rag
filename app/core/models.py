"""!
@file models.py
@brief Shared domain models used across ingestion, retrieval and generation.
@author nitya
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class DocumentStatus(StrEnum):
    """! @brief Lifecycle state of an uploaded document."""

    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


## @brief A retrievable unit of text plus the metadata needed for citations.
#  @details page_number is set for PDFs, section for Markdown headings; uploaded_at is when the
#  parent document was indexed.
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
        """!
        @brief Text used for embedding and keyword indexing (section heading adds context).
        @return The chunk text, prefixed with the section heading unless the text already starts with it.
        """
        if self.section and not self.text.lstrip("# ").startswith(self.section):
            return f"{self.section}\n{self.text}"
        return self.text

    def to_payload(self) -> dict:
        """!
        @brief Serialise the chunk for storage as a vector store payload.
        @return JSON-compatible dict with uploaded_at as an ISO-8601 string.
        """
        payload = self.model_dump(mode="json")
        payload["uploaded_at"] = self.uploaded_at.isoformat()
        return payload

    @classmethod
    def from_payload(cls, payload: dict) -> Chunk:
        """!
        @brief Rebuild a chunk from a stored payload.
        @param payload Dict produced by to_payload().
        @return The validated Chunk.
        """
        return cls.model_validate(payload)


## @brief A chunk returned by a retriever, with per-stage scores for transparency.
#  @details score is the final ranking score; scores holds per-stage values (vector, keyword, rrf,
#  rerank, ...); retriever names the stage that produced it.
class RetrievedChunk(BaseModel):
    """A chunk returned by a retriever, with per-stage scores for transparency."""

    chunk: Chunk
    score: float
    scores: dict[str, float] = Field(default_factory=dict)
    retriever: str = "vector"

    @property
    def chunk_id(self) -> str:
        """! @brief Id of the wrapped chunk."""
        return self.chunk.chunk_id


class RetrievalStrategy(StrEnum):
    """! @brief Retrieval method a caller can request."""

    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"
    GRAPH = "graph"


## @brief A relationship triple from the knowledge graph with its supporting evidence.
#  @details hop is the distance from the query entities; chunk_ids point at the chunks the triple
#  was extracted from.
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
        """!
        @brief Render the triple as "source --relation--> target".
        @return The text form of the fact.
        """
        return f"{self.source} --{self.relation}--> {self.target}"
