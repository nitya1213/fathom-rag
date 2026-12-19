"""!
@file vector_store.py
@brief Qdrant vector store wrapper.
@details
Supports three deployment modes with the same code path:
* server mode (``QDRANT_URL``, e.g. the docker-compose service),
* embedded local mode persisted on disk (default, zero setup),
* in-memory mode (tests).
@author nitya
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.core.exceptions import VectorStoreError
from app.core.logging import get_logger
from app.core.models import Chunk, RetrievedChunk

logger = get_logger(__name__)


@dataclass
class SearchFilter:
    """!
    @brief Metadata filter applied inside Qdrant (pre-filtering, not post-filtering).
    @details Each non-empty list must match (AND across fields, OR within a field).
    """

    document_ids: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    document_types: list[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        """! @brief True when no field restricts the search."""
        return not (self.document_ids or self.categories or self.document_types)

    def matches(self, chunk: Chunk) -> bool:
        """!
        @brief Same semantics as :meth:`to_qdrant`, for in-memory retrievers (BM25, graph).
        @param chunk Chunk to test.
        @return True if the chunk passes the filter.
        """
        if self.document_ids and chunk.document_id not in self.document_ids:
            return False
        if self.categories and chunk.category not in self.categories:
            return False
        return not (self.document_types and chunk.document_type not in self.document_types)

    def to_qdrant(self) -> qm.Filter | None:
        """!
        @brief Convert to a Qdrant filter on the payload fields.
        @return The filter, or None when the filter is empty.
        """
        conditions: list[qm.FieldCondition] = []
        if self.document_ids:
            conditions.append(qm.FieldCondition(key="document_id", match=qm.MatchAny(any=self.document_ids)))
        if self.categories:
            conditions.append(qm.FieldCondition(key="category", match=qm.MatchAny(any=self.categories)))
        if self.document_types:
            conditions.append(qm.FieldCondition(key="document_type", match=qm.MatchAny(any=self.document_types)))
        return qm.Filter(must=conditions) if conditions else None


class QdrantVectorStore:
    """!
    @brief Stores chunk vectors with their metadata payload in one Qdrant collection.
    """

    def __init__(
        self,
        collection: str,
        dimension: int,
        *,
        url: str | None = None,
        api_key: str | None = None,
        path: str | None = None,
        in_memory: bool = False,
    ) -> None:
        """!
        @brief Connect to Qdrant and make sure the collection exists.
        @details Mode priority: url (server), then in_memory, then the embedded store at path.
        @param collection Collection name.
        @param dimension Embedding dimension.
        @param url Qdrant server URL.
        @param api_key API key for the server.
        @param path Folder of the embedded local store.
        @param in_memory Use a throw-away in-memory store (tests).
        @throws VectorStoreError If the connection fails (e.g. the embedded store is locked by another
        process) or the existing collection has a different dimension.
        """
        self.collection = collection
        self.dimension = dimension
        try:
            if url:
                self.client = QdrantClient(url=url, api_key=api_key, timeout=30)
                self.mode = "server"
            elif in_memory:
                self.client = QdrantClient(location=":memory:")
                self.mode = "memory"
            else:
                self.client = QdrantClient(path=path)
                self.mode = "local"
        except Exception as exc:
            raise VectorStoreError(
                f"Could not connect to Qdrant ({url or path or 'memory'}). If another process is using the "
                f"embedded store, stop it or run Qdrant as a server and set QDRANT_URL. ({exc})"
            ) from exc
        self.ensure_collection()

    # ----------------------------------------------------------- collection
    def ensure_collection(self) -> None:
        """!
        @brief Create the collection if missing, otherwise check its vector dimension.
        @throws VectorStoreError If Qdrant is unavailable or the stored dimension does not match.
        """
        try:
            if not self.client.collection_exists(self.collection):
                self._create_collection()
                return
            existing = self.collection_dimension()
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Qdrant is unavailable: {exc}") from exc
        if existing != self.dimension:
            raise VectorStoreError(
                f"Collection '{self.collection}' stores {existing}-d vectors but the embedding model produces "
                f"{self.dimension}-d vectors. Run `python scripts/rebuild_index.py --recreate` to re-index."
            )

    def _create_collection(self) -> None:
        """!
        @brief Create a cosine-distance collection; in server mode also add keyword payload indexes
        for the filter fields.
        """
        self.client.create_collection(
            self.collection,
            vectors_config=qm.VectorParams(size=self.dimension, distance=qm.Distance.COSINE),
        )
        if self.mode == "server":
            for key in ("document_id", "category", "document_type"):
                self.client.create_payload_index(self.collection, key, field_schema=qm.PayloadSchemaType.KEYWORD)
        logger.info("Created Qdrant collection", extra={"data": {"collection": self.collection, "dim": self.dimension}})

    def collection_dimension(self) -> int:
        """!
        @brief Vector size of the existing collection (single or first named vector).
        @return The dimension.
        """
        info = self.client.get_collection(self.collection)
        vectors = info.config.params.vectors
        return int(vectors.size if isinstance(vectors, qm.VectorParams) else next(iter(vectors.values())).size)

    def recreate(self) -> None:
        """! @brief Drop and recreate the collection (used when the embedding model/dimension changes)."""
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self._create_collection()

    # --------------------------------------------------------------- writes
    def upsert(self, chunks: list[Chunk], vectors: np.ndarray, batch_size: int = 128) -> None:
        """!
        @brief Insert or update chunk vectors in batches; the chunk id is the point id.
        @param chunks Chunks; their metadata is stored as payload.
        @param vectors One vector per chunk (same order).
        @param batch_size Points per upsert request.
        @throws VectorStoreError If the counts differ or Qdrant rejects the write.
        """
        if len(chunks) != len(vectors):
            raise VectorStoreError("Number of chunks and vectors differ.")
        try:
            for start in range(0, len(chunks), batch_size):
                points = [
                    qm.PointStruct(id=chunk.chunk_id, vector=vector.tolist(), payload=chunk.to_payload())
                    for chunk, vector in zip(
                        chunks[start : start + batch_size], vectors[start : start + batch_size], strict=True
                    )
                ]
                self.client.upsert(self.collection, points=points, wait=True)
        except Exception as exc:
            raise VectorStoreError(f"Failed to index vectors: {exc}") from exc

    def delete_document(self, document_id: str) -> None:
        """!
        @brief Delete all points of a document.
        @param document_id Document id.
        @throws VectorStoreError If the delete fails.
        """
        try:
            self.client.delete(
                self.collection,
                points_selector=qm.FilterSelector(
                    filter=qm.Filter(
                        must=[qm.FieldCondition(key="document_id", match=qm.MatchValue(value=document_id))]
                    )
                ),
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to delete vectors for document {document_id}: {exc}") from exc

    # ---------------------------------------------------------------- reads
    def search(self, vector: np.ndarray, limit: int, search_filter: SearchFilter | None = None) -> list[RetrievedChunk]:
        """!
        @brief Cosine similarity search.
        @param vector Query embedding.
        @param limit Maximum number of results.
        @param search_filter Optional metadata filter (applied inside Qdrant).
        @return Results best first, with the cosine score in ``score`` and ``scores["vector"]``.
        @throws VectorStoreError If the search fails.
        """
        try:
            response = self.client.query_points(
                self.collection,
                query=vector.tolist(),
                limit=limit,
                query_filter=search_filter.to_qdrant() if search_filter else None,
                with_payload=True,
            )
        except Exception as exc:
            raise VectorStoreError(f"Vector search failed: {exc}") from exc
        return [
            RetrievedChunk(
                chunk=Chunk.from_payload(point.payload or {}),
                score=float(point.score),
                scores={"vector": float(point.score)},
                retriever="vector",
            )
            for point in response.points
        ]

    def count(self, document_id: str | None = None) -> int:
        """!
        @brief Exact number of stored points.
        @param document_id Only count points of this document; all points when None.
        @return The point count.
        """
        count_filter = None
        if document_id:
            count_filter = qm.Filter(
                must=[qm.FieldCondition(key="document_id", match=qm.MatchValue(value=document_id))]
            )
        return int(self.client.count(self.collection, count_filter=count_filter, exact=True).count)

    def health(self) -> dict:
        """!
        @brief Health info for the status endpoint; never raises.
        @return {"status": "ok", mode, points, dimension} or {"status": "error", mode, error}.
        """
        try:
            return {"status": "ok", "mode": self.mode, "points": self.count(), "dimension": self.dimension}
        except Exception as exc:
            return {"status": "error", "mode": self.mode, "error": str(exc)}

    def close(self) -> None:
        """! @brief Close the client (releases the embedded store's lock); errors are only logged."""
        try:
            self.client.close()
        except Exception:  # pragma: no cover - best effort on shutdown
            logger.debug("Error while closing Qdrant client", exc_info=True)
