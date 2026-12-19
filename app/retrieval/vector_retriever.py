"""Dense (semantic) retrieval: query embedding -> Qdrant cosine search."""

from __future__ import annotations

from app.core.models import RetrievedChunk
from app.embeddings.embedding_service import EmbeddingService
from app.retrieval.vector_store import QdrantVectorStore, SearchFilter


class VectorRetriever:
    name = "vector"

    def __init__(self, embeddings: EmbeddingService, store: QdrantVectorStore) -> None:
        self.embeddings = embeddings
        self.store = store

    def retrieve(self, query: str, top_k: int, search_filter: SearchFilter | None = None) -> list[RetrievedChunk]:
        vector = self.embeddings.embed_query(query)
        return self.store.search(vector, limit=top_k, search_filter=search_filter)
