"""!
@file vector_retriever.py
@brief Dense (semantic) retrieval: query embedding -> Qdrant cosine search.
@author nitya
"""

from __future__ import annotations

from app.core.models import RetrievedChunk
from app.embeddings.embedding_service import EmbeddingService
from app.retrieval.vector_store import QdrantVectorStore, SearchFilter


class VectorRetriever:
    """!
    @brief Embeds the query and searches the vector store.
    """

    name = "vector"

    def __init__(self, embeddings: EmbeddingService, store: QdrantVectorStore) -> None:
        """!
        @brief Combine an embedding service and a vector store.
        @param embeddings Embedding service for queries.
        @param store Qdrant vector store.
        """
        self.embeddings = embeddings
        self.store = store

    def retrieve(self, query: str, top_k: int, search_filter: SearchFilter | None = None) -> list[RetrievedChunk]:
        """!
        @brief Retrieve the most similar chunks.
        @param query Search query.
        @param top_k Maximum number of results.
        @param search_filter Optional metadata filter.
        @return Results ordered by cosine similarity, best first.
        """
        vector = self.embeddings.embed_query(query)
        return self.store.search(vector, limit=top_k, search_filter=search_filter)
