"""!
@file dependencies.py
@brief Composition root: builds every component once from settings and exposes it to FastAPI.
@details
Tests construct an ``AppContainer`` with overrides (hashing embeddings, in-memory Qdrant,
mock LLM) instead of patching globals.
@author nitya
"""

from __future__ import annotations

from fastapi import Request

from app.agents.orchestrator import AgentOrchestrator
from app.agents.query_router import QueryRouter
from app.agents.tools import build_tool_registry
from app.core.config import Settings
from app.core.logging import get_logger
from app.embeddings.embedding_service import EmbeddingService
from app.embeddings.provider import EmbeddingProvider, create_embedding_provider
from app.evaluation.evaluation_runner import EvaluationRunner
from app.generation.answer_generator import AnswerGenerator
from app.generation.llm_provider import LLMProvider, create_llm_provider
from app.generation.validator import AnswerValidator
from app.graph.entity_extractor import EntityExtractor
from app.graph.graph_builder import NetworkXGraphStore
from app.graph.graph_retriever import GraphRetriever
from app.ingestion.pipeline import IngestionPipeline
from app.persistence.database import Database
from app.persistence.repositories import ChatRepository, DocumentRepository, EvaluationRepository
from app.retrieval.evidence import EvidenceGate
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.keyword_retriever import KeywordRetriever
from app.retrieval.reranker import CrossEncoderReranker, Reranker
from app.retrieval.vector_retriever import VectorRetriever
from app.retrieval.vector_store import QdrantVectorStore
from app.services.analytics_service import AnalyticsService
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.services.retrieval_service import RetrievalService

logger = get_logger(__name__)
_UNSET = object()  # sentinel: "not overridden", so an explicit None can still mean "disabled"


class AppContainer:
    """!
    @brief Holds every application component, wired together once from Settings.
    @details Build order: persistence, embeddings + vector store, retrievers + reranker, knowledge
    graph, retrieval service + evidence gate, generation, ingestion, analytics, router, agent tools,
    orchestrator, chat service, evaluation runner.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        llm: LLMProvider | None | object = _UNSET,
        reranker: Reranker | None | object = _UNSET,
    ) -> None:
        """!
        @brief Build all components and create the data directories and database schema.
        @param settings Application settings.
        @param embedding_provider Embedding provider override; None builds one from settings.
        @param llm LLM override; None disables the LLM (extractive mode), unset builds one from settings.
        @param reranker Reranker override; None disables reranking, unset builds the cross-encoder if enabled.
        """
        self.settings = settings
        settings.ensure_directories()

        # Persistence
        self.db = Database(settings.sqlalchemy_url)
        self.db.create_schema()
        self.documents = DocumentRepository(self.db)
        self.chats = ChatRepository(self.db)
        self.evaluations = EvaluationRepository(self.db)

        # Embeddings + vector store
        provider = embedding_provider or create_embedding_provider(
            settings.embedding_provider,
            settings.embedding_model,
            settings.embedding_device,
            settings.embedding_batch_size,
            settings.embedding_dimension,
        )
        self.embeddings = EmbeddingService(provider, batch_size=settings.embedding_batch_size)
        self.vector_store = QdrantVectorStore(
            settings.qdrant_collection,
            self.embeddings.dimension,
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
            path=str(settings.qdrant_storage_path),
            in_memory=settings.qdrant_in_memory,
        )

        # Retrieval
        self.vector_retriever = VectorRetriever(self.embeddings, self.vector_store)
        self.keyword_retriever = KeywordRetriever(self.documents.all_chunks, self.documents.corpus_fingerprint)
        self.hybrid_retriever = HybridRetriever(self.vector_retriever, self.keyword_retriever, rrf_k=settings.rrf_k)
        if reranker is _UNSET:
            reranker = (
                CrossEncoderReranker(settings.reranker_model, device=settings.embedding_device)
                if settings.reranker_enabled
                else None
            )
        self.reranker: Reranker | None = reranker  # type: ignore[assignment]

        # Knowledge graph
        self.graph = NetworkXGraphStore(settings.graph_file)
        self.graph_retriever = GraphRetriever(self.graph, self.documents)

        self.retrieval = RetrievalService(
            self.vector_retriever,
            self.keyword_retriever,
            self.hybrid_retriever,
            self.graph_retriever,
            self.reranker,
            settings.retrieval_top_k,
            settings.retrieval_candidate_k,
            settings.graph_max_hops,
            settings.rrf_k,
        )
        self.gate = EvidenceGate(settings.min_vector_score, settings.min_rerank_score, settings.min_keyword_coverage)

        # Generation
        self.llm: LLMProvider | None = create_llm_provider(settings) if llm is _UNSET else llm  # type: ignore[assignment]
        self.validator = AnswerValidator()
        scorer = self.reranker.score if isinstance(self.reranker, CrossEncoderReranker) else None
        self.generator = AnswerGenerator(self.llm, self.validator, scorer)

        # Ingestion
        self.pipeline = IngestionPipeline(
            settings, self.documents, self.embeddings, self.vector_store, self.graph, EntityExtractor()
        )
        self.document_service = DocumentService(self.pipeline, self.documents, self.vector_store)

        # Analytics, agents, chat
        self.analytics = AnalyticsService(settings.resolve(settings.analytics_dataset_path))
        self.router = QueryRouter(
            self.analytics.looks_like_analytics,
            self.llm,
            settings.router_use_llm,
            data_cue=self.analytics.data_cue,
            dataset_description=self.analytics.short_description(),
        )
        self.tools = build_tool_registry(
            self.retrieval, self.graph_retriever, self.documents, self.analytics, settings.graph_max_hops
        )
        self.orchestrator = AgentOrchestrator(
            self.tools, self.llm, settings.agent_max_steps, self.analytics.looks_like_analytics
        )
        self.chat_service = ChatService(
            self.retrieval,
            self.router,
            self.orchestrator,
            self.generator,
            self.gate,
            self.chats,
            self.llm,
            settings.history_turns,
            settings.retrieval_top_k,
        )
        self.evaluation = EvaluationRunner(
            settings, self.retrieval, self.chat_service, self.documents, self.embeddings, self.evaluations, self.llm
        )

    def warmup(self) -> None:
        """! @brief Load models eagerly so the first user request is not slow."""
        self.embeddings.embed_query("warmup")
        if self.reranker is not None and self.reranker.available:
            logger.info("Reranker ready", extra={"data": {"model": self.reranker.name}})

    def ingest_samples_if_empty(self) -> int:
        """!
        @brief Index the bundled sample documents when the knowledge base is empty.
        @details Files that fail are logged and skipped.
        @return Number of files indexed (0 if the knowledge base already had documents).
        """
        if self.documents.stats()["documents"] > 0:
            return 0
        folder = self.settings.resolve(self.settings.sample_documents_dir)
        indexed = 0
        for path, category in self.document_service.folder_files(folder, self.settings.allowed_extensions):
            try:
                self.document_service.ingest_path(path, category=category)
                indexed += 1
            except Exception:
                logger.exception("Sample ingestion failed", extra={"data": {"file": path.name}})
        logger.info("Sample documents indexed", extra={"data": {"files": indexed, "folder": str(folder)}})
        return indexed

    def health(self) -> dict:
        """!
        @brief Collect the status of every component for the health endpoint.
        @return Dict with vector store, database, embedding, reranker, LLM, knowledge graph and
        analytics dataset status.
        """
        return {
            "vector_store": self.vector_store.health(),
            "database": self.documents.stats(),
            "embedding_model": self.embeddings.model_name,
            "embedding_dimension": self.embeddings.dimension,
            "reranker": {
                "enabled": self.reranker is not None,
                "available": bool(self.reranker is not None and self.reranker.available),
                "model": getattr(self.reranker, "name", None),
            },
            "llm": {
                "provider": self.llm.name if self.llm else "none",
                "model": self.llm.model if self.llm else None,
                "mode": "generative" if self.llm else "extractive",
            },
            "knowledge_graph": self.graph.stats(),
            "analytics_dataset": self.analytics.available,
        }

    def close(self) -> None:
        """! @brief Release the vector store and database connections."""
        self.vector_store.close()
        self.db.engine.dispose()


def get_container(request: Request) -> AppContainer:
    """!
    @brief FastAPI dependency returning the container created in the lifespan hook.
    @param request Current request.
    @return The AppContainer stored on app.state.
    """
    return request.app.state.container
