"""!
@file test_ingestion_and_persistence.py
@brief Document ingestion -> SQLite + Qdrant + graph, deletion, re-indexing and restart persistence.
@author nitya
"""

from __future__ import annotations

import pytest

from app.api.dependencies import AppContainer
from app.core.exceptions import EmptyDocumentError, NotFoundError, UnsupportedFileTypeError
from app.embeddings.provider import HashingEmbeddingProvider
from app.generation.llm_provider import MockLLMProvider
from app.retrieval.reranker import LexicalOverlapReranker
from app.services.chat_service import ChatOptions
from tests.conftest import SAMPLE_DIR, make_settings

DOC = b"# Expense Rules\n\n## Timing\n\nExpense claims are reimbursed every Friday by the expense_sync job.\n"


def test_ingest_indexes_chunks_vectors_and_graph(container: AppContainer):
    """! @brief Uploading a document stores metadata, chunks, vectors, graph nodes and the original file."""
    result = container.document_service.upload(DOC, "expenses.md", category="finance", tags=["expenses"])
    assert result.status == "indexed" and result.chunks >= 1
    doc = container.document_service.get_document(result.document_id, include_chunks=True)
    assert doc["status"] == "indexed" and doc["category"] == "finance" and doc["tags"] == ["expenses"]
    assert doc["vector_count"] == result.chunks == len(doc["chunks"])
    assert container.vector_store.count() == result.chunks
    assert container.graph.stats()["nodes"] > 0
    assert (container.settings.upload_path / f"{result.document_id}.md").exists()


def test_duplicate_upload_is_detected_and_force_reingests(container: AppContainer):
    """! @brief Identical content is reported as a duplicate unless force=True."""
    first = container.document_service.upload(DOC, "expenses.md")
    duplicate = container.document_service.upload(DOC, "expenses.md")
    assert duplicate.status == "duplicate" and duplicate.document_id == first.document_id
    forced = container.document_service.upload(DOC, "expenses.md", force=True)
    assert forced.status == "indexed"
    assert len(container.document_service.list_documents()) == 1


def test_new_version_with_same_name_replaces_old_one(container: AppContainer):
    """! @brief A changed file with the same name replaces the previous version."""
    old = container.document_service.upload(DOC, "expenses.md")
    new = container.document_service.upload(DOC.replace(b"Friday", b"Thursday"), "expenses.md")
    assert new.replaced_document_ids == [old.document_id]
    assert [d["document_id"] for d in container.document_service.list_documents()] == [new.document_id]
    assert container.vector_store.count() == new.chunks


def test_delete_removes_everything(container: AppContainer):
    """! @brief Deleting a document removes its vectors, chunks and graph nodes; deleting again raises NotFoundError."""
    result = container.document_service.upload(DOC, "expenses.md")
    container.document_service.delete(result.document_id)
    assert container.vector_store.count() == 0
    assert container.documents.all_chunks() == []
    assert container.graph.stats()["nodes"] == 0
    with pytest.raises(NotFoundError):
        container.document_service.get_document(result.document_id)
    with pytest.raises(NotFoundError):
        container.document_service.delete(result.document_id)


def test_invalid_files_are_rejected_without_side_effects(container: AppContainer):
    """! @brief Unsupported and empty files are rejected and nothing is stored."""
    with pytest.raises(UnsupportedFileTypeError):
        container.document_service.upload(b"data", "sheet.xlsx")
    with pytest.raises(EmptyDocumentError):
        container.document_service.upload(b"   \n  ", "empty.txt")
    assert container.document_service.list_documents() == []


def test_ingest_all_sample_formats(loaded_container: AppContainer):
    """!
    @brief All sample formats (Markdown, TXT, PDF) are indexed with categories, and PDF chunks keep pages and
           sections.
    """
    docs = loaded_container.document_service.list_documents()
    assert {d["document_type"] for d in docs} == {"markdown", "txt", "pdf"}
    assert all(d["status"] == "indexed" for d in docs)
    assert {d["category"] for d in docs} == {"ai_ml", "business", "operations", "technology"}
    for pdf in (d for d in docs if d["document_type"] == "pdf"):
        pdf_chunks = loaded_container.documents.chunks_for_document(pdf["document_id"])
        assert pdf["page_count"] >= 2
        assert {c.page_number for c in pdf_chunks} == set(range(1, pdf["page_count"] + 1))
        assert all(c.section for c in pdf_chunks)  # headings are recovered from the PDF text


def test_sample_auto_ingestion_only_runs_on_empty_knowledge_base(container: AppContainer):
    """!
    @brief Sample auto-ingestion loads all 29 documents once and does nothing when the knowledge base is not empty.
    """
    expected = sum(1 for p in SAMPLE_DIR.rglob("*") if p.suffix in {".md", ".txt", ".pdf"})
    assert container.ingest_samples_if_empty() == expected
    assert container.documents.stats()["documents"] == expected == 29
    categories = {d["category"] for d in container.document_service.list_documents()}
    assert categories == {"ai_ml", "business", "operations", "technology"}
    assert container.ingest_samples_if_empty() == 0


def test_reindex_rechunk_keeps_counts_consistent(loaded_container: AppContainer):
    """! @brief A full re-chunk re-index keeps vector and chunk counts consistent."""
    before = loaded_container.vector_store.count()
    report = loaded_container.document_service.reindex(recreate=True, rechunk=True)
    assert not report["failed"]
    assert len(report["reindexed"]) == len(loaded_container.document_service.list_documents())
    assert loaded_container.vector_store.count() == before == len(loaded_container.documents.all_chunks())


def test_state_persists_across_restart(tmp_path):
    """! @brief Documents, vectors, graph and chat history survive closing and reopening the container."""
    settings = make_settings(tmp_path, qdrant_in_memory=False)

    def build() -> AppContainer:
        """! @brief Create a container on the shared on-disk settings."""
        return AppContainer(
            settings,
            embedding_provider=HashingEmbeddingProvider(384),
            llm=MockLLMProvider(),
            reranker=LexicalOverlapReranker(),
        )

    first = build()
    result = first.document_service.ingest_path(SAMPLE_DIR / "technology" / "data_quality_framework.txt")
    first.chat_service.ask("What does rule DQ-004 check?", "s1", ChatOptions(mode="v2"))
    nodes = first.graph.stats()["nodes"]
    first.close()

    second = build()
    try:
        assert [d["document_id"] for d in second.document_service.list_documents()] == [result.document_id]
        assert second.vector_store.count() == result.chunks
        assert second.graph.stats()["nodes"] == nodes
        assert len(second.chat_service.history("s1")) == 2
        hits = second.retrieval.search("foreign key referenced dimension table", "hybrid", top_k=3)
        assert hits.results and "DQ-004" in hits.results[0].chunk.text
    finally:
        second.close()


def test_concurrent_identical_uploads_are_serialised(container, monkeypatch):
    """! @brief Parallel identical uploads index once and report the rest as duplicates."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    # Slow embedding widens the race window; without the pipeline lock this raises IntegrityError.
    embed = container.embeddings.embed_documents
    monkeypatch.setattr(container.embeddings, "embed_documents", lambda texts: (time.sleep(0.2), embed(texts))[1])
    content = b"# Lock test\n\nParallel uploads of identical content must not collide on the primary key.\n"
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda i: container.pipeline.ingest(content, f"lock_{i}.md"), range(4)))
    assert sorted(r.status for r in results) == ["duplicate", "duplicate", "duplicate", "indexed"]
