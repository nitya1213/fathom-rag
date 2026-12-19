"""!
@file test_graph.py
@brief Unit tests for entity/relation extraction, graph persistence and multi-hop graph retrieval.
@details
Uses a small lineage fixture (fact_orders -> customer_weekly_summary -> Sales Performance Dashboard)
plus a KPI chunk with an alias (CAC) spread over two documents.
@author nitya
"""

from __future__ import annotations

from app.graph.entity_extractor import EntityExtractor, normalize_entity
from app.graph.graph_builder import NetworkXGraphStore
from app.graph.graph_retriever import GraphRetriever
from tests.conftest import make_chunk

DASHBOARD = normalize_entity("Sales Performance Dashboard")

LINEAGE = [
    make_chunk(
        "fact_orders is derived from stg_orders. fact_orders feeds into customer_weekly_summary.",
        "c1",
        document_id="doc_a",
        name="pipeline.md",
        section="Pipeline > Lineage",
    ),
    make_chunk(
        "customer_weekly_summary feeds into the Sales Performance Dashboard.",
        "c2",
        document_id="doc_a",
        name="pipeline.md",
        index=1,
        section="Pipeline > Lineage",
    ),
    make_chunk(
        "Customer Acquisition Cost (CAC) is reviewed monthly. Marketing spend depends on CAC.",
        "c3",
        document_id="doc_b",
        name="kpi.md",
        section="KPIs",
    ),
]


class _ChunkLookup:
    """! @brief Stand-in for ``DocumentRepository.get_chunks`` backed by an in-memory dict."""

    def __init__(self, chunks=LINEAGE) -> None:
        """!
        @brief Index the given chunks by chunk id.
        @param chunks Chunks to serve.
        """
        self.by_id = {c.chunk_id: c for c in chunks}

    def get_chunks(self, chunk_ids):
        """!
        @brief Return the known chunks for the given ids, skipping unknown ids.
        @param chunk_ids Chunk ids to look up.
        @return Matching chunks in request order.
        """
        return [self.by_id[c] for c in chunk_ids if c in self.by_id]


def _store(tmp_path, chunks=LINEAGE) -> NetworkXGraphStore:
    """!
    @brief Build a graph store from the chunks, extracting one batch per document.
    @param tmp_path Directory for the graph.json file.
    @param chunks Chunks to extract from.
    @return The populated (unsaved) graph store.
    """
    store = NetworkXGraphStore(tmp_path / "graph.json")
    extractor = EntityExtractor()
    for doc_id in sorted({c.document_id for c in chunks}):
        store.add_extraction(extractor.extract(doc_id, [c for c in chunks if c.document_id == doc_id]))
    return store


def test_normalize_entity():
    """! @brief Entity names are lowercased, stripped of articles/markup and pronouns are rejected."""
    assert normalize_entity("the Customer Churn Rate") == "customer churn rate"
    assert normalize_entity("**fact_orders** table") == "fact_orders"
    assert normalize_entity("it") is None


def test_extractor_finds_explicit_relations_and_aliases():
    """! @brief Explicit derived_from/feeds_into relations and acronym aliases are extracted with chunk provenance."""
    result = EntityExtractor().extract("doc_a", LINEAGE)  # one batch is fine for the test
    triples = {(r.source, r.relation, r.target) for r in result.relations}
    assert ("fact_orders", "derived_from", "stg_orders") in triples
    assert ("fact_orders", "feeds_into", "customer_weekly_summary") in triples
    assert ("customer_weekly_summary", "feeds_into", DASHBOARD) in triples
    assert result.aliases.get("cac") == "customer acquisition cost"
    assert all(r.chunk_id for r in result.relations)  # provenance


def test_graph_persists_and_reloads(tmp_path):
    """! @brief A saved graph reloads with the same nodes, edges and aliases."""
    store = _store(tmp_path)
    store.save()
    reloaded = NetworkXGraphStore(tmp_path / "graph.json")
    assert reloaded.stats()["nodes"] == store.stats()["nodes"] > 0
    assert reloaded.stats()["edges"] == store.stats()["edges"]
    assert reloaded.resolve("cac") == "customer acquisition cost"


def test_remove_document_drops_its_nodes_and_edges(tmp_path):
    """! @brief Removing a document drops the nodes and edges only it contributed."""
    store = _store(tmp_path)
    store.remove_document("doc_a")
    assert "fact_orders" not in store.graph
    assert all("doc_a" not in data.get("documents", []) for _, _, data in store.graph.edges(data=True))


def test_multi_hop_path_between_entities(tmp_path):
    """! @brief A two-hop question finds the path between both entities and returns the supporting chunks."""
    retriever = GraphRetriever(_store(tmp_path), _ChunkLookup())
    result = retriever.search("How is fact_orders related to the Sales Performance Dashboard?", max_hops=2)
    assert {"fact_orders", DASHBOARD} <= {e["id"] for e in result.entities}
    path = [label.lower() for label in result.paths[0]]
    expected = ["fact_orders", "customer_weekly_summary", "sales performance dashboard"]  # display labels
    assert path in (expected, expected[::-1])
    on_path = [f for f in result.facts if f.on_path]
    assert {f.relation for f in on_path} == {"feeds_into"}
    assert {c.chunk_id for c in result.chunks} >= {"c1", "c2"}
    assert all("graph" in c.scores for c in result.chunks)


def test_graph_search_without_known_entities_returns_nothing(tmp_path):
    """! @brief A question naming no known entity yields no facts and no chunks."""
    result = GraphRetriever(_store(tmp_path), _ChunkLookup()).search("parental leave policy")
    assert not result.facts and not result.chunks
