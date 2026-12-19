"""!
@file graph_builder.py
@brief Knowledge graph construction and persistence.
@details
``NetworkXGraphStore`` keeps the graph in a ``MultiDiGraph`` persisted as JSON. A Neo4j store
would implement the same public methods with Cypher queries.

Provenance is tracked per document, so deleting a document removes exactly its
contribution: nodes/edges supported only by that document disappear, shared ones remain.
@author nitya
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import networkx as nx

from app.core.logging import get_logger
from app.graph.entity_extractor import ExtractionResult

logger = get_logger(__name__)

## Maximum number of evidence sentences stored per edge.
MAX_EVIDENCE_PER_EDGE = 5


class NetworkXGraphStore:
    """!
    @brief Knowledge graph in a NetworkX ``MultiDiGraph`` with per-document provenance, persisted as JSON.
    @details Nodes store ``label``, ``type``, ``documents`` (document id -> mention count) and ``chunks``
    (chunk id -> document id). Edges are keyed by relation name and store ``documents`` and up to
    MAX_EVIDENCE_PER_EDGE ``evidence`` sentences. All access is guarded by a re-entrant lock.
    """

    def __init__(self, path: Path | None) -> None:
        """!
        @brief Create the store and load the graph from ``path`` if it exists.
        @param path JSON file to persist to, or None for an in-memory graph.
        """
        self.path = path
        self.graph = nx.MultiDiGraph()
        self.aliases: dict[str, str] = {}
        self._lock = threading.RLock()
        self.load()

    # ------------------------------------------------------------ mutation
    def add_extraction(self, extraction: ExtractionResult) -> None:
        """!
        @brief Merge one document's entities and relations into the graph.
        @details Aliases are resolved to canonical nodes; entities without chunk ids, self-loops and relations
        to unknown nodes are skipped.
        @param extraction Extraction result for one document.
        """
        doc = extraction.document_id
        with self._lock:
            self.aliases.update(extraction.aliases)
            for key, info in extraction.entities.items():
                node = self.resolve(key)
                if not info.chunk_ids:
                    continue
                if node not in self.graph:
                    self.graph.add_node(node, label=info.label, type=info.entity_type, documents={}, chunks={})
                data = self.graph.nodes[node]
                data["documents"][doc] = data["documents"].get(doc, 0) + max(1, info.mentions)
                for chunk_id in info.chunk_ids:
                    data["chunks"][chunk_id] = doc
            for rel in extraction.relations:
                source, target = self.resolve(rel.source), self.resolve(rel.target)
                if source == target or source not in self.graph or target not in self.graph:
                    continue
                if not self.graph.has_edge(source, target, key=rel.relation):
                    self.graph.add_edge(
                        source, target, key=rel.relation, relation=rel.relation, documents={}, evidence=[]
                    )
                edge = self.graph.edges[source, target, rel.relation]
                edge["documents"][doc] = edge["documents"].get(doc, 0) + 1
                if len(edge["evidence"]) < MAX_EVIDENCE_PER_EDGE and all(
                    e["chunk_id"] != rel.chunk_id for e in edge["evidence"]
                ):
                    edge["evidence"].append({"chunk_id": rel.chunk_id, "document_id": doc, "sentence": rel.sentence})

    def remove_document(self, document_id: str) -> None:
        """!
        @brief Remove a document's contribution; nodes and edges no other document supports are deleted.
        @param document_id The document to remove.
        """
        with self._lock:
            for u, v, key, data in list(self.graph.edges(keys=True, data=True)):
                data["documents"].pop(document_id, None)
                data["evidence"] = [e for e in data["evidence"] if e["document_id"] != document_id]
                if not data["documents"]:
                    self.graph.remove_edge(u, v, key=key)
            for node, data in list(self.graph.nodes(data=True)):
                data["documents"].pop(document_id, None)
                data["chunks"] = {c: d for c, d in data["chunks"].items() if d != document_id}
                if not data["documents"]:
                    self.graph.remove_node(node)

    def clear(self) -> None:
        """! @brief Remove all nodes, edges and aliases (does not save)."""
        with self._lock:
            self.graph.clear()
            self.aliases.clear()

    def resolve(self, key: str) -> str:
        """!
        @brief Map an entity key to its canonical node id through the alias table.
        @param key Entity key.
        @return The canonical key, or ``key`` itself when it has no alias.
        """
        return self.aliases.get(key, key)

    # --------------------------------------------------------- persistence
    def save(self) -> None:
        """!
        @brief Write the graph to ``path`` atomically (temp file + replace); no-op for in-memory stores.
        @throws PermissionError If the file is still locked after 5 attempts.
        """
        if self.path is None:
            return
        with self._lock:
            payload = {
                "aliases": self.aliases,
                "nodes": [{"id": n, **d} for n, d in self.graph.nodes(data=True)],
                "edges": [{"source": u, "target": v, **d} for u, v, d in self.graph.edges(data=True)],
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            for attempt in range(5):
                try:
                    tmp.replace(self.path)
                    break
                except PermissionError:  # Windows: antivirus/indexer can briefly hold the target open
                    if attempt == 4:
                        raise
                    time.sleep(0.05 * (attempt + 1))

    def load(self) -> None:
        """! @brief Load the graph from ``path``; a missing or unreadable file leaves the graph empty (logged)."""
        if self.path is None or not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.error("Could not load knowledge graph; starting empty", extra={"data": {"error": str(exc)}})
            return
        with self._lock:
            self.graph.clear()
            self.aliases = payload.get("aliases", {})
            for node in payload.get("nodes", []):
                node_id = node.pop("id")
                self.graph.add_node(node_id, **node)
            for edge in payload.get("edges", []):
                source, target = edge.pop("source"), edge.pop("target")
                self.graph.add_edge(source, target, key=edge["relation"], **edge)

    # -------------------------------------------------------------- export
    def stats(self) -> dict:
        """!
        @brief Graph statistics for the UI.
        @return Node and edge counts, explicit (non co-occurrence) relation count, and counts per relation and
                entity type.
        """
        with self._lock:
            relation_counts: dict[str, int] = {}
            for _, _, rel in self.graph.edges(keys=True):
                relation_counts[rel] = relation_counts.get(rel, 0) + 1
            type_counts: dict[str, int] = {}
            for _, data in self.graph.nodes(data=True):
                type_counts[data.get("type", "concept")] = type_counts.get(data.get("type", "concept"), 0) + 1
            return {
                "nodes": self.graph.number_of_nodes(),
                "edges": self.graph.number_of_edges(),
                "explicit_relations": sum(v for k, v in relation_counts.items() if k != "co_occurs_with"),
                "relation_types": dict(sorted(relation_counts.items(), key=lambda kv: -kv[1])),
                "entity_types": type_counts,
            }

    def top_entities(self, limit: int = 25) -> list[dict]:
        """!
        @brief The most connected entities.
        @param limit Number of entities to return.
        @return Dicts with ``id``, ``label``, ``type``, ``degree`` and number of ``documents``, by degree.
        """
        with self._lock:
            ranked = sorted(self.graph.degree(), key=lambda kv: -kv[1])[:limit]
            return [
                {
                    "id": node,
                    "label": self.graph.nodes[node].get("label", node),
                    "type": self.graph.nodes[node].get("type", "concept"),
                    "degree": degree,
                    "documents": len(self.graph.nodes[node].get("documents", {})),
                }
                for node, degree in ranked
            ]

    def entity_count_for_document(self, document_id: str) -> int:
        """!
        @brief Number of graph entities mentioned in a document.
        @param document_id The document.
        @return The entity count.
        """
        with self._lock:
            return sum(1 for _, d in self.graph.nodes(data=True) if document_id in d.get("documents", {}))
