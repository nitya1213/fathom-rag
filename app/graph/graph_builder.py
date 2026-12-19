"""Knowledge graph construction and persistence.

``NetworkXGraphStore`` keeps the graph in a ``MultiDiGraph`` persisted as JSON. A Neo4j store
would implement the same public methods with Cypher queries.

Provenance is tracked per document, so deleting a document removes exactly its
contribution: nodes/edges supported only by that document disappear, shared ones remain.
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

MAX_EVIDENCE_PER_EDGE = 5


class NetworkXGraphStore:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.graph = nx.MultiDiGraph()
        self.aliases: dict[str, str] = {}
        self._lock = threading.RLock()
        self.load()

    # ------------------------------------------------------------ mutation
    def add_extraction(self, extraction: ExtractionResult) -> None:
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
        with self._lock:
            self.graph.clear()
            self.aliases.clear()

    def resolve(self, key: str) -> str:
        return self.aliases.get(key, key)

    # --------------------------------------------------------- persistence
    def save(self) -> None:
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
        with self._lock:
            return sum(1 for _, d in self.graph.nodes(data=True) if document_id in d.get("documents", {}))
