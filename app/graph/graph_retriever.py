"""Graph-based retrieval (the "Graph" in GraphRAG).

1. **Entity linking** - map query n-grams to graph nodes (exact key / alias match first,
   then token-subset match for multi-word entities).
2. **Multi-hop traversal** - breadth-first expansion up to ``max_hops`` over the
   undirected view; facts are scored by relation strength and decay with hop distance.
3. **Path explanation** - when two or more entities are linked, the shortest connecting
   path is added so "how is X related to Y" questions get the bridging facts.
4. **Grounding** - facts carry the chunk IDs they were extracted from; those chunks are
   returned as citable passages, so graph answers are still cited to source text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import combinations

import networkx as nx

from app.core.models import GraphFact, RetrievedChunk
from app.core.text_utils import STOPWORDS, normalize_token
from app.graph.graph_builder import NetworkXGraphStore
from app.persistence.repositories import DocumentRepository
from app.retrieval.vector_store import SearchFilter

CO_OCCURRENCE_WEIGHT = 0.25
_GENERIC_SINGLE_TOKENS = {
    "data",
    "day",
    "week",
    "month",
    "year",
    "team",
    "value",
    "metric",
    "rule",
    "process",
    "system",
    "time",
    "number",
}


@dataclass
class GraphSearchResult:
    query: str
    entities: list[dict] = field(default_factory=list)
    facts: list[GraphFact] = field(default_factory=list)
    chunks: list[RetrievedChunk] = field(default_factory=list)
    paths: list[list[str]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "entities": self.entities,
            "facts": [f.model_dump() for f in self.facts],
            "paths": self.paths,
            "chunks": [c.model_dump(mode="json") for c in self.chunks],
        }


class GraphRetriever:
    def __init__(self, store: NetworkXGraphStore, documents: DocumentRepository) -> None:
        self.store = store
        self.documents = documents

    # ------------------------------------------------------------ linking
    def link_entities(self, query: str, max_entities: int = 6) -> list[str]:
        graph = self.store.graph
        if graph.number_of_nodes() == 0:
            return []
        raw = re.sub(r"[^\w\s-]", " ", query.lower()).split()
        tokens = [normalize_token(t) if "_" not in t and "-" not in t else t for t in raw]
        found: list[str] = []
        covered: set[int] = set()
        for n in range(min(6, len(tokens)), 0, -1):
            for i in range(len(tokens) - n + 1):
                if any(j in covered for j in range(i, i + n)):
                    continue
                gram = " ".join(tokens[i : i + n])
                if n == 1 and (gram in STOPWORDS or len(gram) < 3):
                    continue
                node = self.store.resolve(gram)
                if node in graph and node not in found:
                    found.append(node)
                    covered.update(range(i, i + n))
        if len(found) < 2:
            # Token-subset fallback: multi-word entities whose words all appear in the query.
            query_terms = {t for t in tokens if t not in STOPWORDS}
            candidates = []
            for node in graph.nodes:
                parts = node.split()
                if len(parts) >= 2 and set(parts) <= query_terms and node not in found:
                    candidates.append((len(parts), graph.degree(node), node))
            found.extend(node for *_, node in sorted(candidates, reverse=True))
        # Prefer specific entities: drop generic single tokens when better matches exist.
        specific = [n for n in found if n not in _GENERIC_SINGLE_TOKENS]
        return (specific or found)[:max_entities]

    # ---------------------------------------------------------- traversal
    def search(
        self,
        query: str,
        max_hops: int = 2,
        max_facts: int = 15,
        top_k: int = 5,
        search_filter: SearchFilter | None = None,
    ) -> GraphSearchResult:
        result = GraphSearchResult(query=query)
        with self.store._lock:
            graph = self.store.graph
            seeds = self.link_entities(query)
            if not seeds:
                return result
            result.entities = [
                {
                    "id": s,
                    "label": graph.nodes[s].get("label", s),
                    "type": graph.nodes[s].get("type"),
                    "degree": graph.degree(s),
                }
                for s in seeds
            ]
            facts = self._expand(graph, seeds, max_hops)
            facts.extend(self._paths(graph, seeds, result, max_hops + 1))
            facts = _dedupe_facts(facts)
            facts.sort(key=lambda f: f.weight, reverse=True)
            result.facts = facts[:max_facts]
            chunk_scores = self._chunk_scores(graph, seeds, result.facts)

        chunks = self.documents.get_chunks(list(chunk_scores))
        retrieved = [
            RetrievedChunk(
                chunk=c, score=chunk_scores[c.chunk_id], scores={"graph": chunk_scores[c.chunk_id]}, retriever="graph"
            )
            for c in chunks
            if search_filter is None or search_filter.matches(c)
        ]
        retrieved.sort(key=lambda r: r.score, reverse=True)
        result.chunks = retrieved[:top_k]
        return result

    def _expand(self, graph: nx.MultiDiGraph, seeds: list[str], max_hops: int) -> list[GraphFact]:
        facts: list[GraphFact] = []
        frontier = set(seeds)
        visited = set(seeds)
        for hop in range(1, max_hops + 1):
            next_frontier: set[str] = set()
            for node in frontier:
                edges = [(u, v, d) for u, v, d in graph.out_edges(node, data=True)]
                edges += [(u, v, d) for u, v, d in graph.in_edges(node, data=True)]
                for u, v, data in edges:
                    explicit = data["relation"] != "co_occurs_with"
                    if hop > 1 and not explicit:
                        continue  # only follow strong (explicit) relations beyond the first hop
                    facts.append(self._fact(graph, u, v, data, hop))
                    other = v if u == node else u
                    if other not in visited and explicit:
                        next_frontier.add(other)
            visited |= next_frontier
            frontier = next_frontier
            if not frontier:
                break
        return facts

    def _paths(
        self, graph: nx.MultiDiGraph, seeds: list[str], result: GraphSearchResult, cutoff: int
    ) -> list[GraphFact]:
        if len(seeds) < 2:
            return []
        undirected = graph.to_undirected(as_view=True)
        explicit = nx.subgraph_view(undirected, filter_edge=lambda u, v, key: key != "co_occurs_with")
        facts: list[GraphFact] = []
        for a, b in list(combinations(seeds, 2))[:6]:
            # Prefer chains of explicit relations; fall back to co-occurrence links.
            paths = _shortest_paths(explicit, a, b, cutoff) or _shortest_paths(undirected, a, b, cutoff)
            for path in paths:
                path_id = len(result.paths)
                result.paths.append([graph.nodes[n].get("label", n) for n in path])
                for hop, (u, v) in enumerate(zip(path, path[1:], strict=False), start=1):
                    # Consider both directions so an explicit relation wins over a co-occurrence edge.
                    candidates = [(u, v, d) for d in (graph.get_edge_data(u, v) or {}).values()]
                    candidates += [(v, u, d) for d in (graph.get_edge_data(v, u) or {}).values()]
                    if not candidates:
                        continue
                    src, dst, best = max(
                        candidates,
                        key=lambda c: (c[2]["relation"] != "co_occurs_with", sum(c[2]["documents"].values())),
                    )
                    fact = self._fact(graph, src, dst, best, hop)
                    fact.weight *= 1.5  # bridging facts directly answer relationship questions
                    fact.on_path = True
                    fact.path_ids = [path_id]
                    facts.append(fact)
        return facts

    @staticmethod
    def _fact(graph: nx.MultiDiGraph, u: str, v: str, data: dict, hop: int) -> GraphFact:
        support = sum(data["documents"].values())
        strength = 1.0 if data["relation"] != "co_occurs_with" else CO_OCCURRENCE_WEIGHT
        return GraphFact(
            source=graph.nodes[u].get("label", u),
            relation=data["relation"],
            target=graph.nodes[v].get("label", v),
            hop=hop,
            weight=round(strength * (1 + 0.2 * min(support, 5)) / hop, 4),
            chunk_ids=[e["chunk_id"] for e in data["evidence"]],
            evidence=data["evidence"][0]["sentence"] if data["evidence"] else None,
        )

    @staticmethod
    def _chunk_scores(graph: nx.MultiDiGraph, seeds: list[str], facts: list[GraphFact]) -> dict[str, float]:
        scores: dict[str, float] = {}
        for fact in facts:
            for chunk_id in fact.chunk_ids:
                scores[chunk_id] = scores.get(chunk_id, 0.0) + fact.weight
        for seed in seeds:
            for chunk_id in graph.nodes[seed].get("chunks", {}):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 0.3
        return scores


def _shortest_paths(graph: nx.Graph, a: str, b: str, cutoff: int, limit: int = 3) -> list[list[str]]:
    """Up to ``limit`` equally short paths (e.g. both a lineage chain and a KPI-containment chain)."""
    try:
        paths = []
        for path in nx.all_shortest_paths(graph, a, b):
            if len(path) - 1 > cutoff:
                break
            paths.append(path)
            if len(paths) >= limit:
                break
        return paths
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []


def _dedupe_facts(facts: list[GraphFact]) -> list[GraphFact]:
    best: dict[tuple[str, str, str], GraphFact] = {}
    for fact in facts:
        key = (fact.source, fact.relation, fact.target)
        previous = best.get(key)
        if previous is None or fact.weight > previous.weight:
            best[key] = fact
        kept = best[key]
        if previous is not None:
            kept.on_path = kept.on_path or previous.on_path or fact.on_path
            kept.path_ids = sorted(set(previous.path_ids) | set(fact.path_ids))
    return list(best.values())
