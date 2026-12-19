"""!
@file graph_retriever.py
@brief Graph-based retrieval (the "Graph" in GraphRAG).
@details
1. **Entity linking** - map query n-grams to graph nodes (exact key / alias match first,
   then token-subset match for multi-word entities).
2. **Multi-hop traversal** - breadth-first expansion up to ``max_hops`` over the
   undirected view; facts are scored by relation strength and decay with hop distance.
3. **Path explanation** - when two or more entities are linked, the shortest connecting
   path is added so "how is X related to Y" questions get the bridging facts.
4. **Grounding** - facts carry the chunk IDs they were extracted from; those chunks are
   returned as citable passages, so graph answers are still cited to source text.
@author nitya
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

## Strength of a co-occurrence edge relative to an explicit relation (1.0).
CO_OCCURRENCE_WEIGHT = 0.25
## Single-word entities too generic to prefer when more specific entities are linked.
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
    """!
    @brief Result of a graph search.
    @par Fields
    - entities: Linked query entities (id, label, type, degree).
    - facts: Scored facts from traversal and connecting paths.
    - chunks: Source passages the facts were extracted from, scored by fact weight.
    - paths: Connecting paths between linked entities, as lists of node labels.
    """

    query: str
    entities: list[dict] = field(default_factory=list)
    facts: list[GraphFact] = field(default_factory=list)
    chunks: list[RetrievedChunk] = field(default_factory=list)
    paths: list[list[str]] = field(default_factory=list)

    def to_dict(self) -> dict:
        """! @brief The result as a JSON-ready dict."""
        return {
            "query": self.query,
            "entities": self.entities,
            "facts": [f.model_dump() for f in self.facts],
            "paths": self.paths,
            "chunks": [c.model_dump(mode="json") for c in self.chunks],
        }


class GraphRetriever:
    """! @brief Links query entities to the knowledge graph, traverses it and returns cited facts and passages."""

    def __init__(self, store: NetworkXGraphStore, documents: DocumentRepository) -> None:
        """!
        @brief Create the retriever.
        @param store The knowledge graph store.
        @param documents Repository used to load the source chunks of the facts.
        """
        self.store = store
        self.documents = documents

    # ------------------------------------------------------------ linking
    def link_entities(self, query: str, max_entities: int = 6) -> list[str]:
        """!
        @brief Map query n-grams (longest first, up to 6 words) to graph nodes.
        @details Exact key / alias matches come first; with fewer than two matches, multi-word entities whose
        words all appear in the query are added. Generic single tokens are dropped when better matches exist.
        @param query The user's question.
        @param max_entities Maximum number of entities to return.
        @return Node ids of the linked entities.
        """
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
        """!
        @brief Link entities, expand the graph around them, add connecting paths and fetch the source chunks.
        @param query The user's question.
        @param max_hops Traversal depth; connecting paths may be one hop longer.
        @param max_facts Maximum number of facts kept (highest weight first).
        @param top_k Maximum number of source chunks returned.
        @param search_filter Optional filter the returned chunks must match.
        @return The search result (empty when no entity is linked).
        """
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
        """!
        @brief Breadth-first expansion from the seed entities over incoming and outgoing edges.
        @details Co-occurrence edges are only used on the first hop and are never followed further.
        @param graph The knowledge graph.
        @param seeds Linked entity node ids.
        @param max_hops Maximum hop distance.
        @return Facts for every visited edge, weighted by hop.
        """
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
        """!
        @brief Facts along the shortest paths between pairs of seed entities (at most 6 pairs).
        @details Bridging facts get 1.5x weight, ``on_path`` set and the id of their path; the paths themselves
        are appended to ``result.paths``.
        @param graph The knowledge graph.
        @param seeds Linked entity node ids.
        @param result Search result whose ``paths`` list is extended.
        @param cutoff Maximum path length in hops.
        @return The path facts.
        """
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
        """!
        @brief Turn an edge into a scored fact.
        @details weight = strength * (1 + 0.2 * min(support, 5)) / hop, where strength is 1.0 for explicit
        relations and CO_OCCURRENCE_WEIGHT for co-occurrence, and support is the number of supporting mentions.
        @param graph The knowledge graph (for node labels).
        @param u Source node id.
        @param v Target node id.
        @param data Edge attributes.
        @param hop Hop distance from the seed entities.
        @return The fact with its evidence chunk ids and first evidence sentence.
        """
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
        """!
        @brief Score chunks by the weight of the facts they support, plus 0.3 for each seed entity they mention.
        @param graph The knowledge graph.
        @param seeds Linked entity node ids.
        @param facts The kept facts.
        @return Score per chunk id.
        """
        scores: dict[str, float] = {}
        for fact in facts:
            for chunk_id in fact.chunk_ids:
                scores[chunk_id] = scores.get(chunk_id, 0.0) + fact.weight
        for seed in seeds:
            for chunk_id in graph.nodes[seed].get("chunks", {}):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 0.3
        return scores


def _shortest_paths(graph: nx.Graph, a: str, b: str, cutoff: int, limit: int = 3) -> list[list[str]]:
    """!
    @brief Up to ``limit`` equally short paths (e.g. both a lineage chain and a KPI-containment chain).
    @param graph Graph (or view) to search.
    @param a Start node.
    @param b End node.
    @param cutoff Maximum path length in hops.
    @param limit Maximum number of paths.
    @return The paths as node lists; empty when there is no path within the cutoff.
    """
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
    """!
    @brief Keep the highest-weight fact per (source, relation, target), merging path flags and path ids.
    @param facts Facts that may contain duplicates.
    @return One fact per triple.
    """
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
