"""Citation knowledge graph construction and persistence.

M2-T02: Builds a NetworkX directed graph from parsed citation data.
"""

import json
import logging
from pathlib import Path

import networkx as nx
from pydantic import BaseModel, ConfigDict

from src.ingestion.seeder import SeedManifest

logger = logging.getLogger(__name__)


class GraphStats(BaseModel):
    """Statistics about the citation graph."""

    model_config = ConfigDict(strict=True)

    total_nodes: int
    total_edges: int
    directed_citation_edges: int
    co_citation_edges: int
    internal_resolution_rate: float
    mean_out_degree: float
    max_hop_distance_from_seeds: int


class CitationGraph:
    """Wrapper around NetworkX DiGraph for citation relationships."""

    def __init__(self, graph: nx.DiGraph | None = None) -> None:
        self._graph = graph or nx.DiGraph()

    @property
    def graph(self) -> nx.DiGraph:
        return self._graph

    def add_paper(self, arxiv_id: str, **attrs: str | int | float | list) -> None:  # noqa: ANN401
        """Add a paper node with optional attributes."""
        self._graph.add_node(arxiv_id, **attrs)

    def add_citation(self, source_id: str, target_id: str) -> None:
        """Add a directed citation edge: source cites target."""
        self._graph.add_edge(source_id, target_id, relationship="cites")

    def add_co_citation(self, paper_a: str, paper_b: str) -> None:
        """Add an undirected co-citation edge."""
        self._graph.add_edge(paper_a, paper_b, relationship="co_cited")
        self._graph.add_edge(paper_b, paper_a, relationship="co_cited")

    def add_evaluates_edge(self, paper_a: str, paper_b: str) -> None:
        """Add an evaluates edge between papers sharing benchmark claims."""
        self._graph.add_edge(paper_a, paper_b, relationship="evaluates")

    def get_paper(self, arxiv_id: str) -> dict:  # noqa: ANN401
        """Get node attributes for a paper."""
        if arxiv_id in self._graph.nodes:
            return dict(self._graph.nodes[arxiv_id])
        return {}

    def get_neighbors(
        self,
        arxiv_id: str,
        max_hops: int = 2,
        max_papers: int = 20,
    ) -> list[tuple[str, int]]:
        """BFS traversal returning (arxiv_id, hop_depth) pairs."""
        if arxiv_id not in self._graph:
            return []

        visited: set[str] = {arxiv_id}
        result: list[tuple[str, int]] = []
        frontier = [arxiv_id]

        for hop in range(1, max_hops + 1):
            next_frontier: list[str] = []
            for node in frontier:
                for neighbor in self._graph.neighbors(node):
                    if neighbor not in visited and len(result) < max_papers:
                        visited.add(neighbor)
                        result.append((neighbor, hop))
                        next_frontier.append(neighbor)
            frontier = next_frontier
            if not frontier:
                break

        return result

    def save(self, path: Path) -> None:
        """Save graph to JSON in node-link format."""
        data = nx.node_link_data(self._graph)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        logger.info("Saved citation graph to %s (%d nodes, %d edges)",
                     path, self._graph.number_of_nodes(), self._graph.number_of_edges())

    @classmethod
    def load(cls, path: Path) -> "CitationGraph":
        """Load graph from JSON node-link format."""
        data = json.loads(path.read_text(encoding="utf-8"))
        graph = nx.node_link_graph(data)
        logger.info("Loaded citation graph from %s (%d nodes, %d edges)",
                     path, graph.number_of_nodes(), graph.number_of_edges())
        return cls(graph)

    def compute_stats(self, seed_ids: list[str] | None = None) -> GraphStats:
        """Compute graph statistics."""
        g = self._graph
        citation_edges = sum(
            1 for _, _, d in g.edges(data=True) if d.get("relationship") == "cites"
        )
        co_citation_edges = sum(
            1 for _, _, d in g.edges(data=True) if d.get("relationship") == "co_cited"
        ) // 2  # each co-citation is stored as 2 directed edges

        out_degrees = [g.out_degree(n) for n in g.nodes]
        mean_out = sum(out_degrees) / len(out_degrees) if out_degrees else 0.0

        max_hop = 0
        if seed_ids:
            for seed in seed_ids:
                if seed in g:
                    lengths = nx.single_source_shortest_path_length(g, seed)
                    max_hop = max(max_hop, max(lengths.values(), default=0))

        return GraphStats(
            total_nodes=g.number_of_nodes(),
            total_edges=g.number_of_edges(),
            directed_citation_edges=citation_edges,
            co_citation_edges=co_citation_edges,
            internal_resolution_rate=0.0,  # set by caller
            mean_out_degree=round(mean_out, 2),
            max_hop_distance_from_seeds=max_hop,
        )


def build_citation_graph(
    chunks_dir: Path,
    seed_manifest: SeedManifest,
) -> CitationGraph:
    """Build a citation graph from parsed chunk files and seed manifest.

    For each paper, reads its chunk file, finds CitationEntry data,
    resolves cite_keys to arXiv IDs using the manifest, and adds edges.
    """
    graph = CitationGraph()
    manifest_lookup = {e.arxiv_id: e for e in seed_manifest.papers}

    # Add all papers as nodes
    for entry in seed_manifest.papers:
        graph.add_paper(
            entry.arxiv_id,
            title=entry.title,
            year=entry.year or 0,
            hop_depth=entry.hop_depth,
        )

    total_citations = 0
    resolved_citations = 0
    unresolved: list[dict[str, str]] = []

    # Process each paper's chunks for citation data
    for entry in seed_manifest.papers:
        chunk_path = chunks_dir / f"{entry.arxiv_id}.json"
        if not chunk_path.exists():
            continue

        try:
            chunks_data = json.loads(chunk_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to read chunks for %s: %s", entry.arxiv_id, exc)
            continue

        # Extract cite_keys from chunk metadata or text
        cited_keys: set[str] = set()
        for chunk in chunks_data:
            metadata = chunk.get("metadata", {})
            if "cite_keys" in metadata:
                cited_keys.update(metadata["cite_keys"])

        # Also try to find citations from the original parse
        # Look for cite keys that match arxiv IDs in the manifest
        for cited_key in cited_keys:
            total_citations += 1
            # Try direct arxiv ID match
            if cited_key in manifest_lookup:
                graph.add_citation(entry.arxiv_id, cited_key)
                resolved_citations += 1
            else:
                unresolved.append({
                    "source": entry.arxiv_id,
                    "cite_key": cited_key,
                })

    # Add co-citation edges
    for node_a in graph.graph.nodes:
        for node_b in graph.graph.nodes:
            if node_a >= node_b:
                continue
            # Common cited papers
            cited_by_a = set(graph.graph.successors(node_a))
            cited_by_b = set(graph.graph.successors(node_b))
            common = cited_by_a & cited_by_b
            if len(common) >= 3:
                graph.add_co_citation(node_a, node_b)

    # Save unresolved citations
    unresolved_path = chunks_dir.parent / "unresolved_citations.json"
    unresolved_path.write_text(
        json.dumps(unresolved, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    internal_rate = resolved_citations / total_citations if total_citations > 0 else 0.0
    logger.info(
        "Citation graph built: %d nodes, %d edges, internal resolution rate: %.2f",
        graph.graph.number_of_nodes(),
        graph.graph.number_of_edges(),
        internal_rate,
    )

    return graph
