"""Eval Row 2: Citation graph is dense enough for multi-hop.

Gate: M2. If the graph is too sparse, expand the seed set before building retrieval.

Asserts: internal resolution ≥45%, mean reachable at hop 2 ≥8,
no connected component <5 papers.
"""

import pytest

# Will be implemented in src/graph/
# from src.graph.citation_graph import load_citation_graph


class TestGraphDensity:
    """Eval row 2: verify citation graph density supports multi-hop traversal."""

    GRAPH_PATH = "data/citation_graph.json"  # Updated after M1 ingestion

    @pytest.fixture
    def graph(self):
        """Load the citation graph. Skip if not yet built."""
        try:
            import networkx as nx
            import json
            from pathlib import Path

            path = Path(self.GRAPH_PATH)
            if not path.exists():
                pytest.skip("Citation graph not yet built — run after M2")

            with open(path) as f:
                data = json.load(f)
            G = nx.node_link_graph(data)
            return G
        except ImportError:
            pytest.skip("networkx not installed")

    def test_internal_resolution_rate(self, graph):
        """Internal citation resolution rate ≥45%.

        Resolution rate = edges where both source and target are in the graph /
                          total citation edges recorded (including unresolved).
        """
        total_citations = graph.graph.get("total_citation_count", 0)
        if total_citations == 0:
            pytest.skip("Graph metadata missing total_citation_count")

        resolved = graph.number_of_edges()
        resolution_rate = resolved / total_citations

        assert resolution_rate >= 0.45, (
            f"Internal resolution rate {resolution_rate:.2%} is below 45% threshold. "
            f"({resolved} resolved / {total_citations} total). "
            f"Consider expanding seed set or adding another hop."
        )

    def test_mean_reachable_at_hop_2(self, graph):
        """Mean reachable nodes at hop 2 from any paper ≥8."""
        import networkx as nx

        reachable_counts = []
        for node in graph.nodes():
            reachable = set()
            # Hop 1
            hop1 = set(graph.successors(node)) | set(graph.predecessors(node))
            reachable.update(hop1)
            # Hop 2
            for h1 in hop1:
                hop2 = set(graph.successors(h1)) | set(graph.predecessors(h1))
                reachable.update(hop2)
            reachable.discard(node)
            reachable_counts.append(len(reachable))

        mean_reachable = sum(reachable_counts) / len(reachable_counts) if reachable_counts else 0

        assert mean_reachable >= 8, (
            f"Mean reachable nodes at hop 2 is {mean_reachable:.1f}, below threshold of 8. "
            f"Graph is too sparse for meaningful multi-hop traversal."
        )

    def test_no_tiny_components(self, graph):
        """No connected component contains fewer than 5 papers."""
        import networkx as nx

        undirected = graph.to_undirected()
        components = list(nx.connected_components(undirected))
        tiny = [c for c in components if len(c) < 5]

        assert len(tiny) == 0, (
            f"Found {len(tiny)} components with <5 papers: "
            f"{[len(c) for c in tiny]}. "
            f"These isolated clusters won't support traversal."
        )

    def test_graph_has_minimum_nodes(self, graph):
        """Graph contains at least 100 papers (lower bound of 200-400 target)."""
        node_count = graph.number_of_nodes()
        assert node_count >= 100, (
            f"Graph has only {node_count} nodes. "
            f"Target is 200-400 papers."
        )
