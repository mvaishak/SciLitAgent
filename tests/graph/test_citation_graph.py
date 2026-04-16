"""Tests for citation knowledge graph construction (M2-T02)."""

from pathlib import Path

import pytest

from src.graph.citation_graph import CitationGraph, GraphStats


class TestCitationGraph:
    def test_add_paper_and_citation(self) -> None:
        g = CitationGraph()
        g.add_paper("A", title="Paper A")
        g.add_paper("B", title="Paper B")
        g.add_citation("A", "B")

        assert g.graph.number_of_nodes() == 2
        assert g.graph.number_of_edges() == 1
        assert g.graph.has_edge("A", "B")

    def test_get_paper_attributes(self) -> None:
        g = CitationGraph()
        g.add_paper("A", title="Paper A", year=2020)
        attrs = g.get_paper("A")
        assert attrs["title"] == "Paper A"
        assert attrs["year"] == 2020

    def test_get_paper_missing(self) -> None:
        g = CitationGraph()
        assert g.get_paper("missing") == {}

    def test_bfs_neighbors(self) -> None:
        g = CitationGraph()
        for pid in ["A", "B", "C", "D", "E"]:
            g.add_paper(pid)
        g.add_citation("A", "B")
        g.add_citation("B", "C")
        g.add_citation("C", "D")
        g.add_citation("A", "E")

        neighbors = g.get_neighbors("A", max_hops=2)
        neighbor_ids = [n[0] for n in neighbors]
        assert "B" in neighbor_ids
        assert "E" in neighbor_ids
        assert "C" in neighbor_ids  # 2 hops via A→B→C

    def test_bfs_respects_max_hops(self) -> None:
        g = CitationGraph()
        for pid in ["A", "B", "C", "D"]:
            g.add_paper(pid)
        g.add_citation("A", "B")
        g.add_citation("B", "C")
        g.add_citation("C", "D")

        neighbors = g.get_neighbors("A", max_hops=1)
        neighbor_ids = [n[0] for n in neighbors]
        assert "B" in neighbor_ids
        assert "C" not in neighbor_ids

    def test_bfs_respects_max_papers(self) -> None:
        g = CitationGraph()
        g.add_paper("A")
        for i in range(10):
            g.add_paper(f"B{i}")
            g.add_citation("A", f"B{i}")

        neighbors = g.get_neighbors("A", max_hops=1, max_papers=5)
        assert len(neighbors) == 5

    def test_co_citation_edges(self) -> None:
        g = CitationGraph()
        for pid in ["A", "B", "C1", "C2", "C3"]:
            g.add_paper(pid)
        # A and B both cite C1, C2, C3
        for c in ["C1", "C2", "C3"]:
            g.add_citation("A", c)
            g.add_citation("B", c)

        g.add_co_citation("A", "B")
        assert g.graph.has_edge("A", "B")
        assert g.graph.has_edge("B", "A")
        edge_data = g.graph.edges["A", "B"]
        assert edge_data["relationship"] == "co_cited"

    def test_save_load_roundtrip(self, tmp_path: Path) -> None:
        g = CitationGraph()
        for pid in ["A", "B", "C", "D", "E"]:
            g.add_paper(pid, title=f"Paper {pid}")
        g.add_citation("A", "B")
        g.add_citation("A", "C")
        g.add_citation("B", "D")
        g.add_citation("C", "E")
        g.add_citation("D", "E")

        path = tmp_path / "test_graph.json"
        g.save(path)

        loaded = CitationGraph.load(path)
        assert loaded.graph.number_of_nodes() == g.graph.number_of_nodes()
        assert loaded.graph.number_of_edges() == g.graph.number_of_edges()
        assert loaded.graph.has_edge("A", "B")

    def test_compute_stats(self) -> None:
        g = CitationGraph()
        for pid in ["A", "B", "C"]:
            g.add_paper(pid)
        g.add_citation("A", "B")
        g.add_citation("B", "C")

        stats = g.compute_stats(seed_ids=["A"])
        assert isinstance(stats, GraphStats)
        assert stats.total_nodes == 3
        assert stats.directed_citation_edges == 2
        assert stats.internal_resolution_rate == 0.0  # set by caller
        assert stats.mean_out_degree > 0

    def test_evaluates_edge(self) -> None:
        g = CitationGraph()
        g.add_paper("A")
        g.add_paper("B")
        g.add_evaluates_edge("A", "B")
        assert g.graph.has_edge("A", "B")
        assert g.graph.edges["A", "B"]["relationship"] == "evaluates"
