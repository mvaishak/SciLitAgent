"""Tests for graph traversal agent (M2-T07)."""

from unittest.mock import MagicMock

from src.chunking.chunker import Chunk
from src.graph.citation_graph import CitationGraph
from src.graph.graph_traversal_agent import GraphTraversalAgent
from src.retrieval.vector_retrieval_agent import PipelineState
from src.retrieval.vector_store import ScoredChunk, VectorStore


def _build_fixture_graph() -> CitationGraph:
    """10-node graph with known structure."""
    g = CitationGraph()
    for i in range(10):
        g.add_paper(f"paper_{i}", title=f"Paper {i}")
    # paper_0 → paper_1, paper_2
    g.add_citation("paper_0", "paper_1")
    g.add_citation("paper_0", "paper_2")
    # paper_1 → paper_3, paper_4
    g.add_citation("paper_1", "paper_3")
    g.add_citation("paper_1", "paper_4")
    # paper_2 → paper_5
    g.add_citation("paper_2", "paper_5")
    return g


def _mock_vector_store() -> MagicMock:
    store = MagicMock(spec=VectorStore)
    chunk = Chunk(
        chunk_id="mock_chunk", arxiv_id="paper_1",
        chunk_type="prose", text="mock text", latex_source=None,
        section_heading="Test", char_offset=0, metadata={},
    )
    store.search.return_value = [ScoredChunk(chunk=chunk, score=0.8)]
    return store


class TestGraphTraversalAgent:
    def test_returns_graph_paths(self) -> None:
        graph = _build_fixture_graph()
        store = _mock_vector_store()
        agent = GraphTraversalAgent(graph, store, max_hops=2)

        state = PipelineState(
            query="test",
            seed_paper_ids=["paper_0", "paper_1"],
        )
        result = agent(state)

        assert len(result.graph_paths) >= 2

    def test_tracks_hop_depth(self) -> None:
        graph = _build_fixture_graph()
        store = _mock_vector_store()
        agent = GraphTraversalAgent(graph, store, max_hops=2)

        state = PipelineState(query="test", seed_paper_ids=["paper_0"])
        result = agent(state)

        # Should have paths at different hop depths
        depths = {p["hop_depth"] for p in result.graph_paths}
        assert 1 in depths

    def test_deduplicates_chunks(self) -> None:
        graph = _build_fixture_graph()
        store = _mock_vector_store()
        agent = GraphTraversalAgent(graph, store, max_hops=1)

        # Pre-populate with an existing chunk
        existing = ScoredChunk(
            chunk=Chunk(
                chunk_id="mock_chunk", arxiv_id="paper_1",
                chunk_type="prose", text="existing", latex_source=None,
                section_heading="T", char_offset=0, metadata={},
            ),
            score=0.9,
        )
        state = PipelineState(
            query="test",
            seed_paper_ids=["paper_0"],
            retrieved_chunks=[existing],
        )
        result = agent(state)

        # No duplicate chunk_ids
        ids = [sc.chunk.chunk_id for sc in result.retrieved_chunks]
        assert len(ids) == len(set(ids))

    def test_empty_seeds_returns_unchanged(self) -> None:
        graph = _build_fixture_graph()
        store = _mock_vector_store()
        agent = GraphTraversalAgent(graph, store)

        state = PipelineState(query="test", seed_paper_ids=[])
        result = agent(state)

        assert result.graph_paths == []
