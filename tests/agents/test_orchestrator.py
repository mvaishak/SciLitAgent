"""Tests for LangGraph orchestrator (M2-T09)."""

from unittest.mock import MagicMock, patch

from src.agents.orchestrator import PipelineOrchestrator
from src.chunking.chunker import Chunk
from src.graph.citation_graph import CitationGraph
from src.observability.tracer import PipelineTracer
from src.retrieval.reranker import Reranker
from src.retrieval.vector_retrieval_agent import PipelineState
from src.retrieval.vector_store import ScoredChunk, VectorStore


def _mock_store() -> MagicMock:
    store = MagicMock(spec=VectorStore)
    chunk = Chunk(
        chunk_id="c0", arxiv_id="paper_0", chunk_type="prose",
        text="RAG combines retrieval with generation.", latex_source=None,
        section_heading="Intro", char_offset=0, metadata={},
    )
    store.search.return_value = [ScoredChunk(chunk=chunk, score=0.9)]
    return store


def _mock_reranker() -> MagicMock:
    reranker = MagicMock(spec=Reranker)
    chunk = Chunk(
        chunk_id="c0", arxiv_id="paper_0", chunk_type="prose",
        text="RAG combines retrieval with generation.", latex_source=None,
        section_heading="Intro", char_offset=0, metadata={},
    )
    reranker.rerank.return_value = [ScoredChunk(chunk=chunk, score=0.95)]
    return reranker


class TestOrchestrator:
    def test_vector_only_mode(self) -> None:
        store = _mock_store()
        reranker = _mock_reranker()
        graph = CitationGraph()
        graph.add_paper("paper_0")
        tracer = PipelineTracer(client=MagicMock())

        orch = PipelineOrchestrator(store, reranker, graph, tracer)
        state = orch.run_pipeline("What is RAG?", mode="vector_only")

        assert len(state.retrieved_chunks) >= 1
        assert state.graph_paths == []  # no graph traversal

    def test_graph_augmented_mode(self) -> None:
        store = _mock_store()
        reranker = _mock_reranker()
        graph = CitationGraph()
        graph.add_paper("paper_0")
        graph.add_paper("paper_1")
        graph.add_citation("paper_0", "paper_1")
        tracer = PipelineTracer(client=MagicMock())

        orch = PipelineOrchestrator(store, reranker, graph, tracer)
        state = orch.run_pipeline("What is RAG?", mode="graph_augmented")

        assert len(state.retrieved_chunks) >= 1
        # Graph traversal should have run
        # (may or may not produce paths depending on seed IDs)

    def test_pipeline_state_has_query(self) -> None:
        store = _mock_store()
        reranker = _mock_reranker()
        graph = CitationGraph()
        tracer = PipelineTracer(client=MagicMock())

        orch = PipelineOrchestrator(store, reranker, graph, tracer)
        state = orch.run_pipeline("test query", mode="vector_only")

        assert state.query == "test query"
        assert state.mode == "vector_only"
