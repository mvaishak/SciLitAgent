"""Tests for vector retrieval agent (M2-T06)."""

from unittest.mock import MagicMock

from src.chunking.chunker import Chunk
from src.retrieval.reranker import Reranker
from src.retrieval.vector_retrieval_agent import PipelineState, VectorRetrievalAgent
from src.retrieval.vector_store import ScoredChunk, VectorStore


def _make_scored_chunks(n: int = 5) -> list[ScoredChunk]:
    chunks = []
    for i in range(n):
        chunk = Chunk(
            chunk_id=f"chunk_{i}", arxiv_id=f"paper_{i % 3}",
            chunk_type="prose", text=f"text {i}", latex_source=None,
            section_heading="Test", char_offset=i * 100, metadata={},
        )
        chunks.append(ScoredChunk(chunk=chunk, score=0.9 - i * 0.1))
    return chunks


class TestVectorRetrievalAgent:
    def test_produces_scored_chunks_and_seed_ids(self) -> None:
        scored = _make_scored_chunks(10)
        reranked = scored[:5]

        store = MagicMock(spec=VectorStore)
        store.search.return_value = scored

        reranker = MagicMock(spec=Reranker)
        reranker.rerank.return_value = reranked

        agent = VectorRetrievalAgent(store, reranker)
        state = PipelineState(query="What is RAG?")

        result = agent(state)

        assert len(result.retrieved_chunks) == 5
        assert len(result.seed_paper_ids) >= 1
        store.search.assert_called_once()
        reranker.rerank.assert_called_once()

    def test_seed_paper_ids_deduped(self) -> None:
        # All chunks from same paper
        chunks = []
        for i in range(5):
            chunk = Chunk(
                chunk_id=f"c_{i}", arxiv_id="same_paper",
                chunk_type="prose", text=f"t {i}", latex_source=None,
                section_heading="T", char_offset=0, metadata={},
            )
            chunks.append(ScoredChunk(chunk=chunk, score=0.9))

        store = MagicMock(spec=VectorStore)
        store.search.return_value = chunks
        reranker = MagicMock(spec=Reranker)
        reranker.rerank.return_value = chunks

        agent = VectorRetrievalAgent(store, reranker)
        state = PipelineState(query="test")
        result = agent(state)

        assert result.seed_paper_ids == ["same_paper"]
