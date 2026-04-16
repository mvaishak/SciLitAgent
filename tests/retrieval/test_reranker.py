"""Tests for Cohere reranker integration (M2-T05)."""

from unittest.mock import MagicMock

from src.chunking.chunker import Chunk
from src.retrieval.reranker import Reranker
from src.retrieval.vector_store import ScoredChunk


def _make_scored_chunk(chunk_id: str, text: str, score: float) -> ScoredChunk:
    chunk = Chunk(
        chunk_id=chunk_id, arxiv_id="test", chunk_type="prose",
        text=text, latex_source=None, section_heading="Test",
        char_offset=0, metadata={},
    )
    return ScoredChunk(chunk=chunk, score=score)


def _mock_cohere_client(reranked_indices: list[int], scores: list[float]) -> MagicMock:
    client = MagicMock()
    results = []
    for idx, score in zip(reranked_indices, scores):
        r = MagicMock()
        r.index = idx
        r.relevance_score = score
        results.append(r)
    response = MagicMock()
    response.results = results
    client.rerank.return_value = response
    return client


class TestReranker:
    def test_reranks_candidates(self) -> None:
        candidates = [
            _make_scored_chunk("c0", "RAG paper", 0.8),
            _make_scored_chunk("c1", "Dense retrieval", 0.7),
            _make_scored_chunk("c2", "Citation graphs", 0.6),
        ]
        client = _mock_cohere_client([2, 0, 1], [0.95, 0.85, 0.75])
        reranker = Reranker(client=client)

        results = reranker.rerank("citation graph retrieval", candidates, top_n=3)
        assert len(results) == 3
        assert results[0].score == 0.95

    def test_returns_top_n(self) -> None:
        candidates = [
            _make_scored_chunk(f"c{i}", f"text {i}", 0.5 + i * 0.1)
            for i in range(10)
        ]
        client = _mock_cohere_client([0, 1, 2, 3, 4], [0.9, 0.8, 0.7, 0.6, 0.5])
        reranker = Reranker(client=client)

        results = reranker.rerank("query", candidates, top_n=5)
        assert len(results) == 5

    def test_fallback_on_api_error(self) -> None:
        candidates = [
            _make_scored_chunk("c0", "text 0", 0.9),
            _make_scored_chunk("c1", "text 1", 0.8),
        ]
        client = MagicMock()
        client.rerank.side_effect = Exception("API error")
        reranker = Reranker(client=client)

        results = reranker.rerank("query", candidates, top_n=2)
        assert len(results) == 2
        # Should return original order
        assert results[0].chunk.chunk_id == "c0"

    def test_empty_candidates(self) -> None:
        client = MagicMock()
        reranker = Reranker(client=client)
        results = reranker.rerank("query", [], top_n=5)
        assert results == []
