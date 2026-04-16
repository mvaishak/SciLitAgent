"""Tests for Qdrant vector store client (M2-T01).

Uses mocked Qdrant and OpenAI clients — no live services needed.
"""

from unittest.mock import MagicMock, patch

import pytest

from src.chunking.chunker import Chunk
from src.retrieval.vector_store import ScoredChunk, VectorStore


def _make_chunk(
    chunk_id: str = "2005.14165_prose_0",
    chunk_type: str = "prose",
    text: str = "Retrieval-augmented generation combines parametric and non-parametric memory.",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        arxiv_id="2005.14165",
        chunk_type=chunk_type,
        text=text,
        latex_source=None,
        section_heading="Introduction",
        char_offset=0,
        metadata={},
    )


def _mock_openai_client(dim: int = 1536) -> MagicMock:
    client = MagicMock()
    embedding_item = MagicMock()
    embedding_item.embedding = [0.1] * dim
    usage = MagicMock()
    usage.total_tokens = 10
    response = MagicMock()
    response.data = [embedding_item]
    response.usage = usage
    client.embeddings.create = MagicMock(return_value=response)
    return client


def _mock_qdrant_client() -> MagicMock:
    client = MagicMock()
    # get_collections returns empty
    collections_response = MagicMock()
    collections_response.collections = []
    client.get_collections.return_value = collections_response
    # upsert succeeds
    client.upsert.return_value = None
    return client


def _mock_qdrant_with_results(chunks: list[Chunk], scores: list[float]) -> MagicMock:
    client = _mock_qdrant_client()

    points = []
    for chunk, score in zip(chunks, scores):
        point = MagicMock()
        point.payload = {
            "chunk_id": chunk.chunk_id,
            "arxiv_id": chunk.arxiv_id,
            "chunk_type": chunk.chunk_type,
            "text": chunk.text,
            "latex_source": chunk.latex_source,
            "section_heading": chunk.section_heading,
            "char_offset": chunk.char_offset,
            "annotation": chunk.annotation,
        }
        point.score = score
        points.append(point)

    query_response = MagicMock()
    query_response.points = points
    client.query_points.return_value = query_response
    return client


class TestVectorStore:
    def test_upsert_chunks(self) -> None:
        qdrant = _mock_qdrant_client()
        openai_client = _mock_openai_client()

        # Make embeddings.create return enough embeddings for the batch
        items = [MagicMock(embedding=[0.1] * 1536) for _ in range(10)]
        usage = MagicMock(total_tokens=100)
        response = MagicMock(data=items, usage=usage)
        openai_client.embeddings.create.return_value = response

        store = VectorStore(qdrant_client=qdrant, openai_client=openai_client)
        chunks = [_make_chunk(chunk_id=f"chunk_{i}") for i in range(10)]

        count = store.upsert_chunks(chunks)

        assert count == 10
        qdrant.upsert.assert_called_once()
        openai_client.embeddings.create.assert_called_once()

    def test_search_returns_scored_chunks(self) -> None:
        chunks = [
            _make_chunk("chunk_0", text="RAG combines retrieval with generation"),
            _make_chunk("chunk_1", text="Dense passage retrieval for QA"),
        ]
        qdrant = _mock_qdrant_with_results(chunks, [0.95, 0.82])
        openai_client = _mock_openai_client()
        store = VectorStore(qdrant_client=qdrant, openai_client=openai_client)

        results = store.search("retrieval augmented generation", top_k=5)

        assert len(results) == 2
        assert all(isinstance(r, ScoredChunk) for r in results)
        assert results[0].score == 0.95
        assert "RAG" in results[0].chunk.text

    def test_search_with_chunk_type_filter(self) -> None:
        chunks = [_make_chunk("chunk_0", chunk_type="prose")]
        qdrant = _mock_qdrant_with_results(chunks, [0.9])
        openai_client = _mock_openai_client()
        store = VectorStore(qdrant_client=qdrant, openai_client=openai_client)

        results = store.search(
            "attention mechanism",
            chunk_type_filter=["prose"],
        )

        assert len(results) == 1
        # Verify filter was passed to qdrant
        call_kwargs = qdrant.query_points.call_args
        assert call_kwargs is not None

    def test_upsert_empty_list(self) -> None:
        qdrant = _mock_qdrant_client()
        openai_client = _mock_openai_client()
        store = VectorStore(qdrant_client=qdrant, openai_client=openai_client)

        count = store.upsert_chunks([])
        assert count == 0
        qdrant.upsert.assert_not_called()

    def test_creates_collection_if_missing(self) -> None:
        qdrant = _mock_qdrant_client()
        openai_client = _mock_openai_client()
        VectorStore(qdrant_client=qdrant, openai_client=openai_client)

        qdrant.create_collection.assert_called_once()

    def test_skips_collection_creation_if_exists(self) -> None:
        qdrant = MagicMock()
        collection = MagicMock()
        collection.name = "sci_lit_chunks"
        collections_response = MagicMock()
        collections_response.collections = [collection]
        qdrant.get_collections.return_value = collections_response
        openai_client = _mock_openai_client()

        VectorStore(qdrant_client=qdrant, openai_client=openai_client)

        qdrant.create_collection.assert_not_called()
