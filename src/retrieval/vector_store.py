"""Qdrant vector store client for chunk storage and retrieval.

M2-T01: Typed client wrapping Qdrant with OpenAI text-embedding-3-small.
"""

import logging
import os

from pydantic import BaseModel, ConfigDict
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from src.chunking.chunker import Chunk

logger = logging.getLogger(__name__)

_COLLECTION_NAME = "sci_lit_chunks"
_EMBEDDING_MODEL = "text-embedding-3-small"
_EMBEDDING_DIM = 1536
_EMBED_BATCH_SIZE = 100


class ScoredChunk(BaseModel):
    """A chunk with its similarity score from vector search."""

    model_config = ConfigDict(strict=True, arbitrary_types_allowed=True)

    chunk: Chunk
    score: float


class VectorStore:
    """Typed client wrapping Qdrant for chunk storage and similarity search."""

    def __init__(
        self,
        qdrant_client: QdrantClient | None = None,
        openai_client: "openai.OpenAI | None" = None,  # type: ignore[name-defined]  # noqa: F821
    ) -> None:
        if qdrant_client is None:
            host = os.environ.get("QDRANT_HOST", "localhost")
            port = int(os.environ.get("QDRANT_PORT", "6333"))
            self._client = QdrantClient(host=host, port=port)
        else:
            self._client = qdrant_client

        if openai_client is None:
            import openai
            self._openai = openai.OpenAI()
        else:
            self._openai = openai_client

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Create the collection if it doesn't exist."""
        collections = [c.name for c in self._client.get_collections().collections]
        if _COLLECTION_NAME not in collections:
            self._client.create_collection(
                collection_name=_COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=_EMBEDDING_DIM,
                    distance=Distance.COSINE,
                ),
            )
            logger.info("Created Qdrant collection: %s", _COLLECTION_NAME)

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts using OpenAI text-embedding-3-small."""
        all_embeddings: list[list[float]] = []

        for i in range(0, len(texts), _EMBED_BATCH_SIZE):
            batch = texts[i : i + _EMBED_BATCH_SIZE]
            response = self._openai.embeddings.create(
                model=_EMBEDDING_MODEL,
                input=batch,
            )
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)

            total_tokens = response.usage.total_tokens if response.usage else 0
            logger.info(
                "Embedded batch %d-%d: %d tokens",
                i,
                i + len(batch),
                total_tokens,
            )

        return all_embeddings

    def upsert_chunks(self, chunks: list[Chunk]) -> int:
        """Embed and upsert chunks into Qdrant. Returns count upserted."""
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        embeddings = self._embed_texts(texts)

        points = []
        for chunk, embedding in zip(chunks, embeddings):
            payload = {
                "chunk_id": chunk.chunk_id,
                "arxiv_id": chunk.arxiv_id,
                "chunk_type": chunk.chunk_type,
                "text": chunk.text,
                "latex_source": chunk.latex_source,
                "section_heading": chunk.section_heading,
                "char_offset": chunk.char_offset,
                "annotation": chunk.annotation,
            }
            points.append(PointStruct(
                id=hash(chunk.chunk_id) & 0x7FFFFFFFFFFFFFFF,  # positive int64
                vector=embedding,
                payload=payload,
            ))

        self._client.upsert(
            collection_name=_COLLECTION_NAME,
            points=points,
        )

        logger.info("Upserted %d chunks to Qdrant", len(points))
        return len(points)

    def search(
        self,
        query: str,
        top_k: int = 20,
        chunk_type_filter: list[str] | None = None,
        arxiv_id_filter: str | None = None,
    ) -> list[ScoredChunk]:
        """Search for chunks similar to the query.

        Args:
            query: The search query text.
            top_k: Number of results to return.
            chunk_type_filter: If provided, only return chunks of these types.
            arxiv_id_filter: If provided, restrict results to this single paper.

        Returns:
            List of ScoredChunk objects ordered by similarity.
        """
        query_embedding = self._embed_texts([query])[0]

        must_conditions = []
        if chunk_type_filter:
            must_conditions.append(
                FieldCondition(key="chunk_type", match=MatchAny(any=chunk_type_filter))
            )
        if arxiv_id_filter:
            must_conditions.append(
                FieldCondition(key="arxiv_id", match=MatchValue(value=arxiv_id_filter))
            )
        search_filter = Filter(must=must_conditions) if must_conditions else None

        results = self._client.query_points(
            collection_name=_COLLECTION_NAME,
            query=query_embedding,
            query_filter=search_filter,
            limit=top_k,
        )

        scored_chunks: list[ScoredChunk] = []
        for point in results.points:
            payload = point.payload or {}
            chunk = Chunk(
                chunk_id=payload.get("chunk_id", ""),
                arxiv_id=payload.get("arxiv_id", ""),
                chunk_type=payload.get("chunk_type", "prose"),
                text=payload.get("text", ""),
                latex_source=payload.get("latex_source"),
                section_heading=payload.get("section_heading", ""),
                char_offset=payload.get("char_offset", 0),
                metadata={},
                annotation=payload.get("annotation"),
            )
            scored_chunks.append(ScoredChunk(
                chunk=chunk,
                score=point.score,
            ))

        return scored_chunks

    def delete_collection(self) -> None:
        """Delete the collection. Used for cleanup in tests."""
        self._client.delete_collection(collection_name=_COLLECTION_NAME)
        logger.info("Deleted Qdrant collection: %s", _COLLECTION_NAME)
