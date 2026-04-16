"""Cohere reranker integration.

M2-T05: Wraps Cohere rerank API with fallback to original order.
"""

import logging
import os

from src.retrieval.vector_store import ScoredChunk

logger = logging.getLogger(__name__)

_MODEL = "rerank-english-v3.0"


class Reranker:
    """Cohere-based reranker for retrieved chunks."""

    def __init__(self, client: "cohere.Client | None" = None) -> None:  # type: ignore[name-defined]  # noqa: F821
        if client is None:
            import cohere
            api_key = os.environ.get("COHERE_API_KEY", "")
            self._client = cohere.Client(api_key=api_key)
        else:
            self._client = client

    def rerank(
        self,
        query: str,
        candidates: list[ScoredChunk],
        top_n: int = 5,
    ) -> list[ScoredChunk]:
        """Rerank candidates using Cohere and return top_n.

        Falls back to original Qdrant score order if Cohere API fails.
        """
        if not candidates:
            return []

        try:
            documents = [c.chunk.text for c in candidates]
            response = self._client.rerank(
                model=_MODEL,
                query=query,
                documents=documents,
                top_n=min(top_n, len(candidates)),
            )

            reranked: list[ScoredChunk] = []
            for result in response.results:
                original = candidates[result.index]
                reranked.append(ScoredChunk(
                    chunk=original.chunk,
                    score=result.relevance_score,
                ))

            logger.info("Reranked %d candidates to top %d", len(candidates), len(reranked))
            return reranked

        except Exception as exc:
            logger.warning("Cohere rerank failed, falling back to original order: %s", exc)
            return candidates[:top_n]
