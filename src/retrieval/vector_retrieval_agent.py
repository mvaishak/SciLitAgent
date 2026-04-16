"""Vector retrieval agent node for LangGraph pipeline.

M2-T06: Retrieves top-k chunks from Qdrant, reranks via Cohere, and
extracts seed paper IDs for graph traversal.
"""

import logging

from pydantic import BaseModel, ConfigDict

from src.chunking.chunker import Chunk
from src.retrieval.reranker import Reranker
from src.retrieval.vector_store import ScoredChunk, VectorStore

logger = logging.getLogger(__name__)


class PipelineState(BaseModel):
    """Shared state for the LangGraph pipeline."""

    model_config = ConfigDict(strict=True, arbitrary_types_allowed=True)

    query: str
    mode: str = "graph_augmented"  # "vector_only" or "graph_augmented"
    retrieved_chunks: list[ScoredChunk] = []
    seed_paper_ids: list[str] = []
    graph_paths: list[dict] = []  # noqa: ANN401
    synthesis_result: dict | None = None  # noqa: ANN401
    contradictions: list[dict] = []  # noqa: ANN401


class VectorRetrievalAgent:
    """Retrieval agent that fetches and reranks chunks from the vector store."""

    def __init__(
        self,
        vector_store: VectorStore,
        reranker: Reranker,
        top_k_initial: int = 20,
        top_k_reranked: int = 5,
    ) -> None:
        self._store = vector_store
        self._reranker = reranker
        self._top_k_initial = top_k_initial
        self._top_k_reranked = top_k_reranked

    def __call__(self, state: PipelineState) -> PipelineState:
        """Run vector retrieval on the query in state."""
        query = state.query

        # Exclude equation-only chunks for natural language queries
        chunk_type_filter = ["prose", "abstract"]

        # Fetch top-k from Qdrant
        candidates = self._store.search(
            query=query,
            top_k=self._top_k_initial,
            chunk_type_filter=chunk_type_filter,
        )

        # Rerank
        reranked = self._reranker.rerank(
            query=query,
            candidates=candidates,
            top_n=self._top_k_reranked,
        )

        # Extract seed paper IDs
        seed_ids: list[str] = []
        seen: set[str] = set()
        for sc in reranked:
            aid = sc.chunk.arxiv_id
            if aid and aid not in seen:
                seed_ids.append(aid)
                seen.add(aid)

        state.retrieved_chunks = reranked
        state.seed_paper_ids = seed_ids

        logger.info(
            "Vector retrieval: %d candidates → %d reranked, %d seed papers",
            len(candidates),
            len(reranked),
            len(seed_ids),
        )
        return state
