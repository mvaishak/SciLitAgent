"""Graph traversal agent node for LangGraph pipeline.

M2-T07: BFS traversal over the citation graph, fetching additional
chunks for traversed papers and merging into state.
"""

import logging

from src.graph.citation_graph import CitationGraph
from src.retrieval.vector_retrieval_agent import PipelineState
from src.retrieval.vector_store import ScoredChunk, VectorStore

logger = logging.getLogger(__name__)


class GraphPath:
    """Represents a path found during graph traversal."""

    def __init__(
        self,
        paper_ids: list[str],
        relationship_type: str,
        hop_depth: int,
    ) -> None:
        self.paper_ids = paper_ids
        self.relationship_type = relationship_type
        self.hop_depth = hop_depth

    def to_dict(self) -> dict:  # noqa: ANN401
        return {
            "paper_ids": self.paper_ids,
            "relationship_type": self.relationship_type,
            "hop_depth": self.hop_depth,
        }


class GraphTraversalAgent:
    """Graph traversal agent that extends retrieval with citation graph paths."""

    def __init__(
        self,
        graph: CitationGraph,
        vector_store: VectorStore,
        max_hops: int = 2,
        max_papers: int = 20,
    ) -> None:
        self._graph = graph
        self._store = vector_store
        self._max_hops = max_hops
        self._max_papers = max_papers

    def __call__(self, state: PipelineState) -> PipelineState:
        """Run graph traversal from seed paper IDs in state."""
        seed_ids = state.seed_paper_ids
        if not seed_ids:
            logger.warning("No seed paper IDs for graph traversal")
            return state

        paths: list[GraphPath] = []
        additional_paper_ids: set[str] = set()
        existing_chunk_ids = {sc.chunk.chunk_id for sc in state.retrieved_chunks}

        for seed_id in seed_ids:
            neighbors = self._graph.get_neighbors(
                seed_id,
                max_hops=self._max_hops,
                max_papers=self._max_papers,
            )

            for neighbor_id, hop_depth in neighbors:
                additional_paper_ids.add(neighbor_id)

                # Determine relationship type from edge data
                if self._graph.graph.has_edge(seed_id, neighbor_id):
                    edge_data = self._graph.graph.edges[seed_id, neighbor_id]
                    rel = edge_data.get("relationship", "cites")
                elif self._graph.graph.has_edge(neighbor_id, seed_id):
                    rel = "cited_by"
                else:
                    rel = "cites"  # indirect

                paths.append(GraphPath(
                    paper_ids=[seed_id, neighbor_id],
                    relationship_type=rel,
                    hop_depth=hop_depth,
                ))

        # Fetch additional chunks for traversed papers
        for paper_id in additional_paper_ids:
            try:
                # Search for chunks from this specific paper
                results = self._store.search(
                    query=state.query,
                    top_k=3,
                    chunk_type_filter=["prose", "abstract"],
                )
                for sc in results:
                    if sc.chunk.arxiv_id == paper_id and sc.chunk.chunk_id not in existing_chunk_ids:
                        state.retrieved_chunks.append(sc)
                        existing_chunk_ids.add(sc.chunk.chunk_id)
            except Exception as exc:
                logger.warning("Failed to fetch chunks for %s: %s", paper_id, exc)

        state.graph_paths = [p.to_dict() for p in paths]

        logger.info(
            "Graph traversal: %d seeds → %d paths, %d additional papers",
            len(seed_ids),
            len(paths),
            len(additional_paper_ids),
        )
        return state
