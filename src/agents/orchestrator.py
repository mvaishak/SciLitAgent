"""LangGraph orchestrator wiring all pipeline stages.

M2-T09: Connects vector retrieval, graph traversal, and synthesis nodes.
"""

import argparse
import json
import logging
import sys
import time

from src.graph.citation_graph import CitationGraph
from src.graph.graph_traversal_agent import GraphTraversalAgent
from src.observability.tracer import PipelineTracer
from src.retrieval.reranker import Reranker
from src.retrieval.vector_retrieval_agent import PipelineState, VectorRetrievalAgent
from src.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    """Orchestrates the full retrieval + synthesis pipeline."""

    def __init__(
        self,
        vector_store: VectorStore,
        reranker: Reranker,
        citation_graph: CitationGraph,
        tracer: PipelineTracer | None = None,
        synthesis_fn: "Callable | None" = None,  # type: ignore[name-defined]  # noqa: F821
    ) -> None:
        self._vector_agent = VectorRetrievalAgent(vector_store, reranker)
        self._graph_agent = GraphTraversalAgent(citation_graph, vector_store)
        self._tracer = tracer or PipelineTracer()
        self._synthesis_fn = synthesis_fn

    def run_pipeline(
        self,
        query: str,
        mode: str = "graph_augmented",
    ) -> PipelineState:
        """Run the full pipeline.

        Args:
            query: The user query.
            mode: "vector_only" or "graph_augmented".

        Returns:
            Final PipelineState with all results.
        """
        state = PipelineState(query=query, mode=mode)
        trace = self._tracer.start_trace(query)

        # Stage 1: Vector retrieval
        t0 = time.time()
        state = self._vector_agent(state)
        retrieval_ms = (time.time() - t0) * 1000
        self._tracer.log_retrieval(
            trace,
            chunks_count=len(state.retrieved_chunks),
            latency_ms=retrieval_ms,
            token_cost=0.0,
        )

        # Stage 2: Graph traversal (only in graph_augmented mode)
        if mode == "graph_augmented":
            t0 = time.time()
            state = self._graph_agent(state)
            self._tracer.log_graph_traversal(
                trace,
                paths_count=len(state.graph_paths),
                hops=2,
            )

        # Stage 3: Synthesis (if available)
        if self._synthesis_fn:
            t0 = time.time()
            state = self._synthesis_fn(state)
            self._tracer.log_synthesis(
                trace,
                claims_count=len(
                    state.synthesis_result.get("claims", [])
                    if state.synthesis_result
                    else []
                ),
                token_cost=0.0,
            )

        self._tracer.end_trace(trace)
        return state


def main() -> None:
    """CLI entry point."""
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Query the pipeline")
    parser.add_argument("--query", required=True, help="The query string")
    parser.add_argument(
        "--mode",
        choices=["vector_only", "graph_augmented"],
        default="graph_augmented",
    )
    parser.add_argument("--graph-path", default="data/citation_graph.json")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    graph_path = Path(args.graph_path)
    if graph_path.exists():
        citation_graph = CitationGraph.load(graph_path)
    else:
        citation_graph = CitationGraph()
        logger.warning("No citation graph found, using empty graph")

    store = VectorStore()
    reranker = Reranker()
    tracer = PipelineTracer()

    orchestrator = PipelineOrchestrator(
        vector_store=store,
        reranker=reranker,
        citation_graph=citation_graph,
        tracer=tracer,
    )

    state = orchestrator.run_pipeline(query=args.query, mode=args.mode)

    output = {
        "query": state.query,
        "mode": state.mode,
        "retrieved_chunks": len(state.retrieved_chunks),
        "seed_paper_ids": state.seed_paper_ids,
        "graph_paths": state.graph_paths,
        "synthesis_result": state.synthesis_result,
    }
    print(json.dumps(output, indent=2, default=str))


if __name__ == "__main__":
    main()
