"""Langfuse observability integration for the pipeline.

M2-T08: Context manager that traces each pipeline stage to Langfuse.
"""

import logging
import os
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class TraceContext:
    """Holds state for an active pipeline trace."""

    trace_id: str
    query: str
    start_time: float = field(default_factory=time.time)
    stages: list[dict] = field(default_factory=list)


class PipelineTracer:
    """Traces pipeline execution stages to Langfuse."""

    def __init__(self, client: "langfuse.Langfuse | None" = None) -> None:  # type: ignore[name-defined]  # noqa: F821
        if client is None:
            try:
                from langfuse import Langfuse
                self._client = Langfuse(
                    public_key=os.environ.get("LANGFUSE_PUBLIC_KEY", ""),
                    secret_key=os.environ.get("LANGFUSE_SECRET_KEY", ""),
                    host=os.environ.get("LANGFUSE_HOST", "http://localhost:3000"),
                )
            except Exception as exc:
                logger.warning("Langfuse client init failed: %s", exc)
                self._client = None
        else:
            self._client = client

    def start_trace(self, query: str) -> TraceContext:
        """Start a new pipeline trace."""
        trace_id = f"trace_{int(time.time() * 1000)}"

        if self._client:
            try:
                self._client.trace(
                    id=trace_id,
                    name="pipeline_query",
                    input={"query": query},
                )
            except Exception as exc:
                logger.warning("Failed to start Langfuse trace: %s", exc)

        logger.info("Started trace %s for query: %s", trace_id, query[:80])
        return TraceContext(trace_id=trace_id, query=query)

    def log_retrieval(
        self,
        trace: TraceContext,
        chunks_count: int,
        latency_ms: float,
        token_cost: float,
    ) -> None:
        """Log the retrieval stage."""
        stage = {
            "stage": "retrieval",
            "chunks_count": chunks_count,
            "latency_ms": latency_ms,
            "token_cost": token_cost,
        }
        trace.stages.append(stage)

        if self._client:
            try:
                self._client.span(
                    trace_id=trace.trace_id,
                    name="vector_retrieval",
                    input={"query": trace.query},
                    output={"chunks_count": chunks_count},
                    metadata={"latency_ms": latency_ms, "token_cost": token_cost},
                )
            except Exception as exc:
                logger.warning("Failed to log retrieval to Langfuse: %s", exc)

    def log_graph_traversal(
        self,
        trace: TraceContext,
        paths_count: int,
        hops: int,
    ) -> None:
        """Log the graph traversal stage."""
        stage = {
            "stage": "graph_traversal",
            "paths_count": paths_count,
            "hops": hops,
        }
        trace.stages.append(stage)

        if self._client:
            try:
                self._client.span(
                    trace_id=trace.trace_id,
                    name="graph_traversal",
                    output={"paths_count": paths_count, "hops": hops},
                )
            except Exception as exc:
                logger.warning("Failed to log graph traversal to Langfuse: %s", exc)

    def log_synthesis(
        self,
        trace: TraceContext,
        claims_count: int,
        token_cost: float,
    ) -> None:
        """Log the synthesis stage."""
        stage = {
            "stage": "synthesis",
            "claims_count": claims_count,
            "token_cost": token_cost,
        }
        trace.stages.append(stage)

        if self._client:
            try:
                self._client.span(
                    trace_id=trace.trace_id,
                    name="synthesis",
                    output={"claims_count": claims_count},
                    metadata={"token_cost": token_cost},
                )
            except Exception as exc:
                logger.warning("Failed to log synthesis to Langfuse: %s", exc)

    def end_trace(self, trace: TraceContext) -> None:
        """End the trace and flush."""
        total_ms = (time.time() - trace.start_time) * 1000

        if self._client:
            try:
                self._client.trace(
                    id=trace.trace_id,
                    output={
                        "total_latency_ms": total_ms,
                        "stages_count": len(trace.stages),
                    },
                )
                self._client.flush()
            except Exception as exc:
                logger.warning("Failed to end Langfuse trace: %s", exc)

        logger.info("Trace %s completed in %.0fms", trace.trace_id, total_ms)
