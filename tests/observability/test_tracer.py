"""Tests for Langfuse observability tracer (M2-T08)."""

from unittest.mock import MagicMock

from src.observability.tracer import PipelineTracer, TraceContext


class TestPipelineTracer:
    def test_start_trace(self) -> None:
        client = MagicMock()
        tracer = PipelineTracer(client=client)
        trace = tracer.start_trace("What is RAG?")

        assert isinstance(trace, TraceContext)
        assert trace.query == "What is RAG?"
        assert trace.trace_id.startswith("trace_")

    def test_log_retrieval(self) -> None:
        client = MagicMock()
        tracer = PipelineTracer(client=client)
        trace = tracer.start_trace("test")

        tracer.log_retrieval(trace, chunks_count=5, latency_ms=120.0, token_cost=0.01)

        assert len(trace.stages) == 1
        assert trace.stages[0]["stage"] == "retrieval"
        client.span.assert_called_once()

    def test_log_graph_traversal(self) -> None:
        client = MagicMock()
        tracer = PipelineTracer(client=client)
        trace = tracer.start_trace("test")

        tracer.log_graph_traversal(trace, paths_count=3, hops=2)

        assert len(trace.stages) == 1
        assert trace.stages[0]["stage"] == "graph_traversal"

    def test_log_synthesis(self) -> None:
        client = MagicMock()
        tracer = PipelineTracer(client=client)
        trace = tracer.start_trace("test")

        tracer.log_synthesis(trace, claims_count=4, token_cost=0.02)

        assert len(trace.stages) == 1
        assert trace.stages[0]["stage"] == "synthesis"

    def test_end_trace(self) -> None:
        client = MagicMock()
        tracer = PipelineTracer(client=client)
        trace = tracer.start_trace("test")

        tracer.end_trace(trace)
        client.flush.assert_called_once()

    def test_all_stages_logged(self) -> None:
        client = MagicMock()
        tracer = PipelineTracer(client=client)
        trace = tracer.start_trace("multi-hop query")

        tracer.log_retrieval(trace, chunks_count=5, latency_ms=100, token_cost=0.01)
        tracer.log_graph_traversal(trace, paths_count=3, hops=2)
        tracer.log_synthesis(trace, claims_count=4, token_cost=0.02)
        tracer.end_trace(trace)

        assert len(trace.stages) == 3
