"""Run full A/B evaluation across benchmark questions.

M3-T07: Runs all 50 questions in both modes and writes ab_comparison.json.
"""

import argparse
import json
import logging
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.evaluation.evaluator import BenchmarkQuestion, EvalResult, compute_citation_recall

logger = logging.getLogger(__name__)


class ModeResults(BaseModel):
    """Aggregated results for a single mode."""

    model_config = ConfigDict(strict=True)

    mean_faithfulness: float
    mean_citation_recall: float
    mean_answer_relevancy: float
    mean_latency_ms: float
    total_cost: float


class ABComparison(BaseModel):
    """A/B comparison between vector_only and graph_augmented modes."""

    model_config = ConfigDict(strict=True)

    vector_only: ModeResults
    graph_augmented: ModeResults
    delta: dict[str, float]
    questions_where_graph_wins: int
    questions_where_vector_wins: int
    ties: int


def _aggregate_results(results: list[EvalResult]) -> ModeResults:
    """Compute mean metrics from a list of eval results."""
    if not results:
        return ModeResults(
            mean_faithfulness=0.0,
            mean_citation_recall=0.0,
            mean_answer_relevancy=0.0,
            mean_latency_ms=0.0,
            total_cost=0.0,
        )

    n = len(results)
    return ModeResults(
        mean_faithfulness=round(sum(r.faithfulness for r in results) / n, 4),
        mean_citation_recall=round(sum(r.citation_recall for r in results) / n, 4),
        mean_answer_relevancy=round(sum(r.answer_relevancy for r in results) / n, 4),
        mean_latency_ms=round(sum(r.latency_ms for r in results) / n, 1),
        total_cost=round(sum(r.token_cost for r in results), 4),
    )


def compare_results(
    vector_results: list[EvalResult],
    graph_results: list[EvalResult],
) -> ABComparison:
    """Compare vector_only vs graph_augmented results."""
    vo = _aggregate_results(vector_results)
    ga = _aggregate_results(graph_results)

    delta = {
        "faithfulness": round(ga.mean_faithfulness - vo.mean_faithfulness, 4),
        "citation_recall": round(ga.mean_citation_recall - vo.mean_citation_recall, 4),
        "answer_relevancy": round(ga.mean_answer_relevancy - vo.mean_answer_relevancy, 4),
    }

    graph_wins = 0
    vector_wins = 0
    ties = 0

    for vr, gr in zip(vector_results, graph_results):
        if gr.citation_recall > vr.citation_recall:
            graph_wins += 1
        elif vr.citation_recall > gr.citation_recall:
            vector_wins += 1
        else:
            ties += 1

    return ABComparison(
        vector_only=vo,
        graph_augmented=ga,
        delta=delta,
        questions_where_graph_wins=graph_wins,
        questions_where_vector_wins=vector_wins,
        ties=ties,
    )


def _build_orchestrator(mode: str) -> "PipelineOrchestrator":  # type: ignore[name-defined]  # noqa: F821
    """Initialise and return a PipelineOrchestrator for the given mode."""
    from src.agents.orchestrator import PipelineOrchestrator
    from src.graph.citation_graph import CitationGraph
    from src.graph.graph_traversal_agent import GraphTraversalAgent
    from src.observability.tracer import PipelineTracer
    from src.retrieval.reranker import Reranker
    from src.retrieval.vector_store import VectorStore

    graph_path = Path("data/citation_graph.json")
    citation_graph = CitationGraph.load(graph_path) if graph_path.exists() else CitationGraph()

    store = VectorStore()
    reranker = Reranker()
    tracer = PipelineTracer()

    return PipelineOrchestrator(
        vector_store=store,
        reranker=reranker,
        citation_graph=citation_graph,
        tracer=tracer,
    )


def _run_question(
    orchestrator: "PipelineOrchestrator",  # type: ignore[name-defined]  # noqa: F821
    question: BenchmarkQuestion,
    mode: str,
) -> EvalResult:
    """Run one question through the pipeline and return its EvalResult."""
    t0 = time.time()
    try:
        state = orchestrator.run_pipeline(query=question.query, mode=mode)
        latency_ms = (time.time() - t0) * 1000

        retrieved_ids = list({sc.chunk.arxiv_id for sc in state.retrieved_chunks})
        citation_recall = compute_citation_recall(retrieved_ids, question.ground_truth_citations)

        # Answer relevancy: keyword overlap between query and retrieved chunk text
        answer_text = " ".join(sc.chunk.text for sc in state.retrieved_chunks[:5])
        q_words = set(question.query.lower().split())
        a_words = set(answer_text.lower().split())
        stop = {"the", "a", "an", "is", "are", "was", "were", "what", "how", "does",
                "do", "in", "on", "of", "for", "to", "and", "or"}
        q_sig = q_words - stop
        answer_relevancy = len(q_sig & a_words) / len(q_sig) if q_sig else 1.0

        return EvalResult(
            question_id=question.id,
            faithfulness=0.0,  # requires synthesis output; skipped without synthesis_fn
            citation_recall=round(citation_recall, 4),
            answer_relevancy=round(answer_relevancy, 4),
            latency_ms=round(latency_ms, 1),
            token_cost=0.0,
            mode=mode,
        )

    except Exception as exc:
        latency_ms = (time.time() - t0) * 1000
        logger.error("Pipeline failed for %s: %s", question.id, exc)
        return EvalResult(
            question_id=question.id,
            faithfulness=0.0,
            citation_recall=0.0,
            answer_relevancy=0.0,
            latency_ms=round(latency_ms, 1),
            token_cost=0.0,
            mode=mode,
        )


def main() -> None:
    """CLI entry point for running evaluation."""
    parser = argparse.ArgumentParser(description="Run A/B evaluation")
    parser.add_argument("--benchmark", default="data/benchmark_questions.json")
    parser.add_argument("--mode", choices=["vector_only", "graph_augmented"], required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    benchmark_path = Path(args.benchmark)
    if not benchmark_path.exists():
        logger.error("Benchmark file not found: %s", benchmark_path)
        return

    questions_data = json.loads(benchmark_path.read_text(encoding="utf-8"))
    questions = [BenchmarkQuestion.model_validate(q) for q in questions_data]

    logger.info("Initialising pipeline (%s mode)…", args.mode)
    orchestrator = _build_orchestrator(args.mode)

    logger.info("Running %d questions in %s mode", len(questions), args.mode)
    results: list[EvalResult] = []
    for i, q in enumerate(questions, 1):
        logger.info("[%d/%d] %s", i, len(questions), q.id)
        result = _run_question(orchestrator, q, args.mode)
        results.append(result)
        logger.info(
            "  citation_recall=%.3f  relevancy=%.3f  latency=%.0fms",
            result.citation_recall,
            result.answer_relevancy,
            result.latency_ms,
        )

    output_path = Path(args.output) if args.output else Path(f"data/eval_results_{args.mode}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps([r.model_dump() for r in results], indent=2),
        encoding="utf-8",
    )

    agg = _aggregate_results(results)
    logger.info("Results written to %s", output_path)
    logger.info(
        "Summary — citation_recall=%.3f  relevancy=%.3f  latency=%.0fms",
        agg.mean_citation_recall,
        agg.mean_answer_relevancy,
        agg.mean_latency_ms,
    )


if __name__ == "__main__":
    main()
