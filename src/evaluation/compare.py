"""Compare A/B evaluation results.

M3-T07: Prints comparison table and writes ab_comparison.json.
"""

import json
import logging
from pathlib import Path

from src.evaluation.run_eval import ABComparison, EvalResult, compare_results

logger = logging.getLogger(__name__)


def main() -> None:
    """Load eval results for both modes and print comparison."""
    logging.basicConfig(level=logging.INFO)

    vo_path = Path("data/eval_results_vector_only.json")
    ga_path = Path("data/eval_results_graph_augmented.json")

    if not vo_path.exists() or not ga_path.exists():
        logger.error("Missing eval results. Run eval for both modes first.")
        return

    vo_data = json.loads(vo_path.read_text(encoding="utf-8"))
    ga_data = json.loads(ga_path.read_text(encoding="utf-8"))

    vector_results = [EvalResult.model_validate(r) for r in vo_data]
    graph_results = [EvalResult.model_validate(r) for r in ga_data]

    comparison = compare_results(vector_results, graph_results)

    # Print table
    print("\n" + "=" * 60)
    print("A/B Comparison: Vector-Only vs Graph-Augmented")
    print("=" * 60)
    print(f"{'Metric':<25} {'Vector-Only':>15} {'Graph-Aug':>15}")
    print("-" * 60)
    print(f"{'Faithfulness':<25} {comparison.vector_only.mean_faithfulness:>15.4f} {comparison.graph_augmented.mean_faithfulness:>15.4f}")
    print(f"{'Citation Recall':<25} {comparison.vector_only.mean_citation_recall:>15.4f} {comparison.graph_augmented.mean_citation_recall:>15.4f}")
    print(f"{'Answer Relevancy':<25} {comparison.vector_only.mean_answer_relevancy:>15.4f} {comparison.graph_augmented.mean_answer_relevancy:>15.4f}")
    print(f"{'Latency (ms)':<25} {comparison.vector_only.mean_latency_ms:>15.1f} {comparison.graph_augmented.mean_latency_ms:>15.1f}")
    print("-" * 60)
    print(f"{'Delta (Faithfulness)':<25} {comparison.delta['faithfulness']:>+15.4f}")
    print(f"{'Delta (Citation Recall)':<25} {comparison.delta['citation_recall']:>+15.4f}")
    print(f"{'Graph Wins':<25} {comparison.questions_where_graph_wins:>15}")
    print(f"{'Vector Wins':<25} {comparison.questions_where_vector_wins:>15}")
    print(f"{'Ties':<25} {comparison.ties:>15}")
    print("=" * 60)

    # Write comparison
    output_path = Path("data/ab_comparison.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        comparison.model_dump_json(indent=2),
        encoding="utf-8",
    )
    print(f"\nComparison written to {output_path}")


if __name__ == "__main__":
    main()
