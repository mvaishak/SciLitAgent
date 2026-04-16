"""Contradiction detector evaluation against hand-labelled set.

M3-T02: Runs the detector against data/contradiction_eval_set.json
and reports precision and recall.
"""

import json
import logging
from pathlib import Path

from src.agents.contradiction_detector import detect_contradictions
from src.agents.entity_extractor import BenchmarkClaim

logger = logging.getLogger(__name__)

_EVAL_SET_PATH = Path("data/contradiction_eval_set.json")


def evaluate_contradiction_detector(
    eval_set_path: Path | None = None,
) -> dict[str, float]:
    """Evaluate the contradiction detector against the labelled set.

    Returns dict with precision, recall, f1, and counts.
    """
    path = eval_set_path or _EVAL_SET_PATH
    if not path.exists():
        logger.error("Contradiction eval set not found at %s", path)
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    eval_data = json.loads(path.read_text(encoding="utf-8"))

    true_positives = 0
    false_positives = 0
    false_negatives = 0

    for item in eval_data:
        is_contradiction = item["is_contradiction"]
        model = item["model"]
        dataset = item["dataset"]
        metric = item["metric"]
        values = item["values"]
        paper_ids = item["paper_ids"]

        # Build claims for detection
        additional_claims: list[tuple[str, BenchmarkClaim]] = []
        for pid, val in zip(paper_ids, values):
            claim = BenchmarkClaim(
                model_name=model,
                dataset_name=dataset,
                metric_name=metric,
                value=val,
            )
            additional_claims.append((pid, claim))

        detected = detect_contradictions([], additional_claims=additional_claims)

        if is_contradiction:
            if detected:
                true_positives += 1
            else:
                false_negatives += 1
        else:
            if detected:
                false_positives += 1

    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    results = {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "total_items": len(eval_data),
    }

    logger.info("Contradiction detector evaluation: %s", results)
    return results


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO)
    results = evaluate_contradiction_detector()
    print(json.dumps(results, indent=2))
    if results["precision"] >= 0.80:
        print("PASS: Precision >= 0.80")
    else:
        print(f"FAIL: Precision = {results['precision']}")
    if results["recall"] >= 0.70:
        print("PASS: Recall >= 0.70")
    else:
        print(f"FAIL: Recall = {results['recall']}")


if __name__ == "__main__":
    main()
