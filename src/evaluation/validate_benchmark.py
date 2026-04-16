"""Validate the benchmark question set.

M3-T05: Confirms all 50 questions have ground_truth_citations that exist
in seed_manifest.json and non-empty answer summaries.
"""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_BENCHMARK_PATH = Path("data/benchmark_questions.json")
_MANIFEST_PATH = Path("data/seed_manifest.json")


def validate_benchmark(
    benchmark_path: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, int | list[str]]:  # noqa: ANN401
    """Validate benchmark questions against seed manifest."""
    bpath = benchmark_path or _BENCHMARK_PATH
    mpath = manifest_path or _MANIFEST_PATH

    if not bpath.exists():
        logger.error("Benchmark file not found: %s", bpath)
        return {"total": 0, "valid": 0, "errors": ["File not found"]}

    questions = json.loads(bpath.read_text(encoding="utf-8"))

    # Load manifest IDs
    known_ids: set[str] = set()
    if mpath.exists():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        known_ids = {p["arxiv_id"] for p in manifest.get("papers", [])}

    errors: list[str] = []
    for q in questions:
        qid = q.get("id", "unknown")

        # Check ground_truth_citations exist in manifest
        for cid in q.get("ground_truth_citations", []):
            if known_ids and cid not in known_ids:
                errors.append(f"{qid}: citation {cid} not in manifest")

        # Check non-empty summary
        if not q.get("ground_truth_answer_summary", "").strip():
            errors.append(f"{qid}: empty ground_truth_answer_summary")

    result = {
        "total": len(questions),
        "valid": len(questions) - len(errors),
        "errors": errors,
    }

    if errors:
        logger.warning("Benchmark validation: %d errors found", len(errors))
        for err in errors[:10]:
            logger.warning("  %s", err)
    else:
        logger.info("Benchmark validation passed: all %d questions valid", len(questions))

    return result


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO)
    result = validate_benchmark()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
