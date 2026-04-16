"""Benchmark contradiction detector.

M3-T01: Detects numeric disagreements in benchmark claims across papers.
Scope: same model + same dataset + same metric + different numeric value.
"""

import json
import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.agents.entity_extractor import BenchmarkClaim
from src.chunking.chunker import Chunk

logger = logging.getLogger(__name__)

_CLAIMS_PATH = Path("data/benchmark_claims.json")


class Contradiction(BaseModel):
    """A detected contradiction between benchmark claims in two papers."""

    model_config = ConfigDict(strict=True)

    model_name: str
    dataset_name: str
    metric_name: str
    claim_a: BenchmarkClaim
    paper_a: str
    claim_b: BenchmarkClaim
    paper_b: str


def _load_claims(path: Path | None = None) -> list[dict]:  # noqa: ANN401
    """Load pre-extracted benchmark claims from disk."""
    claims_path = path or _CLAIMS_PATH
    if claims_path.exists():
        try:
            return json.loads(claims_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            logger.warning("Failed to load benchmark claims from %s", claims_path)
    return []


def detect_contradictions(
    chunks: list[Chunk],
    claims_path: Path | None = None,
    additional_claims: list[tuple[str, BenchmarkClaim]] | None = None,
) -> list[Contradiction]:
    """Detect benchmark numeric disagreements in the provided context.

    Loads pre-extracted claims from data/benchmark_claims.json and
    checks for (model, dataset, metric) triples where different papers
    report different values.

    Args:
        chunks: Context chunks (used for paper ID extraction).
        claims_path: Override path to claims file.
        additional_claims: Extra (paper_id, claim) pairs for real-time detection.

    Returns:
        List of Contradiction objects.
    """
    # Collect all claims keyed by (model, dataset, metric)
    triple_claims: dict[tuple[str, str, str], list[tuple[str, BenchmarkClaim]]] = {}

    # Load cached claims
    raw_claims = _load_claims(claims_path)
    for entry in raw_claims:
        paper_id = entry.get("paper_arxiv_id", entry.get("arxiv_id", "unknown"))
        try:
            claim = BenchmarkClaim.model_validate(entry)
        except Exception:
            continue
        triple = (claim.model_name.lower(), claim.dataset_name.lower(), claim.metric_name.lower())
        triple_claims.setdefault(triple, []).append((paper_id, claim))

    # Add any additional real-time claims
    if additional_claims:
        for paper_id, claim in additional_claims:
            triple = (claim.model_name.lower(), claim.dataset_name.lower(), claim.metric_name.lower())
            triple_claims.setdefault(triple, []).append((paper_id, claim))

    # Find contradictions: same triple, different values, different papers
    contradictions: list[Contradiction] = []
    for triple, paper_claims in triple_claims.items():
        if len(paper_claims) < 2:
            continue

        # Compare all pairs
        for i in range(len(paper_claims)):
            for j in range(i + 1, len(paper_claims)):
                pid_a, claim_a = paper_claims[i]
                pid_b, claim_b = paper_claims[j]

                # Must be different papers
                if pid_a == pid_b:
                    continue

                # Must have different values
                if abs(claim_a.value - claim_b.value) < 0.001:
                    continue

                contradictions.append(Contradiction(
                    model_name=claim_a.model_name,
                    dataset_name=claim_a.dataset_name,
                    metric_name=claim_a.metric_name,
                    claim_a=claim_a,
                    paper_a=pid_a,
                    claim_b=claim_b,
                    paper_b=pid_b,
                ))

    logger.info("Detected %d contradictions across %d triples", len(contradictions), len(triple_claims))
    return contradictions
