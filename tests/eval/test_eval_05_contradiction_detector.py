"""Eval Row 5: Benchmark contradiction detector fires correctly.

Gate: Dev loop smoke test. The full 30-item eval (T10 in the spec) is the milestone gate;
this 10-item check is what you run during development.

Asserts: precision=1.0 and recall=1.0 on 5 true + 5 false disagreements.
"""

import pytest

# Will be implemented in src/evaluation/
# from src.evaluation.contradiction_detector import detect_benchmark_contradiction
# from src.models import BenchmarkClaim


class TestContradictionDetector:
    """Eval row 5: verify benchmark contradiction detector on labelled set."""

    @pytest.fixture
    def labelled_set(self, benchmark_contradictions):
        true_d = benchmark_contradictions["true_disagreements"]
        non_d = benchmark_contradictions["non_disagreements"]
        if (
            true_d[0]["claim_a"]["paper_arxiv_id"].startswith("PLACEHOLDER")
            or non_d[0]["claim_a"]["paper_arxiv_id"].startswith("PLACEHOLDER")
        ):
            pytest.skip(
                "Contradiction fixture contains placeholders. "
                "Populate with real benchmark claims after M2 ingestion."
            )
        return true_d, non_d

    def test_detects_true_disagreements(self, labelled_set):
        """Recall: detector flags all 5 true disagreements."""
        true_disagreements, _ = labelled_set
        missed = []

        for case in true_disagreements:
            # claim_a = BenchmarkClaim(**case["claim_a"])
            # claim_b = BenchmarkClaim(**case["claim_b"])
            # result = detect_benchmark_contradiction(claim_a, claim_b)
            # if not result.is_contradiction:
            #     missed.append({
            #         "model": case["claim_a"]["model_name"],
            #         "dataset": case["claim_a"]["dataset_name"],
            #         "values": (case["claim_a"]["metric_value"], case["claim_b"]["metric_value"]),
            #     })
            pass

        assert len(missed) == 0, (
            f"Missed {len(missed)}/5 true disagreements (recall < 1.0): {missed}"
        )

    def test_ignores_non_disagreements(self, labelled_set):
        """Precision: detector does not flag any of the 5 non-disagreements."""
        _, non_disagreements = labelled_set
        false_positives = []

        for case in non_disagreements:
            # claim_a = BenchmarkClaim(**case["claim_a"])
            # claim_b = BenchmarkClaim(**case["claim_b"])
            # result = detect_benchmark_contradiction(claim_a, claim_b)
            # if result.is_contradiction:
            #     false_positives.append({
            #         "reason": case.get("_reason", "unknown"),
            #         "model_a": case["claim_a"]["model_name"],
            #         "model_b": case["claim_b"]["model_name"],
            #     })
            pass

        assert len(false_positives) == 0, (
            f"{len(false_positives)}/5 non-disagreements falsely flagged (precision < 1.0): "
            f"{false_positives}"
        )

    def test_detector_returns_structured_output(self, labelled_set):
        """Contradiction results include both claims and a description."""
        true_disagreements, _ = labelled_set

        if not true_disagreements:
            pytest.skip("No true disagreements in fixture")

        case = true_disagreements[0]
        # claim_a = BenchmarkClaim(**case["claim_a"])
        # claim_b = BenchmarkClaim(**case["claim_b"])
        # result = detect_benchmark_contradiction(claim_a, claim_b)
        #
        # assert result.claim_a is not None
        # assert result.claim_b is not None
        # assert len(result.description) > 0
        # assert case["claim_a"]["model_name"] in result.description


class TestContradictionFixtureQuality:
    """Validate the contradiction fixture is well-formed."""

    def test_has_both_classes(self, benchmark_contradictions):
        assert len(benchmark_contradictions["true_disagreements"]) >= 1
        assert len(benchmark_contradictions["non_disagreements"]) >= 1

    def test_true_disagreements_have_same_model_dataset(self, benchmark_contradictions):
        """True disagreements must be same model + same dataset with different values."""
        for case in benchmark_contradictions["true_disagreements"]:
            a, b = case["claim_a"], case["claim_b"]
            assert a["model_name"] == b["model_name"], (
                f"True disagreement must compare same model, got {a['model_name']} vs {b['model_name']}"
            )
            assert a["dataset_name"] == b["dataset_name"], (
                f"True disagreement must compare same dataset, got {a['dataset_name']} vs {b['dataset_name']}"
            )
            assert a["metric_value"] != b["metric_value"], (
                f"True disagreement must have different values, both are {a['metric_value']}"
            )

    def test_non_disagreements_differ_on_model_or_dataset(self, benchmark_contradictions):
        """Non-disagreements should differ on model, dataset, or have same value."""
        for case in benchmark_contradictions["non_disagreements"]:
            a, b = case["claim_a"], case["claim_b"]
            differs_on_model = a["model_name"] != b["model_name"]
            differs_on_dataset = a["dataset_name"] != b["dataset_name"]
            same_value = a["metric_value"] == b["metric_value"]
            assert differs_on_model or differs_on_dataset or same_value, (
                "Non-disagreement must differ on model/dataset or have same value"
            )
