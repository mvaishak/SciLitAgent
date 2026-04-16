"""Tests for benchmark contradiction detector (M3-T01)."""

from pathlib import Path

from src.agents.contradiction_detector import Contradiction, detect_contradictions
from src.agents.entity_extractor import BenchmarkClaim


class TestContradictionDetector:
    def test_detects_contradiction(self) -> None:
        claims = [
            ("paper_A", BenchmarkClaim(
                model_name="GPT-4", dataset_name="MMLU",
                metric_name="accuracy", value=86.4,
            )),
            ("paper_B", BenchmarkClaim(
                model_name="GPT-4", dataset_name="MMLU",
                metric_name="accuracy", value=84.1,
            )),
        ]

        contradictions = detect_contradictions([], additional_claims=claims)

        assert len(contradictions) == 1
        c = contradictions[0]
        assert c.model_name == "GPT-4"
        assert c.dataset_name == "MMLU"
        assert c.paper_a in ("paper_A", "paper_B")
        assert c.paper_b in ("paper_A", "paper_B")
        assert c.paper_a != c.paper_b

    def test_no_contradiction_same_values(self) -> None:
        claims = [
            ("paper_A", BenchmarkClaim(
                model_name="GPT-4", dataset_name="MMLU",
                metric_name="accuracy", value=86.4,
            )),
            ("paper_B", BenchmarkClaim(
                model_name="GPT-4", dataset_name="MMLU",
                metric_name="accuracy", value=86.4,
            )),
        ]

        contradictions = detect_contradictions([], additional_claims=claims)
        assert len(contradictions) == 0

    def test_no_contradiction_different_metrics(self) -> None:
        claims = [
            ("paper_A", BenchmarkClaim(
                model_name="GPT-4", dataset_name="MMLU",
                metric_name="accuracy", value=86.4,
            )),
            ("paper_B", BenchmarkClaim(
                model_name="GPT-4", dataset_name="MMLU",
                metric_name="F1", value=84.1,
            )),
        ]

        contradictions = detect_contradictions([], additional_claims=claims)
        assert len(contradictions) == 0

    def test_no_contradiction_same_paper(self) -> None:
        claims = [
            ("paper_A", BenchmarkClaim(
                model_name="GPT-4", dataset_name="MMLU",
                metric_name="accuracy", value=86.4,
            )),
            ("paper_A", BenchmarkClaim(
                model_name="GPT-4", dataset_name="MMLU",
                metric_name="accuracy", value=84.1,
            )),
        ]

        contradictions = detect_contradictions([], additional_claims=claims)
        assert len(contradictions) == 0

    def test_contradiction_is_pydantic_model(self) -> None:
        claims = [
            ("paper_A", BenchmarkClaim(
                model_name="BERT", dataset_name="SQuAD",
                metric_name="F1", value=88.5,
            )),
            ("paper_B", BenchmarkClaim(
                model_name="BERT", dataset_name="SQuAD",
                metric_name="F1", value=90.1,
            )),
        ]

        contradictions = detect_contradictions([], additional_claims=claims)
        assert len(contradictions) == 1
        assert isinstance(contradictions[0], Contradiction)
        data = contradictions[0].model_dump()
        assert "claim_a" in data
        assert "claim_b" in data

    def test_case_insensitive_matching(self) -> None:
        claims = [
            ("paper_A", BenchmarkClaim(
                model_name="GPT-4", dataset_name="MMLU",
                metric_name="Accuracy", value=86.4,
            )),
            ("paper_B", BenchmarkClaim(
                model_name="gpt-4", dataset_name="mmlu",
                metric_name="accuracy", value=84.1,
            )),
        ]

        contradictions = detect_contradictions([], additional_claims=claims)
        assert len(contradictions) == 1
