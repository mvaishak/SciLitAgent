"""Tests for graph enrichment with extracted entities (M2-T04)."""

from src.agents.entity_extractor import BenchmarkClaim, EntityExtractionResult
from src.graph.citation_graph import CitationGraph
from src.graph.graph_enrichment import enrich_graph


class TestGraphEnrichment:
    def test_adds_node_attributes(self) -> None:
        g = CitationGraph()
        g.add_paper("A")
        g.add_paper("B")

        entities = {
            "A": EntityExtractionResult(
                model_names=["GPT-4", "BERT"],
                dataset_names=["MMLU"],
                metric_names=["accuracy"],
                benchmark_claims=[
                    BenchmarkClaim(model_name="GPT-4", dataset_name="MMLU",
                                   metric_name="accuracy", value=86.4),
                ],
            ),
        }

        enrich_graph(g, entities)
        attrs = g.get_paper("A")
        assert "models_mentioned" in attrs
        assert "GPT-4" in attrs["models_mentioned"]
        assert "BERT" in attrs["models_mentioned"]
        assert "MMLU" in attrs["datasets_mentioned"]

    def test_adds_evaluates_edge(self) -> None:
        g = CitationGraph()
        g.add_paper("A")
        g.add_paper("B")

        entities = {
            "A": EntityExtractionResult(
                model_names=["GPT-4"],
                dataset_names=["MMLU"],
                metric_names=["accuracy"],
                benchmark_claims=[
                    BenchmarkClaim(model_name="GPT-4", dataset_name="MMLU",
                                   metric_name="accuracy", value=86.4),
                ],
            ),
            "B": EntityExtractionResult(
                model_names=["GPT-4"],
                dataset_names=["MMLU"],
                metric_names=["accuracy"],
                benchmark_claims=[
                    BenchmarkClaim(model_name="GPT-4", dataset_name="MMLU",
                                   metric_name="accuracy", value=84.1),
                ],
            ),
        }

        enrich_graph(g, entities)
        assert g.graph.has_edge("A", "B")
        assert g.graph.edges["A", "B"]["relationship"] == "evaluates"

    def test_no_evaluates_without_shared_claims(self) -> None:
        g = CitationGraph()
        g.add_paper("A")
        g.add_paper("B")

        entities = {
            "A": EntityExtractionResult(
                model_names=["GPT-4"],
                dataset_names=["MMLU"],
                metric_names=["accuracy"],
                benchmark_claims=[
                    BenchmarkClaim(model_name="GPT-4", dataset_name="MMLU",
                                   metric_name="accuracy", value=86.4),
                ],
            ),
            "B": EntityExtractionResult(
                model_names=["BERT"],
                dataset_names=["SQuAD"],
                metric_names=["F1"],
                benchmark_claims=[
                    BenchmarkClaim(model_name="BERT", dataset_name="SQuAD",
                                   metric_name="F1", value=88.5),
                ],
            ),
        }

        enrich_graph(g, entities)
        assert not g.graph.has_edge("A", "B")
