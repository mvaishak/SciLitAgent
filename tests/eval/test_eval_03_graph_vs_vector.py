"""Eval Row 3: Graph retrieval finds papers that vector retrieval misses.

Gate: This is the existential check. If graph retrieval doesn't add papers
beyond vector retrieval, the architecture has no reason to exist.

Asserts: for ≥7/10 multi-hop questions, graph stage adds ≥1 paper
not present in vector top-5 that IS in the expected paper set.
"""

import json
from pathlib import Path

import pytest

# Will be implemented in src/retrieval/
# from src.retrieval.vector_retrieval import retrieve_vector_only
# from src.retrieval.graph_retrieval import retrieve_with_graph


class TestGraphVsVectorRetrieval:
    """Eval row 3: verify graph traversal adds value over vector-only retrieval."""

    @pytest.fixture
    def questions(self, multihop_questions):
        """Load the 10 multi-hop questions with expected papers."""
        qs = multihop_questions["questions"]
        if not qs or qs[0].get("expected_papers_from_graph", [""])[0].startswith("PLACEHOLDER"):
            pytest.skip(
                "Multi-hop question fixture contains placeholders. "
                "Populate with real arXiv IDs after M2 graph construction."
            )
        return qs

    def test_graph_adds_papers_beyond_vector(self, questions):
        """For ≥7/10 questions, graph retrieval surfaces ≥1 paper not in vector top-5."""
        graph_added_value_count = 0

        for q in questions[:10]:
            # vector_results = retrieve_vector_only(q["question"], top_k=5)
            # graph_results = retrieve_with_graph(q["question"], top_k=5, max_hops=2)
            #
            # vector_paper_ids = {r.arxiv_id for r in vector_results}
            # graph_paper_ids = {r.arxiv_id for r in graph_results}
            # expected_from_graph = set(q["expected_papers_from_graph"])
            #
            # new_from_graph = graph_paper_ids - vector_paper_ids
            # relevant_new = new_from_graph & expected_from_graph
            #
            # if len(relevant_new) >= 1:
            #     graph_added_value_count += 1

            # Placeholder until retrieval is implemented
            pass

        assert graph_added_value_count >= 7, (
            f"Graph retrieval added relevant papers in only {graph_added_value_count}/10 questions. "
            f"Threshold is 7/10. The graph traversal is not providing sufficient value "
            f"over vector-only retrieval."
        )

    def test_graph_does_not_degrade_vector_results(self, questions):
        """Graph-augmented retrieval should not lose papers that vector retrieval found."""
        degraded_count = 0

        for q in questions[:10]:
            # vector_results = retrieve_vector_only(q["question"], top_k=5)
            # graph_results = retrieve_with_graph(q["question"], top_k=5, max_hops=2)
            #
            # vector_paper_ids = {r.arxiv_id for r in vector_results}
            # graph_paper_ids = {r.arxiv_id for r in graph_results}
            # expected_from_vector = set(q["expected_papers_from_vector"])
            #
            # lost = (vector_paper_ids & expected_from_vector) - graph_paper_ids
            # if lost:
            #     degraded_count += 1
            pass

        assert degraded_count == 0, (
            f"Graph retrieval lost relevant vector results in {degraded_count}/10 questions. "
            f"Graph augmentation should be additive, not substitutive."
        )


class TestMultihopFixtureQuality:
    """Validate that the multi-hop question fixture is well-formed."""

    @pytest.mark.skipif(True, reason="Fixture has 1 template question — populate 10 during M2")
    def test_fixture_has_minimum_questions(self, multihop_questions):
        """Need at least 10 questions for the eval."""
        assert len(multihop_questions["questions"]) >= 10, (
            f"Only {len(multihop_questions['questions'])} multi-hop questions. Need 10."
        )

    def test_questions_have_expected_fields(self, multihop_questions):
        """Each question must specify expected papers from both retrieval modes."""
        for q in multihop_questions["questions"]:
            assert "question" in q
            assert "expected_papers_from_graph" in q
            assert "expected_papers_from_vector" in q
            assert len(q["expected_papers_from_graph"]) >= 1
