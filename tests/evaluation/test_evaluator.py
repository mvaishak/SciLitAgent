"""Tests for evaluation framework (M3-T06)."""

from src.evaluation.evaluator import (
    BenchmarkQuestion,
    EvalResult,
    compute_answer_relevancy,
    compute_citation_recall,
    compute_faithfulness,
    evaluate_answer,
)


class TestCitationRecall:
    def test_perfect_recall(self) -> None:
        assert compute_citation_recall(
            ["A", "B", "C"],
            ["A", "B", "C"],
        ) == 1.0

    def test_zero_recall(self) -> None:
        assert compute_citation_recall(
            ["X", "Y"],
            ["A", "B", "C"],
        ) == 0.0

    def test_partial_recall(self) -> None:
        result = compute_citation_recall(["A", "X"], ["A", "B"])
        assert result == 0.5

    def test_empty_ground_truth(self) -> None:
        assert compute_citation_recall(["A"], []) == 1.0

    def test_empty_result(self) -> None:
        assert compute_citation_recall([], ["A", "B"]) == 0.0


class TestFaithfulness:
    def test_grounded_answer(self) -> None:
        answer = "The model uses attention mechanisms for sequence processing."
        context = ["The transformer model uses attention mechanisms to process sequences in parallel."]
        score = compute_faithfulness(answer, context)
        assert score > 0.5

    def test_ungrounded_answer(self) -> None:
        answer = "Quantum computing enables faster protein folding simulations."
        context = ["RAG combines retrieval with text generation."]
        score = compute_faithfulness(answer, context)
        assert score < 0.5


class TestEvaluateAnswer:
    def test_full_evaluation(self) -> None:
        question = BenchmarkQuestion(
            id="Q01",
            question="What is retrieval-augmented generation?",
            requires_hops=1,
            ground_truth_citations=["2005.14165"],
            ground_truth_answer_summary="RAG combines retrieval with generation.",
        )

        result = evaluate_answer(
            question=question,
            answer="RAG combines retrieval with generation for knowledge-intensive tasks.",
            result_citations=["2005.14165"],
            context_texts=["RAG combines retrieval and generation."],
            latency_ms=500.0,
            token_cost=0.02,
            mode="graph_augmented",
        )

        assert isinstance(result, EvalResult)
        assert result.citation_recall == 1.0
        assert result.question_id == "Q01"
        assert result.mode == "graph_augmented"
        assert result.faithfulness >= 0.0
        assert result.answer_relevancy >= 0.0
