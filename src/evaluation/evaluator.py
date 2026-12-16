"""Evaluation framework for faithfulness and citation recall.

M3-T06: RAGAS-inspired faithfulness + custom citation recall + relevancy.
"""

import logging
import time
from pathlib import Path

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)


class BenchmarkQuestion(BaseModel):
    """A benchmark question with ground truth."""

    model_config = ConfigDict(strict=True)

    id: str
    query: str = Field(validation_alias=AliasChoices("query", "question"))
    ground_truth_citations: list[str]
    ground_truth_answer_summary: str
    year: int | None = None


class EvalResult(BaseModel):
    """Evaluation result for a single question."""

    model_config = ConfigDict(strict=True)

    question_id: str
    faithfulness: float
    citation_recall: float
    answer_relevancy: float
    latency_ms: float
    token_cost: float
    mode: str


def compute_citation_recall(
    result_citations: list[str],
    ground_truth_citations: list[str],
) -> float:
    """Compute citation recall: |result ∩ ground_truth| / |ground_truth|."""
    if not ground_truth_citations:
        return 1.0
    result_set = set(result_citations)
    gt_set = set(ground_truth_citations)
    intersection = result_set & gt_set
    return len(intersection) / len(gt_set)


def compute_faithfulness(
    answer: str,
    context_texts: list[str],
) -> float:
    """Estimate faithfulness as proportion of answer sentences grounded in context.

    Simple heuristic: for each sentence in the answer, check if key terms
    appear in the context. Full RAGAS faithfulness would use LLM judgment.
    """
    import re
    sentences = re.split(r"(?<=[.!?])\s+", answer)
    if not sentences:
        return 0.0

    context_joined = " ".join(context_texts).lower()
    grounded = 0

    for sentence in sentences:
        words = sentence.lower().split()
        # Check if at least 30% of significant words appear in context
        significant = [w for w in words if len(w) > 3]
        if not significant:
            grounded += 1
            continue
        matches = sum(1 for w in significant if w in context_joined)
        if matches / len(significant) >= 0.3:
            grounded += 1

    return grounded / len(sentences)


def compute_answer_relevancy(
    answer: str,
    question: str,
) -> float:
    """Estimate answer relevancy using keyword overlap.

    Simple heuristic: check how many question keywords appear in answer.
    Full DeepEval would use LLM judgment.
    """
    q_words = set(question.lower().split())
    a_words = set(answer.lower().split())
    # Remove stop words
    stop = {"the", "a", "an", "is", "are", "was", "were", "what", "how", "does", "do", "in", "on", "of", "for", "to", "and", "or"}
    q_significant = q_words - stop
    if not q_significant:
        return 1.0
    overlap = q_significant & a_words
    return len(overlap) / len(q_significant)


def evaluate_answer(
    question: BenchmarkQuestion,
    answer: str,
    result_citations: list[str],
    context_texts: list[str],
    latency_ms: float,
    token_cost: float,
    mode: str,
) -> EvalResult:
    """Evaluate a synthesis answer against ground truth."""
    citation_recall = compute_citation_recall(
        result_citations,
        question.ground_truth_citations,
    )

    faithfulness = compute_faithfulness(answer, context_texts)
    answer_relevancy = compute_answer_relevancy(answer, question.query)

    return EvalResult(
        question_id=question.id,
        faithfulness=round(faithfulness, 4),
        citation_recall=round(citation_recall, 4),
        answer_relevancy=round(answer_relevancy, 4),
        latency_ms=round(latency_ms, 1),
        token_cost=round(token_cost, 6),
        mode=mode,
    )
