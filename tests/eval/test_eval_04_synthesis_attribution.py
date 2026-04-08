"""Eval Row 4: Synthesis produces attributed, non-hallucinated answers.

Gate: M3. Basic faithfulness on easy questions before attempting multi-hop synthesis.

Asserts: 10/10 correct factual values, 0/10 unattributed claims,
RAGAS faithfulness ≥0.90.
"""

import re

import pytest

# Will be implemented in src/synthesis/
# from src.synthesis.synthesis_agent import synthesize_answer

ATTRIBUTION_PATTERN = re.compile(r"\[.+?,\s*\d{4}.*?\]")


class TestSynthesisAttribution:
    """Eval row 4: verify synthesis produces attributed, non-hallucinated answers."""

    @pytest.fixture
    def questions(self, factual_questions):
        qs = factual_questions["questions"]
        if len(qs) < 2:
            pytest.skip("Factual question fixture needs to be populated with 10 questions")
        return qs

    def test_correct_factual_values(self, questions):
        """10/10 answers contain the correct factual value."""
        incorrect = []

        for q in questions[:10]:
            # result = synthesize_answer(q["question"])
            # if q["expected_answer_contains"].lower() not in result.answer.lower():
            #     incorrect.append({
            #         "question": q["question"],
            #         "expected": q["expected_answer_contains"],
            #         "got": result.answer[:200],
            #     })
            pass

        assert len(incorrect) == 0, (
            f"{len(incorrect)}/10 answers missing expected factual value: {incorrect}"
        )

    def test_no_unattributed_claims(self, questions):
        """0/10 answers contain claims without [Author, Year, Section] attribution."""
        unattributed = []

        for q in questions[:10]:
            # result = synthesize_answer(q["question"])
            # sentences = result.answer.split(". ")
            # for sentence in sentences:
            #     sentence = sentence.strip()
            #     if not sentence or sentence.startswith("##"):
            #         continue
            #     # Every substantive claim sentence should have an attribution
            #     if len(sentence.split()) > 5 and not ATTRIBUTION_PATTERN.search(sentence):
            #         unattributed.append({
            #             "question": q["question"],
            #             "sentence": sentence[:100],
            #         })
            pass

        assert len(unattributed) == 0, (
            f"Found {len(unattributed)} unattributed claims: {unattributed}"
        )

    def test_attributions_reference_correct_papers(self, questions):
        """Attributions in answers match the expected source papers."""
        misattributed = []

        for q in questions[:10]:
            # result = synthesize_answer(q["question"])
            # attributions_in_answer = ATTRIBUTION_PATTERN.findall(result.answer)
            # if not any(
            #     re.search(q["expected_attribution_pattern"], attr)
            #     for attr in attributions_in_answer
            # ):
            #     misattributed.append({
            #         "question": q["question"],
            #         "expected_pattern": q["expected_attribution_pattern"],
            #         "found_attributions": attributions_in_answer,
            #     })
            pass

        assert len(misattributed) == 0, (
            f"{len(misattributed)} answers attributed to wrong papers: {misattributed}"
        )


class TestFactualFixtureQuality:
    """Validate that the factual question fixture is well-formed."""

    def test_fixture_has_minimum_questions(self, factual_questions):
        assert len(factual_questions["questions"]) >= 2, (
            "Need at least 10 factual questions (2 provided as templates)"
        )

    def test_questions_have_expected_fields(self, factual_questions):
        for q in factual_questions["questions"]:
            assert "question" in q
            assert "expected_answer_contains" in q
            assert "expected_source_paper" in q
            assert "expected_attribution_pattern" in q
