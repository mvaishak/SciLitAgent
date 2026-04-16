"""Tests for synthesis agent (M3-T03)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agents.synthesis_agent import AttributedClaim, SynthesisAgent, SynthesisResult
from src.chunking.chunker import Chunk
from src.retrieval.vector_retrieval_agent import PipelineState
from src.retrieval.vector_store import ScoredChunk


def _make_state_with_chunks() -> PipelineState:
    chunks = [
        ScoredChunk(
            chunk=Chunk(
                chunk_id=f"c{i}", arxiv_id=f"paper_{i}",
                chunk_type="prose",
                text=f"Paper {i} presents results on retrieval-augmented generation. "
                     f"The model achieves strong performance on multiple benchmarks.",
                latex_source=None, section_heading="Results",
                char_offset=0, metadata={},
            ),
            score=0.9 - i * 0.1,
        )
        for i in range(3)
    ]
    return PipelineState(
        query="What is retrieval-augmented generation?",
        retrieved_chunks=chunks,
        seed_paper_ids=["paper_0", "paper_1", "paper_2"],
    )


def _mock_openai_client(answer: str = "RAG combines retrieval with generation. Paper paper_0 introduced the framework. It achieves strong benchmark results.") -> AsyncMock:
    client = AsyncMock()
    choice = MagicMock()
    choice.message.content = answer
    response = MagicMock()
    response.choices = [choice]
    client.chat.completions.create = AsyncMock(return_value=response)
    return client


class TestSynthesisAgent:
    def test_produces_synthesis_result(self) -> None:
        client = _mock_openai_client()
        agent = SynthesisAgent(client=client)
        state = _make_state_with_chunks()

        result_state = asyncio.run(agent.synthesize(state))

        assert result_state.synthesis_result is not None
        sr = SynthesisResult.model_validate(result_state.synthesis_result)
        assert len(sr.answer) > 0

    def test_attributed_claims_present(self) -> None:
        client = _mock_openai_client()
        agent = SynthesisAgent(client=client)
        state = _make_state_with_chunks()

        result_state = asyncio.run(agent.synthesize(state))
        sr = SynthesisResult.model_validate(result_state.synthesis_result)

        assert len(sr.claims) >= 2

    def test_handles_api_error(self) -> None:
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(side_effect=Exception("API down"))
        agent = SynthesisAgent(client=client)
        state = _make_state_with_chunks()

        result_state = asyncio.run(agent.synthesize(state))

        assert result_state.synthesis_result is not None
        sr = SynthesisResult.model_validate(result_state.synthesis_result)
        assert "failed" in sr.answer.lower()

    def test_synthesis_result_model(self) -> None:
        result = SynthesisResult(
            answer="RAG is a framework for combining retrieval with generation.",
            claims=[
                AttributedClaim(
                    claim_text="RAG combines retrieval with generation.",
                    source="[Lewis, 2020, Section 1]",
                    arxiv_id="2005.14165",
                ),
            ],
            contradictions_flagged=[],
            out_of_corpus_detected=False,
        )
        data = result.model_dump()
        assert data["answer"].startswith("RAG")
        assert len(data["claims"]) == 1
