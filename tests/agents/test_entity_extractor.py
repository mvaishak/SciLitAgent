"""Tests for entity extraction agent (M2-T03)."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.agents.entity_extractor import (
    BenchmarkClaim,
    EntityExtractionResult,
    extract_entities,
)
from src.chunking.chunker import Chunk


def _make_chunk(text: str = "GPT-4 achieves 86.4% on MMLU benchmark.") -> Chunk:
    return Chunk(
        chunk_id="test_chunk_0",
        arxiv_id="2005.14165",
        chunk_type="prose",
        text=text,
        latex_source=None,
        section_heading="Results",
        char_offset=0,
        metadata={},
    )


def _mock_instructor_result() -> EntityExtractionResult:
    return EntityExtractionResult(
        model_names=["GPT-4"],
        dataset_names=["MMLU"],
        metric_names=["accuracy"],
        benchmark_claims=[
            BenchmarkClaim(
                model_name="GPT-4",
                dataset_name="MMLU",
                metric_name="accuracy",
                value=86.4,
                unit="%",
            ),
        ],
    )


class TestExtractEntities:
    def test_returns_valid_result(self, tmp_path: Path) -> None:
        result = _mock_instructor_result()

        mock_client = AsyncMock()
        mock_patched = MagicMock()
        mock_patched.chat.completions.create = AsyncMock(return_value=result)

        mock_instructor = MagicMock()
        mock_instructor.from_openai.return_value = mock_patched

        with (
            patch("src.agents.entity_extractor._CACHE_PATH", tmp_path / "cache.json"),
            patch.dict("sys.modules", {"instructor": mock_instructor}),
        ):
            chunk = _make_chunk()
            extracted = asyncio.run(extract_entities(chunk, client=mock_client))

        assert isinstance(extracted, EntityExtractionResult)
        assert "GPT-4" in extracted.model_names
        assert "MMLU" in extracted.dataset_names
        assert len(extracted.benchmark_claims) == 1
        assert extracted.benchmark_claims[0].value == 86.4

    def test_benchmark_claim_fields(self) -> None:
        claim = BenchmarkClaim(
            model_name="GPT-4",
            dataset_name="MMLU",
            metric_name="accuracy",
            value=86.4,
            unit="%",
        )
        assert claim.model_name == "GPT-4"
        assert claim.dataset_name == "MMLU"
        assert claim.value == 86.4

    def test_empty_result_on_error(self, tmp_path: Path) -> None:
        mock_client = AsyncMock()

        mock_instructor = MagicMock()
        mock_instructor.from_openai.side_effect = Exception("API error")

        with (
            patch("src.agents.entity_extractor._CACHE_PATH", tmp_path / "cache.json"),
            patch.dict("sys.modules", {"instructor": mock_instructor}),
        ):
            chunk = _make_chunk()
            result = asyncio.run(extract_entities(chunk, client=mock_client))

        assert isinstance(result, EntityExtractionResult)
        assert result.model_names == []
        assert result.benchmark_claims == []
