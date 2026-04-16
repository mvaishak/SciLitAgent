"""Tests for equation annotation with configurable model (M1-T09)."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.chunking.chunker import Chunk
from src.chunking.equation_annotator import annotate_equations, _cache_key, _get_client, _get_model_name


def _make_equation_chunk(
    chunk_id: str = "2005.14165_equation_block_0",
    latex_source: str = r"\text{softmax}(QK^T / \sqrt{d_k})V",
    text: str = "The attention function computes a weighted sum.",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        arxiv_id="2005.14165",
        chunk_type="equation_block",
        text=text,
        latex_source=latex_source,
        section_heading="Model",
        char_offset=0,
        metadata={},
    )


def _make_prose_chunk() -> Chunk:
    return Chunk(
        chunk_id="2005.14165_prose_0",
        arxiv_id="2005.14165",
        chunk_type="prose",
        text="This is prose text that should not be annotated.",
        latex_source=None,
        section_heading="Introduction",
        char_offset=0,
        metadata={},
    )


def _mock_openai_client(annotation: str = "This equation computes scaled dot-product attention, normalizing query-key similarity scores with softmax to weight values.") -> AsyncMock:
    client = AsyncMock()
    choice = MagicMock()
    choice.message.content = annotation
    response = MagicMock()
    response.choices = [choice]
    client.chat.completions.create = AsyncMock(return_value=response)
    return client


class TestAnnotateEquations:
    def test_annotates_equation_chunk(self, tmp_path: Path) -> None:
        client = _mock_openai_client()
        chunks = [_make_equation_chunk()]

        with patch("src.chunking.equation_annotator._CACHE_PATH", tmp_path / "cache.json"):
            result = asyncio.run(annotate_equations(chunks, client=client))

        assert len(result) == 1
        assert result[0].annotation is not None
        assert len(result[0].annotation) > 0

    def test_annotation_contains_meaningful_text(self, tmp_path: Path) -> None:
        annotation = "This equation computes the softmax probability distribution."
        client = _mock_openai_client(annotation)
        chunks = [_make_equation_chunk()]

        with patch("src.chunking.equation_annotator._CACHE_PATH", tmp_path / "cache.json"):
            result = asyncio.run(annotate_equations(chunks, client=client))

        assert "softmax" in result[0].annotation
        assert "probability" in result[0].annotation

    def test_prose_chunks_unchanged(self, tmp_path: Path) -> None:
        client = _mock_openai_client()
        prose = _make_prose_chunk()
        eq = _make_equation_chunk()
        chunks = [prose, eq]

        with patch("src.chunking.equation_annotator._CACHE_PATH", tmp_path / "cache.json"):
            result = asyncio.run(annotate_equations(chunks, client=client))

        prose_result = next(c for c in result if c.chunk_type == "prose")
        assert prose_result.annotation is None

    def test_embeddable_text_updated(self, tmp_path: Path) -> None:
        annotation = "Scaled dot-product attention."
        client = _mock_openai_client(annotation)
        chunks = [_make_equation_chunk()]

        with patch("src.chunking.equation_annotator._CACHE_PATH", tmp_path / "cache.json"):
            result = asyncio.run(annotate_equations(chunks, client=client))

        # text should now be "{annotation} [LaTeX: {source}]"
        assert "[LaTeX:" in result[0].text
        assert annotation in result[0].text

    def test_cache_prevents_second_api_call(self, tmp_path: Path) -> None:
        cache_path = tmp_path / "annotation_cache.json"
        client = _mock_openai_client("Cached annotation.")
        chunks = [_make_equation_chunk()]

        with patch("src.chunking.equation_annotator._CACHE_PATH", cache_path):
            # First call — makes API call
            asyncio.run(annotate_equations(chunks, client=client))
            assert client.chat.completions.create.call_count == 1

            # Reset chunks for second call
            chunks2 = [_make_equation_chunk()]
            client2 = _mock_openai_client("Should not be used.")

            # Second call — should use cache
            asyncio.run(annotate_equations(chunks2, client=client2))
            assert client2.chat.completions.create.call_count == 0

        # Verify cache file exists
        assert cache_path.exists()
        cache_data = json.loads(cache_path.read_text())
        assert len(cache_data) > 0

    def test_handles_empty_chunk_list(self) -> None:
        client = _mock_openai_client()
        result = asyncio.run(annotate_equations([], client=client))
        assert result == []
        assert client.chat.completions.create.call_count == 0

    def test_handles_api_error_gracefully(self, tmp_path: Path) -> None:
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(
            side_effect=Exception("API error"),
        )
        chunks = [_make_equation_chunk()]

        with patch("src.chunking.equation_annotator._CACHE_PATH", tmp_path / "cache.json"):
            result = asyncio.run(annotate_equations(chunks, client=client))

        assert len(result) == 1
        # Should not crash; annotation should be empty string
        assert result[0].annotation == ""

    def test_multiple_equations_batched(self, tmp_path: Path) -> None:
        client = _mock_openai_client("Annotation.")
        chunks = [
            _make_equation_chunk(chunk_id=f"eq_{i}", latex_source=f"x_{i} = {i}")
            for i in range(5)
        ]

        with patch("src.chunking.equation_annotator._CACHE_PATH", tmp_path / "cache.json"):
            result = asyncio.run(annotate_equations(chunks, batch_size=3, client=client))

        assert len(result) == 5
        assert client.chat.completions.create.call_count == 5
        for chunk in result:
            assert chunk.annotation is not None


class TestModelSelection:
    """Tests for OpenAI vs local model provider selection."""

    def test_get_model_name_openai_default(self) -> None:
        with patch.dict("os.environ", {}, clear=False):
            # Clear the ANNOTATION_MODEL_PROVIDER if set
            import os
            os.environ.pop("ANNOTATION_MODEL_PROVIDER", None)
            # Reimport to get defaults
            from src.chunking import equation_annotator
            # Use the default _OPENAI_MODEL
            assert equation_annotator._OPENAI_MODEL == "gpt-4o-mini"

    def test_get_model_name_openai_explicit(self) -> None:
        with patch("src.chunking.equation_annotator._PROVIDER", "openai"):
            name = _get_model_name()
            assert name == "gpt-4o-mini"

    def test_get_model_name_local_custom(self) -> None:
        with patch("src.chunking.equation_annotator._PROVIDER", "local"):
            with patch("src.chunking.equation_annotator._LOCAL_MODEL_ID", "qwen/qwen3.5-9b"):
                name = _get_model_name()
                assert name == "qwen/qwen3.5-9b"

    def test_client_creation_openai(self) -> None:
        with patch("src.chunking.equation_annotator._PROVIDER", "openai"):
            with patch("openai.AsyncOpenAI") as mock_openai_class:
                client = _get_client()
                # OpenAI client should be created with default args
                mock_openai_class.assert_called_once()
                call_kwargs = mock_openai_class.call_args[1]
                # Should not have base_url or api_key specified (uses defaults)
                assert call_kwargs == {}

    def test_client_creation_local(self) -> None:
        with patch("src.chunking.equation_annotator._PROVIDER", "local"):
            with patch("src.chunking.equation_annotator._LOCAL_BASE_URL", "http://127.0.0.1:1234/v1"):
                with patch("openai.AsyncOpenAI") as mock_openai_class:
                    client = _get_client()
                    # Local client should be created with base_url
                    mock_openai_class.assert_called_once()
                    call_kwargs = mock_openai_class.call_args[1]
                    assert call_kwargs["base_url"] == "http://127.0.0.1:1234/v1"
                    assert call_kwargs["api_key"] == "not-needed"

    def test_local_model_annotation(self, tmp_path: Path) -> None:
        """Test annotation using local model (mocked)."""
        client = _mock_openai_client("Local model annotation result.")
        chunks = [_make_equation_chunk()]

        with patch("src.chunking.equation_annotator._PROVIDER", "local"):
            with patch("src.chunking.equation_annotator._LOCAL_MODEL_ID", "qwen/qwen3.5-9b"):
                with patch("src.chunking.equation_annotator._CACHE_PATH", tmp_path / "cache.json"):
                    result = asyncio.run(annotate_equations(chunks, client=client))

        assert len(result) == 1
        assert result[0].annotation == "Local model annotation result."
        # Verify the API was called with the local model ID
        call_args = client.chat.completions.create.call_args
        assert call_args[1]["model"] == "qwen/qwen3.5-9b"