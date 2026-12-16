"""Tests for centralized LLM configuration (src.llm_config)."""

from unittest.mock import patch

import pytest

from src.llm_config import (
    get_async_client,
    get_base_url,
    get_model_id,
    get_provider,
    get_sync_client,
)


class TestLLMConfig:
    def test_default_provider_is_openai(self) -> None:
        import importlib
        import os
        from src import llm_config

        original = os.environ.pop("LLM_PROVIDER", None)
        try:
            importlib.reload(llm_config)
            assert llm_config._PROVIDER == "openai"
        finally:
            if original is not None:
                os.environ["LLM_PROVIDER"] = original
            importlib.reload(llm_config)

    def test_get_provider_openai(self) -> None:
        with patch("src.llm_config._PROVIDER", "openai"):
            assert get_provider() == "openai"

    def test_get_provider_local(self) -> None:
        with patch("src.llm_config._PROVIDER", "local"):
            assert get_provider() == "local"

    def test_get_base_url(self) -> None:
        with patch("src.llm_config._LOCAL_BASE_URL", "http://127.0.0.1:1234/v1"):
            assert get_base_url() == "http://127.0.0.1:1234/v1"

    def test_get_model_id_synthesis_openai(self) -> None:
        with patch("src.llm_config._PROVIDER", "openai"):
            model = get_model_id("synthesis")
            assert model == "gpt-4o"

    def test_get_model_id_entity_extraction_openai(self) -> None:
        with patch("src.llm_config._PROVIDER", "openai"):
            model = get_model_id("entity_extraction")
            assert model == "gpt-4o-mini"

    def test_get_model_id_equation_annotation_openai(self) -> None:
        with patch("src.llm_config._PROVIDER", "openai"):
            model = get_model_id("equation_annotation")
            assert model == "gpt-4o-mini"

    def test_get_model_id_synthesis_local(self) -> None:
        with patch("src.llm_config._PROVIDER", "local"):
            with patch("src.llm_config._LOCAL_MODELS", {
                "synthesis": "qwen/qwen3.5-9b",
                "entity_extraction": "qwen/qwen3.5-9b",
                "equation_annotation": "qwen/qwen3.5-9b",
            }):
                model = get_model_id("synthesis")
                assert model == "qwen/qwen3.5-9b"

    def test_get_async_client_openai(self) -> None:
        with patch("src.llm_config._PROVIDER", "openai"):
            with patch("openai.AsyncOpenAI") as mock_openai:
                get_async_client()
                # Should call with no special args
                mock_openai.assert_called_once_with()

    def test_get_async_client_local(self) -> None:
        with patch("src.llm_config._PROVIDER", "local"):
            with patch("src.llm_config._LOCAL_BASE_URL", "http://127.0.0.1:1234/v1"):
                with patch("openai.AsyncOpenAI") as mock_openai:
                    get_async_client()
                    # Should call with api_key and base_url
                    mock_openai.assert_called_once_with(
                        api_key="not-needed",
                        base_url="http://127.0.0.1:1234/v1",
                    )

    def test_get_sync_client_openai(self) -> None:
        with patch("src.llm_config._PROVIDER", "openai"):
            with patch("openai.OpenAI") as mock_openai:
                get_sync_client()
                # Should call with no special args
                mock_openai.assert_called_once_with()

    def test_get_sync_client_local(self) -> None:
        with patch("src.llm_config._PROVIDER", "local"):
            with patch("src.llm_config._LOCAL_BASE_URL", "http://127.0.0.1:1234/v1"):
                with patch("openai.OpenAI") as mock_openai:
                    get_sync_client()
                    # Should call with api_key and base_url
                    mock_openai.assert_called_once_with(
                        api_key="not-needed",
                        base_url="http://127.0.0.1:1234/v1",
                    )

    def test_custom_local_model_ids(self) -> None:
        """Test that custom model IDs can be used for different tasks."""
        with patch("src.llm_config._PROVIDER", "local"):
            with patch("src.llm_config._LOCAL_MODELS", {
                "synthesis": "mistral-7b",
                "entity_extraction": "qwen/qwen3.5-9b",
                "equation_annotation": "neural-chat",
            }):
                assert get_model_id("synthesis") == "mistral-7b"
                assert get_model_id("entity_extraction") == "qwen/qwen3.5-9b"
                assert get_model_id("equation_annotation") == "neural-chat"
