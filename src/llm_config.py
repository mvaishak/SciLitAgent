"""Centralized LLM configuration and client management.

Supports both OpenAI and local OpenAI-compatible endpoints (e.g., LM Studio).
Configuration via environment variables for seamless switching.
"""

import logging
import os

logger = logging.getLogger(__name__)

# Global configuration
_PROVIDER = os.environ.get("LLM_PROVIDER", "openai")  # "openai" or "local"
_LOCAL_BASE_URL = os.environ.get("LOCAL_LLM_BASE_URL", "http://127.0.0.1:1234/v1")

# Model configurations
_OPENAI_MODELS = {
    "synthesis": "gpt-4o",
    "entity_extraction": "gpt-4o-mini",
    "equation_annotation": "gpt-4o-mini",
}

_LOCAL_MODELS = {
    "synthesis": os.environ.get("LOCAL_SYNTHESIS_MODEL", "qwen/qwen3.5-9b"),
    "entity_extraction": os.environ.get("LOCAL_ENTITY_EXTRACTION_MODEL", "qwen/qwen3.5-9b"),
    "equation_annotation": os.environ.get("LOCAL_ANNOTATION_MODEL_ID", "qwen/qwen3.5-9b"),
}


def get_provider() -> str:
    """Get the current LLM provider ('openai' or 'local')."""
    return _PROVIDER


def get_base_url() -> str:
    """Get the local LLM base URL."""
    return _LOCAL_BASE_URL


def get_model_id(task: str) -> str:
    """Get the model ID for a specific task.

    Args:
        task: One of 'synthesis', 'entity_extraction', 'equation_annotation'

    Returns:
        Model ID/name appropriate for the configured provider.
    """
    if _PROVIDER == "local":
        model = _LOCAL_MODELS.get(task, _LOCAL_MODELS["synthesis"])
        logger.debug("Using local model for %s: %s", task, model)
        return model
    else:
        model = _OPENAI_MODELS.get(task, _OPENAI_MODELS["synthesis"])
        logger.debug("Using OpenAI model for %s: %s", task, model)
        return model


def get_async_client() -> "openai.AsyncOpenAI":  # type: ignore[name-defined]  # noqa: F821
    """Create an async OpenAI or local-compatible client."""
    import openai

    if _PROVIDER == "local":
        logger.info("Creating local LLM client: %s", _LOCAL_BASE_URL)
        return openai.AsyncOpenAI(
            api_key="not-needed",
            base_url=_LOCAL_BASE_URL,
        )
    else:
        logger.info("Creating OpenAI client")
        return openai.AsyncOpenAI()


def get_sync_client() -> "openai.OpenAI":  # type: ignore[name-defined]  # noqa: F821
    """Create a sync OpenAI or local-compatible client."""
    import openai

    if _PROVIDER == "local":
        logger.info("Creating local LLM client (sync): %s", _LOCAL_BASE_URL)
        return openai.OpenAI(
            api_key="not-needed",
            base_url=_LOCAL_BASE_URL,
        )
    else:
        logger.info("Creating OpenAI client (sync)")
        return openai.OpenAI()


def log_config() -> None:
    """Log the current LLM configuration."""
    logger.info("LLM Configuration:")
    logger.info("  Provider: %s", _PROVIDER)
    if _PROVIDER == "local":
        logger.info("  Base URL: %s", _LOCAL_BASE_URL)
        logger.info("  Models: synthesis=%s, entity_extraction=%s, annotation=%s",
                    _LOCAL_MODELS["synthesis"],
                    _LOCAL_MODELS["entity_extraction"],
                    _LOCAL_MODELS["equation_annotation"])
    else:
        logger.info("  Models: synthesis=%s, entity_extraction=%s, annotation=%s",
                    _OPENAI_MODELS["synthesis"],
                    _OPENAI_MODELS["entity_extraction"],
                    _OPENAI_MODELS["equation_annotation"])
