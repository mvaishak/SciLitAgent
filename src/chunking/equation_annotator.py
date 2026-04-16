"""Equation annotation with configurable model (OpenAI or local).

M1-T09: Adds natural-language annotation to equation chunks so they can
be meaningfully embedded alongside prose text.

Supports:
- OpenAI gpt-4o-mini (default)
- Local OpenAI-compatible endpoint (e.g., LM Studio)
"""

import hashlib
import json
import logging
import os
from pathlib import Path

from src.chunking.chunker import Chunk

logger = logging.getLogger(__name__)

# Configuration: read from environment or use defaults
_PROVIDER = os.environ.get("ANNOTATION_MODEL_PROVIDER", "openai")  # "openai" or "local"
_OPENAI_MODEL = "gpt-4o-mini"
_LOCAL_BASE_URL = os.environ.get("LOCAL_ANNOTATION_BASE_URL", "http://127.0.0.1:1234/v1")
_LOCAL_MODEL_ID = os.environ.get("LOCAL_ANNOTATION_MODEL_ID", "qwen/qwen3.5-9b")

_CACHE_PATH = Path("data/annotation_cache.json")
_SYSTEM_PROMPT = (
    "You are a scientific writing assistant. "
    "Describe in one sentence what this equation represents "
    "in the context of machine learning research."
)


def _cache_key(text: str) -> str:
    """SHA-256 hash of input text for cache keying."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _get_client() -> "openai.AsyncOpenAI":  # type: ignore[name-defined]  # noqa: F821
    """Create an OpenAI or local-compatible client based on configuration."""
    import openai

    if _PROVIDER == "local":
        logger.info(
            "Using local annotation model: %s at %s",
            _LOCAL_MODEL_ID,
            _LOCAL_BASE_URL,
        )
        return openai.AsyncOpenAI(
            api_key="not-needed",  # LM Studio doesn't check this
            base_url=_LOCAL_BASE_URL,
        )
    else:
        logger.info("Using OpenAI annotation model: %s", _OPENAI_MODEL)
        return openai.AsyncOpenAI()


def _get_model_name() -> str:
    """Get the model name/ID for the configured provider."""
    if _PROVIDER == "local":
        return _LOCAL_MODEL_ID
    return _OPENAI_MODEL


def _load_cache() -> dict[str, str]:
    """Load annotation cache from disk."""
    if _CACHE_PATH.exists():
        try:
            return json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            logger.warning("Failed to load annotation cache, starting fresh")
    return {}


def _save_cache(cache: dict[str, str]) -> None:
    """Write annotation cache to disk."""
    _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _CACHE_PATH.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


async def _annotate_single(
    client: "openai.AsyncOpenAI",  # type: ignore[name-defined]  # noqa: F821
    latex_source: str,
    surrounding_sentence: str,
) -> str:
    """Call the annotation model (OpenAI or local) to annotate a single equation."""
    model_name = _get_model_name()
    user_prompt = (
        f"Equation: {latex_source}\n"
        f"Context: {surrounding_sentence}"
    )

    response = await client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=150,
        temperature=0.0,
    )
    return response.choices[0].message.content or ""


async def annotate_equations(
    chunks: list[Chunk],
    batch_size: int = 20,
    client: "openai.AsyncOpenAI | None" = None,  # type: ignore[name-defined]  # noqa: F821
) -> list[Chunk]:
    """Add natural-language annotations to equation chunks.

    For each equation chunk, calls the configured annotation model (OpenAI or local)
    to generate a one-sentence description. Results are cached to
    data/annotation_cache.json to avoid re-annotating on re-runs.

    Non-equation chunks are returned unchanged.

    Model selection is controlled by environment variables:
    - ANNOTATION_MODEL_PROVIDER: "openai" (default) or "local"
    - LOCAL_ANNOTATION_BASE_URL: endpoint URL (default: http://127.0.0.1:1234/v1)
    - LOCAL_ANNOTATION_MODEL_ID: model ID (default: qwen/qwen3.5-9b)

    Args:
        chunks: List of Chunk objects (mixed types).
        batch_size: Number of equations to annotate per batch.
        client: Optional OpenAI async client (created if not provided).

    Returns:
        Updated list of Chunk objects with annotations on equation chunks.
    """
    import asyncio

    if client is None:
        client = _get_client()

    cache = _load_cache()
    equation_chunks = [c for c in chunks if c.chunk_type.startswith("equation_")]

    if not equation_chunks:
        return chunks

    logger.info(
        "Annotating %d equation chunks using %s provider",
        len(equation_chunks),
        _PROVIDER,
    )

    annotated_count = 0
    cache_hit_count = 0

    for i in range(0, len(equation_chunks), batch_size):
        batch = equation_chunks[i : i + batch_size]
        tasks = []

        for chunk in batch:
            key = _cache_key(chunk.latex_source or chunk.text)
            if key in cache:
                chunk.annotation = cache[key]
                cache_hit_count += 1
            else:
                tasks.append((chunk, key))

        # Process uncached equations
        if tasks:
            results = await asyncio.gather(
                *[
                    _annotate_single(
                        client,
                        chunk.latex_source or chunk.text,
                        chunk.text,
                    )
                    for chunk, _ in tasks
                ],
                return_exceptions=True,
            )

            for (chunk, key), result in zip(tasks, results):
                if isinstance(result, Exception):
                    logger.error(
                        "Failed to annotate equation %s: %s",
                        chunk.chunk_id,
                        result,
                    )
                    chunk.annotation = ""
                else:
                    chunk.annotation = result
                    cache[key] = result
                    annotated_count += 1

    _save_cache(cache)

    logger.info(
        "Equation annotation complete: %d annotated, %d cache hits",
        annotated_count,
        cache_hit_count,
    )

    # Update embeddable text for equation chunks
    for chunk in equation_chunks:
        if chunk.annotation:
            chunk.text = f"{chunk.annotation} [LaTeX: {chunk.latex_source}]"

    return chunks
