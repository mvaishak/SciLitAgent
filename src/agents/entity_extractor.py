"""Entity extraction agent using GPT-4o-mini with Instructor.

M2-T03: Extracts model names, dataset names, metrics, and benchmark claims.

Uses shared LLM configuration from src.llm_config for seamless provider switching.
"""

import hashlib
import json
import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.chunking.chunker import Chunk
from src.llm_config import get_async_client, get_model_id

logger = logging.getLogger(__name__)

_CACHE_PATH = Path("data/entity_cache.json")


class BenchmarkClaim(BaseModel):
    """A specific benchmark result claim from a paper."""

    model_config = ConfigDict(strict=True)

    model_name: str
    dataset_name: str
    metric_name: str
    value: float
    unit: str | None = None


class EntityExtractionResult(BaseModel):
    """Entities and claims extracted from a chunk."""

    model_config = ConfigDict(strict=True)

    model_names: list[str]
    dataset_names: list[str]
    metric_names: list[str]
    benchmark_claims: list[BenchmarkClaim]


def _cache_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_cache() -> dict[str, dict]:  # noqa: ANN401
    if _CACHE_PATH.exists():
        try:
            return json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            logger.warning("Failed to load entity cache, starting fresh")
    return {}


def _save_cache(cache: dict[str, dict]) -> None:  # noqa: ANN401
    _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _CACHE_PATH.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


async def extract_entities(
    chunk: Chunk,
    client: "openai.AsyncOpenAI | None" = None,  # type: ignore[name-defined]  # noqa: F821
) -> EntityExtractionResult:
    """Extract entities and benchmark claims from a single chunk."""
    cache = _load_cache()
    key = _cache_key(chunk.text)

    if key in cache:
        return EntityExtractionResult.model_validate(cache[key])

    if client is None:
        client = get_async_client()

    try:
        import instructor
        patched = instructor.from_openai(client, mode=instructor.Mode.JSON_SCHEMA)
        model_name = get_model_id("entity_extraction")

        result = await patched.chat.completions.create(
            model=model_name,
            response_model=EntityExtractionResult,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract all machine learning model names, dataset names, "
                        "metric names, and specific benchmark claims from the text. "
                        "A benchmark claim has a model name, dataset name, metric name, "
                        "and a numeric value."
                    ),
                },
                {"role": "user", "content": chunk.text},
            ],
            max_tokens=500,
            temperature=0.0,
        )

        cache[key] = result.model_dump()
        _save_cache(cache)
        return result

    except Exception as exc:
        logger.error("Entity extraction failed for %s: %s", chunk.chunk_id, exc)
        return EntityExtractionResult(
            model_names=[],
            dataset_names=[],
            metric_names=[],
            benchmark_claims=[],
        )


async def extract_entities_batch(
    chunks: list[Chunk],
    batch_size: int = 10,
    client: "openai.AsyncOpenAI | None" = None,  # type: ignore[name-defined]  # noqa: F821
) -> dict[str, EntityExtractionResult]:
    """Extract entities from multiple chunks. Returns {chunk_id: result}."""
    import asyncio

    results: dict[str, EntityExtractionResult] = {}

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        batch_results = await asyncio.gather(
            *[extract_entities(c, client) for c in batch],
            return_exceptions=True,
        )

        for chunk, result in zip(batch, batch_results):
            if isinstance(result, Exception):
                logger.error("Failed for %s: %s", chunk.chunk_id, result)
                results[chunk.chunk_id] = EntityExtractionResult(
                    model_names=[], dataset_names=[], metric_names=[], benchmark_claims=[],
                )
            else:
                results[chunk.chunk_id] = result

    return results
