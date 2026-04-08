"""Semantic Scholar API client for fetching paper references and metadata."""

import asyncio
import logging
import os

import aiohttp
from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

S2_API_BASE = "https://api.semanticscholar.org/graph/v1/paper"
_MAX_RETRIES = 3
_BACKOFF_SECONDS = [1, 2, 4]
_RATE_LIMIT_SLEEP = 60


class SemanticScholarPaper(BaseModel):
    model_config = ConfigDict(strict=True)

    s2_id: str
    arxiv_id: str | None
    title: str
    year: int | None
    reference_count: int


def _build_headers() -> dict[str, str]:
    api_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    if api_key:
        return {"x-api-key": api_key}
    return {}


async def _request_with_retry(
    session: aiohttp.ClientSession,
    url: str,
    params: dict[str, str],
    context_id: str,
) -> dict:  # noqa: ANN401 — S2 API returns untyped JSON
    """Make a GET request with retry logic for 429 and 5xx responses."""
    headers = _build_headers()

    for attempt in range(1, _MAX_RETRIES + 1):
        async with session.get(url, params=params, headers=headers) as resp:
            if resp.status == 200:
                return await resp.json()

            # Check rate-limit header
            remaining = resp.headers.get("x-ratelimit-remaining")
            if remaining is not None and int(remaining) == 0:
                logger.warning(
                    "Rate limit exhausted for paper_id=%s, sleeping %ds",
                    context_id,
                    _RATE_LIMIT_SLEEP,
                )
                await asyncio.sleep(_RATE_LIMIT_SLEEP)

            if resp.status == 429 or resp.status >= 500:
                logger.warning(
                    "Retryable HTTP %d for paper_id=%s (attempt %d/%d)",
                    resp.status,
                    context_id,
                    attempt,
                    _MAX_RETRIES,
                )
                if attempt < _MAX_RETRIES:
                    await asyncio.sleep(_BACKOFF_SECONDS[attempt - 1])
                    continue

            # Non-retryable error or final attempt exhausted
            resp.raise_for_status()

    raise aiohttp.ClientResponseError(
        request_info=aiohttp.RequestInfo(
            url=url,  # type: ignore[arg-type]
            method="GET",
            headers=headers,  # type: ignore[arg-type]
            real_url=url,  # type: ignore[arg-type]
        ),
        history=(),
        status=500,
        message=f"All {_MAX_RETRIES} retries exhausted for paper_id={context_id}",
    )


def _parse_paper(cited_paper: dict) -> SemanticScholarPaper | None:  # noqa: ANN401
    """Parse a single paper dict from the S2 references response."""
    if not cited_paper:
        return None
    external_ids = cited_paper.get("externalIds") or {}
    return SemanticScholarPaper(
        s2_id=cited_paper.get("paperId") or "",
        arxiv_id=external_ids.get("ArXiv"),
        title=cited_paper.get("title") or "",
        year=cited_paper.get("year"),
        reference_count=cited_paper.get("referenceCount") or 0,
    )


async def get_references(
    paper_id: str,
    session: aiohttp.ClientSession,
) -> list[SemanticScholarPaper]:
    """Fetch the reference list for a paper from the Semantic Scholar API.

    paper_id may be an S2 paper ID or an arXiv ID in the format "arXiv:2005.11401".
    """
    url = f"{S2_API_BASE}/{paper_id}/references"
    params = {"fields": "paperId,externalIds,title,year,referenceCount"}

    data = await _request_with_retry(session, url, params, paper_id)

    results: list[SemanticScholarPaper] = []
    for entry in data.get("data", []):
        cited_paper = entry.get("citedPaper")
        if cited_paper:
            paper = _parse_paper(cited_paper)
            if paper:
                results.append(paper)

    return results


async def resolve_arxiv_id(
    s2_paper_id: str,
    session: aiohttp.ClientSession,
) -> str | None:
    """Return the arXiv ID for a given S2 paper ID, or None if unavailable."""
    url = f"{S2_API_BASE}/{s2_paper_id}"
    params = {"fields": "externalIds"}

    data = await _request_with_retry(session, url, params, s2_paper_id)

    external_ids = data.get("externalIds") or {}
    return external_ids.get("ArXiv")
