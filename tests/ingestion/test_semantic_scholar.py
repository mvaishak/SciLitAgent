"""Tests for the Semantic Scholar API client."""

import logging
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest

from src.ingestion.semantic_scholar import (
    SemanticScholarPaper,
    get_references,
    resolve_arxiv_id,
)


def _make_mock_response(
    status: int = 200,
    json_data: dict | None = None,
    headers: dict | None = None,
) -> MagicMock:
    """Create a mock aiohttp response as an async context manager."""
    resp = AsyncMock()
    resp.status = status
    resp.json = AsyncMock(return_value=json_data or {})
    resp.headers = headers or {}
    resp.raise_for_status = MagicMock()
    if status >= 400:
        resp.raise_for_status.side_effect = aiohttp.ClientResponseError(
            request_info=MagicMock(),
            history=(),
            status=status,
            message=f"HTTP {status}",
        )
    return resp


def _make_session(*responses: MagicMock) -> MagicMock:
    """Create a mock aiohttp.ClientSession whose .get() yields responses in order."""
    session = MagicMock(spec=aiohttp.ClientSession)
    call_list = list(responses)

    ctx_managers = []
    for r in call_list:
        cm = AsyncMock()
        cm.__aenter__ = AsyncMock(return_value=r)
        cm.__aexit__ = AsyncMock(return_value=False)
        ctx_managers.append(cm)

    session.get = MagicMock(side_effect=ctx_managers)
    return session


REFERENCES_PAYLOAD = {
    "data": [
        {
            "citedPaper": {
                "paperId": "abc123",
                "externalIds": {"ArXiv": "2005.11401"},
                "title": "Paper A",
                "year": 2020,
                "referenceCount": 42,
            }
        },
        {
            "citedPaper": {
                "paperId": "def456",
                "externalIds": {"ArXiv": "2112.09118"},
                "title": "Paper B",
                "year": 2021,
                "referenceCount": 30,
            }
        },
        {
            "citedPaper": {
                "paperId": "ghi789",
                "externalIds": {"DOI": "10.1234/foo"},
                "title": "Paper C",
                "year": 2019,
                "referenceCount": 15,
            }
        },
    ]
}


async def test_get_references_returns_parsed_papers() -> None:
    resp = _make_mock_response(status=200, json_data=REFERENCES_PAYLOAD)
    session = _make_session(resp)

    results = await get_references("arXiv:2005.14165", session)

    assert len(results) == 3
    assert all(isinstance(r, SemanticScholarPaper) for r in results)
    assert results[0].arxiv_id == "2005.11401"
    assert results[1].arxiv_id == "2112.09118"
    assert results[2].arxiv_id is None


async def test_get_references_retries_on_429(caplog: pytest.LogCaptureFixture) -> None:
    resp_429 = _make_mock_response(status=429)
    resp_200 = _make_mock_response(
        status=200,
        json_data={
            "data": [
                {
                    "citedPaper": {
                        "paperId": "abc123",
                        "externalIds": {"ArXiv": "1234.56789"},
                        "title": "Only Paper",
                        "year": 2023,
                        "referenceCount": 5,
                    }
                }
            ]
        },
    )
    session = _make_session(resp_429, resp_200)

    with caplog.at_level(logging.WARNING):
        results = await get_references("arXiv:2005.14165", session)

    assert len(results) == 1
    assert session.get.call_count == 2
    assert any("2005.14165" in record.message for record in caplog.records)


async def test_get_references_raises_after_3_failures() -> None:
    resp_500_1 = _make_mock_response(status=500)
    resp_500_2 = _make_mock_response(status=500)
    resp_500_3 = _make_mock_response(status=500)
    session = _make_session(resp_500_1, resp_500_2, resp_500_3)

    with pytest.raises(Exception):
        await get_references("arXiv:2005.14165", session)


async def test_resolve_arxiv_id_returns_id_when_present() -> None:
    resp = _make_mock_response(
        status=200,
        json_data={"externalIds": {"ArXiv": "2005.11401"}},
    )
    session = _make_session(resp)

    result = await resolve_arxiv_id("abc123", session)

    assert result == "2005.11401"


async def test_resolve_arxiv_id_returns_none_when_absent() -> None:
    resp = _make_mock_response(
        status=200,
        json_data={"externalIds": {"DOI": "10.xxx"}},
    )
    session = _make_session(resp)

    result = await resolve_arxiv_id("abc123", session)

    assert result is None


@pytest.mark.integration
async def test_live_get_references() -> None:
    async with aiohttp.ClientSession() as session:
        results = await get_references("arXiv:2005.14165", session)
    assert len(results) >= 10
    assert all(isinstance(r, SemanticScholarPaper) for r in results)
