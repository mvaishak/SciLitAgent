"""Tests for the arXiv source downloader."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest

from src.ingestion.arxiv_downloader import (
    DownloadResult,
    download_source,
    update_manifest_source_availability,
)
from src.ingestion.seeder import ManifestEntry, SeedManifest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_GZIP_BODY = b"\x1f\x8b" + b"\x00" * 100

_ABSTRACT_HTML = (
    '<h1 class="title mathjax">Title: Test Paper</h1>'
    '<blockquote class="abstract mathjax">Abstract: Test abstract.</blockquote>'
).encode("utf-8")


def _make_response(
    status: int,
    content_type: str = "",
    body: bytes = b"",
) -> AsyncMock:
    """Build a mock aiohttp response that works as an async context manager."""
    resp = AsyncMock()
    resp.status = status
    resp.headers = {"Content-Type": content_type}
    resp.read = AsyncMock(return_value=body)
    resp.__aenter__ = AsyncMock(return_value=resp)
    resp.__aexit__ = AsyncMock(return_value=False)
    return resp


def _make_session(*responses: AsyncMock) -> MagicMock:
    """Build a mock ClientSession whose .get() returns responses in order."""
    session = MagicMock(spec=aiohttp.ClientSession)
    session.get = MagicMock(side_effect=list(responses))
    return session


def _patch_sleep(mocker) -> None:
    """Patch asyncio.sleep inside the downloader module to a no-op."""
    mocker.patch(
        "src.ingestion.arxiv_downloader.asyncio.sleep",
        new=AsyncMock(return_value=None),
    )


# ---------------------------------------------------------------------------
# Test 1 — LaTeX tar.gz available
# ---------------------------------------------------------------------------


async def test_download_returns_latex_when_tar_gz_available(mocker, tmp_path: Path) -> None:
    _patch_sleep(mocker)

    tar_response = _make_response(
        status=200,
        content_type="application/x-eprint-tar",
        body=_GZIP_BODY,
    )
    session = _make_session(tar_response)

    result = await download_source("1234.5678", tmp_path, session)

    assert result.source_type == "latex"
    assert result.path is not None
    assert result.path.name.endswith(".tar.gz")
    assert result.error is None
    assert result.path.exists()
    assert result.path.read_bytes() == _GZIP_BODY


# ---------------------------------------------------------------------------
# Test 2 — PDF response falls back to abstract
# ---------------------------------------------------------------------------


async def test_download_falls_back_to_abstract_on_pdf_response(
    mocker, tmp_path: Path
) -> None:
    _patch_sleep(mocker)

    pdf_response = _make_response(status=200, content_type="application/pdf", body=b"%PDF")
    abstract_response = _make_response(
        status=200, content_type="text/html", body=_ABSTRACT_HTML
    )
    session = _make_session(pdf_response, abstract_response)

    result = await download_source("1234.5678", tmp_path, session)

    assert result.source_type == "abstract_only"
    assert result.path is not None
    assert result.path.exists()

    saved = json.loads(result.path.read_text(encoding="utf-8"))
    assert saved["title"] == "Test Paper"
    assert saved["abstract"] == "Test abstract."
    assert result.error is None


# ---------------------------------------------------------------------------
# Test 3 — 404 falls back to abstract
# ---------------------------------------------------------------------------


async def test_download_falls_back_to_abstract_on_404(mocker, tmp_path: Path) -> None:
    _patch_sleep(mocker)

    not_found = _make_response(status=404)
    abstract_response = _make_response(
        status=200, content_type="text/html", body=_ABSTRACT_HTML
    )
    session = _make_session(not_found, abstract_response)

    result = await download_source("1234.5678", tmp_path, session)

    assert result.source_type == "abstract_only"
    assert result.error is None
    assert result.path is not None
    assert result.path.exists()


# ---------------------------------------------------------------------------
# Test 4 — 429 retry then success
# ---------------------------------------------------------------------------


async def test_download_retries_on_429_then_succeeds(mocker, tmp_path: Path) -> None:
    _patch_sleep(mocker)

    rate_limited = _make_response(status=429)
    tar_response = _make_response(
        status=200,
        content_type="application/x-eprint-tar",
        body=_GZIP_BODY,
    )
    session = _make_session(rate_limited, tar_response)

    result = await download_source("1234.5678", tmp_path, session)

    assert result.source_type == "latex"
    assert session.get.call_count == 2


# ---------------------------------------------------------------------------
# Test 5 — all source attempts fail (503), abstract succeeds
# ---------------------------------------------------------------------------


async def test_download_returns_error_after_3_source_failures(
    mocker, tmp_path: Path
) -> None:
    _patch_sleep(mocker)

    # 4 attempts (initial + 3 retries), each returns 503
    server_error = _make_response(status=503)
    abstract_response = _make_response(
        status=200, content_type="text/html", body=_ABSTRACT_HTML
    )
    # side_effect: first 4 calls return 503, 5th call returns abstract
    responses = [_make_response(status=503) for _ in range(4)] + [abstract_response]
    session = _make_session(*responses)

    result = await download_source("1234.5678", tmp_path, session)

    assert result.source_type == "abstract_only"
    assert result.error is not None
    assert "3 retries" in result.error


# ---------------------------------------------------------------------------
# Test 6 — DownloadResult Pydantic round-trip
# ---------------------------------------------------------------------------


def test_download_result_round_trips_pydantic() -> None:
    original = DownloadResult(
        arxiv_id="2005.14165",
        source_type="latex",
        path=Path("/tmp/test.tar.gz"),
        error=None,
    )

    json_str = original.model_dump_json()
    restored = DownloadResult.model_validate_json(json_str)

    assert restored == original
    assert restored.arxiv_id == "2005.14165"
    assert restored.source_type == "latex"
    assert restored.path == Path("/tmp/test.tar.gz")
    assert restored.error is None


# ---------------------------------------------------------------------------
# Test 7 — update_manifest_source_availability
# ---------------------------------------------------------------------------


async def test_update_manifest_source_availability(tmp_path: Path) -> None:
    entries = [
        ManifestEntry(arxiv_id="1111.0001", title="Paper A", year=2020, hop_depth=0),
        ManifestEntry(arxiv_id="2222.0002", title="Paper B", year=2021, hop_depth=1),
        ManifestEntry(arxiv_id="3333.0003", title="Paper C", year=2022, hop_depth=1),
    ]
    original_manifest = SeedManifest(
        papers=entries,
        seed_arxiv_ids=["1111.0001"],
        total_papers=3,
    )

    # Write .tar.gz files for the first two papers only
    (tmp_path / "1111.0001.tar.gz").write_bytes(b"fake")
    (tmp_path / "2222.0002.tar.gz").write_bytes(b"fake")
    # 3333.0003.tar.gz is intentionally absent

    updated = await update_manifest_source_availability(original_manifest, tmp_path)

    availability = {e.arxiv_id: e.source_available for e in updated.papers}
    assert availability["1111.0001"] is True
    assert availability["2222.0002"] is True
    assert availability["3333.0003"] is False

    # Original manifest must be unchanged (immutability check)
    for entry in original_manifest.papers:
        assert entry.source_available is None


# ---------------------------------------------------------------------------
# Integration test (skipped in CI)
# ---------------------------------------------------------------------------


@pytest.mark.integration
async def test_live_download_known_latex_paper(tmp_path: Path) -> None:
    """Live arXiv API: 2005.14165 (RAG paper) should have LaTeX source > 50 KB."""
    import asyncio

    async with aiohttp.ClientSession() as session:
        result = await download_source("2005.14165", tmp_path, session)

    # Rate limit compliance: sleep already handled inside download_source
    assert result.source_type == "latex"
    assert result.path is not None
    assert result.path.exists()
    assert result.path.stat().st_size > 50 * 1024
