"""arXiv source downloader — downloads .tar.gz source or falls back to abstract."""

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Literal

import aiohttp
from pydantic import BaseModel, ConfigDict

from src.ingestion.seeder import ManifestEntry, SeedManifest

logger = logging.getLogger(__name__)

ARXIV_SOURCE_URL = "https://arxiv.org/e-print/{arxiv_id}"
ARXIV_ABSTRACT_URL = "https://export.arxiv.org/abs/{arxiv_id}"
RATE_LIMIT_DELAY = 3.0  # seconds between requests (arXiv policy)

_GZIP_MAGIC = b"\x1f\x8b"
_MAX_RETRIES = 3
_RETRY_BACKOFF = [2.0, 4.0, 8.0]


class DownloadResult(BaseModel):
    model_config = ConfigDict(strict=True, arbitrary_types_allowed=True)

    arxiv_id: str
    source_type: Literal["latex", "abstract_only"]
    path: Path | None
    error: str | None


def _parse_abstract_html(html: str) -> tuple[str, str]:
    """Extract title and abstract text from arXiv abstract page HTML.

    Returns (title, abstract) with "Title:" and "Abstract:" prefixes stripped.
    """
    title = ""
    abstract = ""

    title_match = re.search(
        r'<h1[^>]*class="[^"]*title[^"]*"[^>]*>(.*?)</h1>',
        html,
        re.DOTALL,
    )
    if title_match:
        raw = re.sub(r"<[^>]+>", "", title_match.group(1)).strip()
        title = re.sub(r"^Title:\s*", "", raw)

    abstract_match = re.search(
        r'<blockquote[^>]*class="[^"]*abstract[^"]*"[^>]*>(.*?)</blockquote>',
        html,
        re.DOTALL,
    )
    if abstract_match:
        raw = re.sub(r"<[^>]+>", "", abstract_match.group(1)).strip()
        abstract = re.sub(r"^Abstract:\s*", "", raw)

    return title, abstract


async def download_source(
    arxiv_id: str,
    dest_dir: Path,
    session: aiohttp.ClientSession,
) -> DownloadResult:
    """Download arXiv paper source for arxiv_id into dest_dir.

    Attempt 1 — LaTeX source:
      GET ARXIV_SOURCE_URL. If 200 and body is a gzip/tar stream, save as
      {arxiv_id}.tar.gz and return source_type="latex".
      If 200 but Content-Type is application/pdf, fall through.
      If 404, fall through.
      If 429 or 5xx, retry up to 3 times with exponential backoff (2s, 4s, 8s).
      After all retries fail, fall through to abstract with error set.

    Attempt 2 — abstract fallback:
      GET ARXIV_ABSTRACT_URL. Parse HTML and write {arxiv_id}_abstract.json.
      Returns source_type="abstract_only".

    dest_dir must already exist. Rate limit: sleep RATE_LIMIT_DELAY after every
    HTTP request.
    """
    source_url = ARXIV_SOURCE_URL.format(arxiv_id=arxiv_id)
    source_error: str | None = None

    for attempt in range(1, _MAX_RETRIES + 2):  # attempts 1..4 (initial + 3 retries)
        try:
            async with session.get(source_url) as resp:
                status = resp.status
                logger.info(
                    "Downloading %s: attempt %d, status %d", arxiv_id, attempt, status
                )

                if status == 200:
                    content_type = resp.headers.get("Content-Type", "")
                    body = await resp.read()
                    await asyncio.sleep(RATE_LIMIT_DELAY)

                    if (
                        "application/x-eprint-tar" in content_type
                        or "application/x-tar" in content_type
                        or body[:2] == _GZIP_MAGIC
                    ):
                        dest_path = dest_dir / f"{arxiv_id}.tar.gz"
                        dest_path.write_bytes(body)
                        return DownloadResult(
                            arxiv_id=arxiv_id,
                            source_type="latex",
                            path=dest_path,
                            error=None,
                        )
                    elif "application/pdf" in content_type:
                        logger.warning(
                            "No LaTeX source for %s, falling back to abstract", arxiv_id
                        )
                        break  # source_error stays None (PDF is expected fallback)

                    else:
                        logger.warning(
                            "No LaTeX source for %s, falling back to abstract", arxiv_id
                        )
                        break

                elif status == 404:
                    await asyncio.sleep(RATE_LIMIT_DELAY)
                    logger.warning(
                        "No LaTeX source for %s, falling back to abstract", arxiv_id
                    )
                    break  # source_error stays None

                elif status == 429 or status >= 500:
                    await asyncio.sleep(RATE_LIMIT_DELAY)
                    if attempt <= _MAX_RETRIES:
                        await asyncio.sleep(_RETRY_BACKOFF[attempt - 1])
                        continue
                    else:
                        source_error = (
                            f"Source download failed after 3 retries: {status}"
                        )
                        break

                else:
                    await asyncio.sleep(RATE_LIMIT_DELAY)
                    logger.warning(
                        "Unexpected status %d for %s, falling back to abstract",
                        status,
                        arxiv_id,
                    )
                    break

        except aiohttp.ClientError as exc:
            logger.error(
                "Network error downloading source for arxiv_id=%s: %s", arxiv_id, exc
            )
            await asyncio.sleep(RATE_LIMIT_DELAY)
            source_error = str(exc)
            break

    # Abstract fallback
    abstract_url = ARXIV_ABSTRACT_URL.format(arxiv_id=arxiv_id)
    try:
        async with session.get(abstract_url) as resp:
            status = resp.status
            logger.info(
                "Downloading %s: attempt 1, status %d (abstract fallback)",
                arxiv_id,
                status,
            )

            if status == 200:
                body = await resp.read()
                await asyncio.sleep(RATE_LIMIT_DELAY)

                html = body.decode("utf-8", errors="replace")
                title, abstract = _parse_abstract_html(html)

                abstract_path = dest_dir / f"{arxiv_id}_abstract.json"
                abstract_path.write_text(
                    json.dumps({"arxiv_id": arxiv_id, "title": title, "abstract": abstract}),
                    encoding="utf-8",
                )
                return DownloadResult(
                    arxiv_id=arxiv_id,
                    source_type="abstract_only",
                    path=abstract_path,
                    error=source_error,
                )
            else:
                await asyncio.sleep(RATE_LIMIT_DELAY)
                detail = f"status {status}"
                error_msg = f"Both source and abstract fetch failed: {detail}"
                if source_error:
                    error_msg = f"{source_error}; abstract also failed: {detail}"
                return DownloadResult(
                    arxiv_id=arxiv_id,
                    source_type="abstract_only",
                    path=None,
                    error=error_msg,
                )

    except aiohttp.ClientError as exc:
        logger.error(
            "Network error fetching abstract for arxiv_id=%s: %s", arxiv_id, exc
        )
        detail = str(exc)
        return DownloadResult(
            arxiv_id=arxiv_id,
            source_type="abstract_only",
            path=None,
            error=f"Both source and abstract fetch failed: {detail}",
        )


async def update_manifest_source_availability(
    manifest: SeedManifest,
    chunks_dir: Path,
) -> SeedManifest:
    """Populate source_available on each ManifestEntry by checking disk.

    Returns a new SeedManifest; does not mutate the original.
    Does not make any HTTP calls.
    """
    updated_papers: list[ManifestEntry] = []
    for entry in manifest.papers:
        tar_path = chunks_dir / f"{entry.arxiv_id}.tar.gz"
        updated_papers.append(
            ManifestEntry(
                arxiv_id=entry.arxiv_id,
                title=entry.title,
                year=entry.year,
                hop_depth=entry.hop_depth,
                source_available=tar_path.exists(),
            )
        )

    return SeedManifest(
        papers=updated_papers,
        seed_arxiv_ids=manifest.seed_arxiv_ids,
        total_papers=manifest.total_papers,
        internal_resolution_rate=manifest.internal_resolution_rate,
    )
