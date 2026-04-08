"""Citation neighbourhood seeder — BFS crawl over Semantic Scholar citation graph."""

import asyncio
import logging
import os

import aiohttp
from pydantic import BaseModel, ConfigDict

from src.ingestion.semantic_scholar import SemanticScholarPaper, get_references

logger = logging.getLogger(__name__)


class ManifestEntry(BaseModel):
    model_config = ConfigDict(strict=True)

    arxiv_id: str
    title: str
    year: int | None
    hop_depth: int
    source_available: bool | None = None


class SeedManifest(BaseModel):
    model_config = ConfigDict(strict=True)

    papers: list[ManifestEntry]
    seed_arxiv_ids: list[str]
    total_papers: int
    internal_resolution_rate: float | None = None


async def seed_corpus(
    seed_arxiv_ids: list[str],
    max_hops: int = 2,
    max_papers: int = 400,
) -> SeedManifest:
    """BFS citation neighbourhood crawl starting from seed_arxiv_ids.

    Algorithm:
    1. Initialise the frontier with seed_arxiv_ids at hop_depth=0.
    2. For each paper in the frontier, call get_references() using
       arXiv ID format "arXiv:{arxiv_id}".
    3. For each returned SemanticScholarPaper where arxiv_id is not None
       and the arxiv_id is not already in the visited set, add it to
       the next frontier at hop_depth=current_depth+1.
    4. Repeat until max_hops is reached or max_papers is hit.
    5. Deduplicate strictly — an arxiv_id seen at hop 1 is never
       re-added at hop 2 even if encountered again.
    6. Stop adding papers once len(visited) >= max_papers, but finish
       processing the current paper's references before stopping.
    7. Rate limit: asyncio.sleep(0.5) between calls; 0.1 if API key is set.
    8. Log progress at INFO level per hop.

    Returns a SeedManifest ordered: seeds first (hop 0), then hop 1 in
    discovery order, then hop 2 in discovery order.
    """
    api_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    sleep_seconds: float = 0.1 if api_key else 0.5

    # arxiv_id → ManifestEntry; preserves discovery order in Python 3.7+
    visited: dict[str, ManifestEntry] = {}
    # Papers in discovery order (seeds, hop-1, hop-2, …)
    ordered_papers: list[ManifestEntry] = []

    # Add seeds at hop_depth=0
    current_frontier: list[str] = []
    for arxiv_id in seed_arxiv_ids:
        if arxiv_id not in visited:
            entry = ManifestEntry(
                arxiv_id=arxiv_id,
                title="",
                year=None,
                hop_depth=0,
            )
            visited[arxiv_id] = entry
            ordered_papers.append(entry)
            current_frontier.append(arxiv_id)

    async with aiohttp.ClientSession() as session:
        for hop in range(1, max_hops + 1):
            # Log status of the frontier we are about to expand
            logger.info(
                "Hop %d: %d papers in frontier, %d total discovered so far",
                hop - 1,
                len(current_frontier),
                len(visited),
            )

            next_frontier: list[str] = []

            for arxiv_id in current_frontier:
                if len(visited) >= max_papers:
                    break

                paper_id = f"arXiv:{arxiv_id}"
                try:
                    refs: list[SemanticScholarPaper] = await get_references(
                        paper_id, session
                    )
                except Exception as exc:
                    logger.error(
                        "Failed to fetch references for arxiv_id=%s: %s",
                        arxiv_id,
                        exc,
                    )
                    refs = []

                for ref in refs:
                    if ref.arxiv_id is None:
                        continue
                    if ref.arxiv_id in visited:
                        continue
                    entry = ManifestEntry(
                        arxiv_id=ref.arxiv_id,
                        title=ref.title,
                        year=ref.year,
                        hop_depth=hop,
                    )
                    visited[ref.arxiv_id] = entry
                    ordered_papers.append(entry)
                    next_frontier.append(ref.arxiv_id)

                await asyncio.sleep(sleep_seconds)

            current_frontier = next_frontier
            if not current_frontier:
                break

    logger.info(
        "Hop %d: %d papers in frontier, %d total discovered so far",
        max_hops,
        len(current_frontier),
        len(visited),
    )

    return SeedManifest(
        papers=ordered_papers,
        seed_arxiv_ids=seed_arxiv_ids,
        total_papers=len(ordered_papers),
    )
