"""Resolve citation edges via Semantic Scholar and rebuild the citation graph.

For each paper in seed_manifest.json, fetches its reference list from the
Semantic Scholar API. Any reference whose arxiv_id is also in the manifest
becomes a directed citation edge in the graph.

Caches results to data/citation_resolution_cache.json so re-runs are free.

Usage:
    python scripts/resolve_citations.py [--output PATH] [--dry-run]
"""

import argparse
import asyncio
import json
import logging
from pathlib import Path

import aiohttp
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

_CACHE_PATH = Path("data/citation_resolution_cache.json")
_GRAPH_PATH = Path("data/citation_graph.json")
_MANIFEST_PATH = Path("data/seed_manifest.json")


def _load_cache() -> dict[str, list[str]]:
    """Load {arxiv_id: [cited_arxiv_id, ...]} cache."""
    if _CACHE_PATH.exists():
        try:
            return json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            logger.warning("Cache corrupt, starting fresh")
    return {}


def _save_cache(cache: dict[str, list[str]]) -> None:
    _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _CACHE_PATH.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


async def _fetch_references_for_paper(
    arxiv_id: str,
    manifest_ids: set[str],
    cache: dict[str, list[str]],
    session: aiohttp.ClientSession,
) -> list[str]:
    """Return list of manifest arxiv_ids that this paper cites. Uses cache."""
    if arxiv_id in cache:
        return cache[arxiv_id]

    from src.ingestion.semantic_scholar import get_references

    try:
        refs = await get_references(f"arXiv:{arxiv_id}", session)
        resolved = [
            r.arxiv_id
            for r in refs
            if r.arxiv_id and r.arxiv_id in manifest_ids
        ]
        cache[arxiv_id] = resolved
        logger.info(
            "%s → %d references fetched, %d resolve to corpus",
            arxiv_id, len(refs), len(resolved),
        )
        return resolved
    except Exception as exc:
        logger.error("Failed to fetch references for %s: %s", arxiv_id, exc)
        cache[arxiv_id] = []
        return []


async def resolve_all(
    manifest_ids: set[str],
    cache: dict[str, list[str]],
) -> dict[str, list[str]]:
    """Fetch references for all papers, returning {arxiv_id: [cited_ids]}."""
    uncached = [aid for aid in manifest_ids if aid not in cache]
    logger.info(
        "%d papers in manifest, %d already cached, %d to fetch",
        len(manifest_ids), len(manifest_ids) - len(uncached), len(uncached),
    )

    async with aiohttp.ClientSession() as session:
        for i, arxiv_id in enumerate(sorted(uncached), 1):
            logger.info("[%d/%d] Fetching references for %s", i, len(uncached), arxiv_id)
            await _fetch_references_for_paper(arxiv_id, manifest_ids, cache, session)
            _save_cache(cache)  # save after each paper so progress survives interruption
            # Small delay to stay within rate limits (100 req/5min unauthenticated)
            await asyncio.sleep(0.5)

    return cache


def build_graph_from_resolved(
    cache: dict[str, list[str]],
    manifest_ids: set[str],
) -> "CitationGraph":  # type: ignore[name-defined]  # noqa: F821
    from src.graph.citation_graph import CitationGraph
    from src.ingestion.seeder import SeedManifest

    manifest = SeedManifest.model_validate_json(
        _MANIFEST_PATH.read_text(encoding="utf-8")
    )
    manifest_lookup = {e.arxiv_id: e for e in manifest.papers}

    graph = CitationGraph()

    # Add all papers as nodes
    for entry in manifest.papers:
        graph.add_paper(
            entry.arxiv_id,
            title=entry.title,
            year=entry.year or 0,
            hop_depth=entry.hop_depth,
        )

    # Add citation edges from resolved references
    total_edges = 0
    for source_id, cited_ids in cache.items():
        if source_id not in manifest_ids:
            continue
        for cited_id in cited_ids:
            if cited_id in manifest_ids and cited_id != source_id:
                graph.add_citation(source_id, cited_id)
                total_edges += 1

    logger.info("Added %d citation edges", total_edges)

    # Add co-citation edges: papers cited together in ≥3 shared papers
    manifest_list = list(manifest_ids)
    for i, node_a in enumerate(manifest_list):
        for node_b in manifest_list[i + 1:]:
            cited_by_a = set(cache.get(node_a, []))
            cited_by_b = set(cache.get(node_b, []))
            common = cited_by_a & cited_by_b
            if len(common) >= 3:
                graph.add_co_citation(node_a, node_b)
                logger.debug("Co-citation: %s ↔ %s (%d common)", node_a, node_b, len(common))

    return graph


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resolve citation edges via Semantic Scholar and rebuild graph"
    )
    parser.add_argument("--output", type=Path, default=_GRAPH_PATH)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and cache references but do not write the graph",
    )
    args = parser.parse_args()

    if not _MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {_MANIFEST_PATH}")

    from src.ingestion.seeder import SeedManifest

    manifest = SeedManifest.model_validate_json(
        _MANIFEST_PATH.read_text(encoding="utf-8")
    )
    manifest_ids: set[str] = {e.arxiv_id for e in manifest.papers}
    logger.info("Manifest: %d papers", len(manifest_ids))

    cache = _load_cache()
    cache = asyncio.run(resolve_all(manifest_ids, cache))

    if args.dry_run:
        logger.info("Dry run — skipping graph write")
        return

    logger.info("Building graph from resolved edges…")
    graph = build_graph_from_resolved(cache, manifest_ids)

    n_nodes = graph.graph.number_of_nodes()
    n_edges = graph.graph.number_of_edges()
    logger.info("Graph: %d nodes, %d edges", n_nodes, n_edges)

    graph.save(args.output)
    logger.info("Saved → %s", args.output)

    # Print summary
    in_degrees = dict(graph.graph.in_degree())
    top_cited = sorted(in_degrees.items(), key=lambda x: x[1], reverse=True)[:5]
    logger.info("Top cited papers in corpus:")
    for aid, deg in top_cited:
        node = graph.graph.nodes.get(aid, {})
        title = str(node.get("title", ""))[:60]
        logger.info("  %s  (%d in-edges)  %s", aid, deg, title)


if __name__ == "__main__":
    main()
