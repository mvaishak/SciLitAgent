"""Expand the corpus by fetching incoming citations for seed papers.

The initial seeder only traverses outgoing references (papers our seeds cite).
This script also fetches incoming citations (papers that cite our seeds),
which are the recent RAG/retrieval papers most relevant to the benchmark.

Steps:
  1. Fetch /citations for each of the 6 seed papers via Semantic Scholar
  2. Add new arxiv-ID papers to seed_manifest.json (up to --max-papers total)
  3. Download + parse + chunk new papers only
  4. Index new chunks into Qdrant
  5. Re-run citation resolution for new papers

Usage:
    python scripts/expand_corpus.py [--max-papers 400] [--dry-run]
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

_MANIFEST_PATH = Path("data/seed_manifest.json")
_CHUNKS_DIR = Path("data/chunks")
_SOURCES_DIR = Path("data/sources")

# The 6 original seed papers
SEED_IDS = [
    "2005.14165",  # RAG
    "2208.09257",  # RAGAS
    "2112.09118",  # RETRO
    "2002.08909",  # FiD
    "2002.10233",  # REALM
    "2212.10560",  # Precise Zero-Shot Dense Retrieval
]

# Additional anchor papers covering modern RAG landscape
EXTRA_SEEDS = [
    "2004.04906",  # DPR — Dense Passage Retrieval
    "1810.04805",  # BERT
    "2104.08773",  # BEIR benchmark
    "2204.05149",  # ATLAS
    "2301.12652",  # Toolformer
    "2302.07842",  # LLaMA
    "2005.11401",  # FAISS
    "2310.01558",  # RAG survey
    "2312.10997",  # RAFT
    "2209.01975",  # In-Context RALM
]


async def _get_citations(
    arxiv_id: str,
    session: aiohttp.ClientSession,
    limit: int = 100,
) -> list[dict]:
    """Fetch papers that cite this paper (incoming citations)."""
    import os
    url = f"https://api.semanticscholar.org/graph/v1/paper/arXiv:{arxiv_id}/citations"
    params = {
        "fields": "paperId,externalIds,title,year,referenceCount",
        "limit": str(limit),
    }
    headers = {}
    api_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    if api_key:
        headers["x-api-key"] = api_key

    for attempt in range(3):
        try:
            async with session.get(url, params=params, headers=headers, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                if resp.status == 429:
                    wait = 60 if attempt == 2 else [2, 5][attempt]
                    logger.warning("Rate limited for %s, waiting %ds", arxiv_id, wait)
                    await asyncio.sleep(wait)
                    continue
                if resp.status != 200:
                    logger.warning("HTTP %d for citations of %s", resp.status, arxiv_id)
                    return []
                data = await resp.json()
                papers = []
                for entry in data.get("data", []):
                    citing = entry.get("citingPaper", {})
                    ext = citing.get("externalIds") or {}
                    aid = ext.get("ArXiv")
                    if aid:
                        papers.append({
                            "arxiv_id": aid,
                            "title": citing.get("title") or "",
                            "year": citing.get("year"),
                            "s2_id": citing.get("paperId") or "",
                        })
                return papers
        except Exception as exc:
            logger.error("Error fetching citations for %s: %s", arxiv_id, exc)
            await asyncio.sleep(2)
    return []


async def _get_references(
    arxiv_id: str,
    session: aiohttp.ClientSession,
    limit: int = 100,
) -> list[dict]:
    """Fetch papers this paper cites (outgoing references)."""
    import os
    url = f"https://api.semanticscholar.org/graph/v1/paper/arXiv:{arxiv_id}/references"
    params = {
        "fields": "paperId,externalIds,title,year,referenceCount",
        "limit": str(limit),
    }
    headers = {}
    api_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    if api_key:
        headers["x-api-key"] = api_key

    for attempt in range(3):
        try:
            async with session.get(url, params=params, headers=headers, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                if resp.status == 429:
                    wait = 60 if attempt == 2 else [2, 5][attempt]
                    logger.warning("Rate limited for %s, waiting %ds", arxiv_id, wait)
                    await asyncio.sleep(wait)
                    continue
                if resp.status != 200:
                    return []
                data = await resp.json()
                papers = []
                for entry in data.get("data", []):
                    cited = entry.get("citedPaper", {})
                    ext = cited.get("externalIds") or {}
                    aid = ext.get("ArXiv")
                    if aid:
                        papers.append({
                            "arxiv_id": aid,
                            "title": cited.get("title") or "",
                            "year": cited.get("year"),
                            "s2_id": cited.get("paperId") or "",
                        })
                return papers
        except Exception as exc:
            logger.error("Error fetching references for %s: %s", arxiv_id, exc)
            await asyncio.sleep(2)
    return []


async def discover_papers(max_papers: int) -> list[dict]:
    """Fetch candidate papers from citations + references of all seeds."""
    from src.ingestion.seeder import SeedManifest

    existing = SeedManifest.model_validate_json(_MANIFEST_PATH.read_text(encoding="utf-8"))
    existing_ids: set[str] = {e.arxiv_id for e in existing.papers}
    logger.info("Existing corpus: %d papers", len(existing_ids))

    all_seeds = list(dict.fromkeys(SEED_IDS + EXTRA_SEEDS))  # preserve order, dedup
    candidates: dict[str, dict] = {}

    async with aiohttp.ClientSession() as session:
        for i, seed in enumerate(all_seeds, 1):
            logger.info("[%d/%d] Fetching citations + references for seed %s", i, len(all_seeds), seed)

            # Incoming citations (papers that cite this seed)
            citing = await _get_citations(seed, session, limit=100)
            for p in citing:
                if p["arxiv_id"] not in existing_ids:
                    candidates[p["arxiv_id"]] = p
            logger.info("  → %d incoming citations, %d new", len(citing),
                        sum(1 for p in citing if p["arxiv_id"] not in existing_ids))
            await asyncio.sleep(0.4)

            # Outgoing references (only for extra seeds, existing seeds already covered)
            if seed in EXTRA_SEEDS:
                refs = await _get_references(seed, session, limit=100)
                for p in refs:
                    if p["arxiv_id"] not in existing_ids:
                        candidates[p["arxiv_id"]] = p
                await asyncio.sleep(0.4)

    # Sort by year descending (prefer recent papers)
    sorted_candidates = sorted(
        candidates.values(),
        key=lambda p: (p.get("year") or 0),
        reverse=True,
    )

    budget = max_papers - len(existing_ids)
    selected = sorted_candidates[:budget]
    logger.info("Selected %d new papers from %d candidates (budget: %d)",
                len(selected), len(candidates), budget)
    return selected


def update_manifest(new_papers: list[dict]) -> None:
    """Add new papers to seed_manifest.json."""
    from src.ingestion.seeder import ManifestEntry, SeedManifest

    manifest = SeedManifest.model_validate_json(_MANIFEST_PATH.read_text(encoding="utf-8"))
    existing_ids = {e.arxiv_id for e in manifest.papers}

    added = 0
    for p in new_papers:
        if p["arxiv_id"] not in existing_ids:
            manifest.papers.append(ManifestEntry(
                arxiv_id=p["arxiv_id"],
                title=p["title"] or "",
                year=p.get("year"),
                hop_depth=1,  # these are 1-hop from seeds via citations
            ))
            existing_ids.add(p["arxiv_id"])
            added += 1

    manifest = SeedManifest(
        papers=manifest.papers,
        seed_arxiv_ids=manifest.seed_arxiv_ids,
        total_papers=len(manifest.papers),
    )
    _MANIFEST_PATH.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Manifest updated: %d papers total (%d added)", manifest.total_papers, added)


async def ingest_new_papers(new_ids: list[str]) -> None:
    """Download, parse, chunk, and annotate only papers not already in data/chunks/."""
    import openai
    from src.ingestion.arxiv_downloader import download_source
    from src.ingestion.ingest import _process_single_paper

    to_process = [aid for aid in new_ids if not (_CHUNKS_DIR / f"{aid}.json").exists()]
    logger.info("%d new papers to ingest (%d already chunked)", len(to_process),
                len(new_ids) - len(to_process))

    if not to_process:
        return

    openai_client = openai.AsyncOpenAI()
    _SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    _CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    async with aiohttp.ClientSession() as session:
        for i, arxiv_id in enumerate(to_process, 1):
            logger.info("[%d/%d] Downloading %s", i, len(to_process), arxiv_id)
            try:
                await download_source(arxiv_id, _SOURCES_DIR, session)
            except Exception as exc:
                logger.error("Download failed for %s: %s", arxiv_id, exc)

    logger.info("Parsing and chunking %d papers…", len(to_process))
    for i, arxiv_id in enumerate(to_process, 1):
        logger.info("[%d/%d] Processing %s", i, len(to_process), arxiv_id)
        chunks, error = await _process_single_paper(
            arxiv_id, _SOURCES_DIR, _CHUNKS_DIR,
            skip_annotation=False, openai_client=openai_client,
        )
        if error:
            logger.warning("Error for %s: %s", arxiv_id, error)
        if chunks:
            chunk_path = _CHUNKS_DIR / f"{arxiv_id}.json"
            chunk_path.write_text(
                json.dumps([c.model_dump() for c in chunks], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            logger.info("  → %d chunks written", len(chunks))


def index_new_chunks(new_ids: list[str]) -> None:
    """Upsert chunks for new papers into Qdrant."""
    from src.chunking.chunker import Chunk
    from src.retrieval.vector_store import VectorStore

    store = VectorStore()
    total = 0
    for arxiv_id in new_ids:
        chunk_path = _CHUNKS_DIR / f"{arxiv_id}.json"
        if not chunk_path.exists():
            continue
        try:
            raw = json.loads(chunk_path.read_text(encoding="utf-8"))
            chunks = [Chunk.model_validate(item) for item in raw]
            if chunks:
                count = store.upsert_chunks(chunks)
                total += count
        except Exception as exc:
            logger.error("Index failed for %s: %s", arxiv_id, exc)
    logger.info("Indexed %d new chunks into Qdrant", total)


def main() -> None:
    parser = argparse.ArgumentParser(description="Expand corpus to target size")
    parser.add_argument("--max-papers", type=int, default=400)
    parser.add_argument("--dry-run", action="store_true",
                        help="Discover papers but do not ingest or index")
    args = parser.parse_args()

    # Step 1: Discover new papers
    new_papers = asyncio.run(discover_papers(args.max_papers))

    if not new_papers:
        logger.info("No new papers to add — corpus already at target size")
        return

    if args.dry_run:
        logger.info("Dry run — would add %d papers:", len(new_papers))
        for p in new_papers[:20]:
            logger.info("  %s  %s  (%s)", p["arxiv_id"], p.get("year", "?"), p["title"][:60])
        return

    # Step 2: Update manifest
    update_manifest(new_papers)
    new_ids = [p["arxiv_id"] for p in new_papers]

    # Step 3: Download + parse + chunk new papers
    asyncio.run(ingest_new_papers(new_ids))

    # Step 4: Index new chunks into Qdrant
    logger.info("Indexing new chunks into Qdrant…")
    index_new_chunks(new_ids)

    # Step 5: Re-resolve citations with expanded manifest
    logger.info("Re-resolving citation edges…")
    import subprocess, sys
    subprocess.run(
        [sys.executable, "scripts/resolve_citations.py"],
        check=True,
    )

    logger.info("Expansion complete. Run eval to see updated results:")
    logger.info("  python -m src.evaluation.run_eval --mode vector_only")
    logger.info("  python -m src.evaluation.run_eval --mode graph_augmented")
    logger.info("  python -m src.evaluation.compare")


if __name__ == "__main__":
    main()
