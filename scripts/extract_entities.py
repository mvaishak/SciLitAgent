"""Run entity extraction over all prose chunks and save benchmark_claims.json.

Reads every chunk file in data/chunks/, filters to prose chunks, runs
GPT-4o-mini entity extraction (with caching), and writes the aggregated
BenchmarkClaim list to data/benchmark_claims.json.

Usage:
    python scripts/extract_entities.py [--chunks-dir PATH] [--output PATH]
"""

import argparse
import asyncio
import json
import logging
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


async def run(chunks_dir: Path, output_path: Path) -> None:
    from src.agents.entity_extractor import extract_entities_batch
    from src.chunking.chunker import Chunk

    chunk_files = sorted(chunks_dir.glob("*.json"))
    if not chunk_files:
        logger.warning("No chunk files found in %s", chunks_dir)
        return

    logger.info("Loading chunks from %d files", len(chunk_files))

    all_prose_chunks: list[Chunk] = []
    for chunk_file in chunk_files:
        try:
            raw = json.loads(chunk_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.error("Failed to read %s: %s", chunk_file, exc)
            continue

        for item in raw:
            try:
                chunk = Chunk.model_validate(item)
                if chunk.chunk_type == "prose" and len(chunk.text.strip()) > 50:
                    all_prose_chunks.append(chunk)
            except Exception as exc:
                logger.warning("Invalid chunk: %s", exc)

    logger.info("Running entity extraction on %d prose chunks", len(all_prose_chunks))

    results = await extract_entities_batch(all_prose_chunks, batch_size=10)

    all_claims: list[dict] = []
    for chunk in all_prose_chunks:
        result = results.get(chunk.chunk_id)
        if result is None:
            continue
        for claim in result.benchmark_claims:
            all_claims.append({
                "arxiv_id": chunk.arxiv_id,
                "chunk_id": chunk.chunk_id,
                **claim.model_dump(),
            })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(all_claims, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("Extracted %d benchmark claims → %s", len(all_claims), output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract benchmark entities from chunks")
    parser.add_argument("--chunks-dir", type=Path, default=Path("data/chunks"))
    parser.add_argument("--output", type=Path, default=Path("data/benchmark_claims.json"))
    args = parser.parse_args()

    if not args.chunks_dir.exists():
        raise FileNotFoundError(f"Chunks dir not found: {args.chunks_dir}. Run ingest first.")

    asyncio.run(run(args.chunks_dir, args.output))


if __name__ == "__main__":
    main()
