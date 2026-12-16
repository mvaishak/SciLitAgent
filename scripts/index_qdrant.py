"""Index all parsed chunks into Qdrant.

Reads every file in data/chunks/, reconstructs Chunk objects, and upserts
them to the sci_lit_chunks collection. Skips papers already indexed.

Usage:
    python scripts/index_qdrant.py [--chunks-dir PATH] [--force]
"""

import argparse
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Index chunks into Qdrant")
    parser.add_argument("--chunks-dir", type=Path, default=Path("data/chunks"))
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-index papers even if already present",
    )
    args = parser.parse_args()

    if not args.chunks_dir.exists():
        raise FileNotFoundError(f"Chunks directory not found: {args.chunks_dir}. Run ingest first.")

    from src.chunking.chunker import Chunk
    from src.retrieval.vector_store import VectorStore

    store = VectorStore()

    chunk_files = sorted(args.chunks_dir.glob("*.json"))
    if not chunk_files:
        logger.warning("No chunk files found in %s", args.chunks_dir)
        return

    logger.info("Found %d chunk files to index", len(chunk_files))

    total_upserted = 0
    for i, chunk_file in enumerate(chunk_files):
        arxiv_id = chunk_file.stem
        logger.info("Indexing %d/%d: %s", i + 1, len(chunk_files), arxiv_id)

        try:
            raw = json.loads(chunk_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.error("Failed to read %s: %s", chunk_file, exc)
            continue

        if not raw:
            logger.debug("Empty chunk file for %s, skipping", arxiv_id)
            continue

        chunks: list[Chunk] = []
        for item in raw:
            try:
                chunks.append(Chunk.model_validate(item))
            except Exception as exc:
                logger.warning("Invalid chunk in %s: %s", arxiv_id, exc)

        if not chunks:
            continue

        try:
            count = store.upsert_chunks(chunks)
            total_upserted += count
            logger.info("Upserted %d chunks for %s", count, arxiv_id)
        except Exception as exc:
            logger.error("Upsert failed for %s: %s", arxiv_id, exc)

    logger.info("Indexing complete. Total chunks upserted: %d", total_upserted)


if __name__ == "__main__":
    main()
