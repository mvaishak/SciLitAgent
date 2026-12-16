"""Build and save the citation graph from chunked data.

Usage:
    python scripts/build_graph.py [--output PATH]
"""

import argparse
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
    parser = argparse.ArgumentParser(description="Build the citation graph")
    parser.add_argument("--output", type=Path, default=Path("data/citation_graph.json"))
    args = parser.parse_args()

    from src.graph.citation_graph import build_citation_graph
    from src.ingestion.seeder import SeedManifest

    manifest_path = Path("data/seed_manifest.json")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Seed manifest not found: {manifest_path}. Run seed first.")

    chunks_dir = Path("data/chunks")
    if not chunks_dir.exists():
        raise FileNotFoundError(f"Chunks directory not found: {chunks_dir}. Run ingest first.")

    logger.info("Loading seed manifest from %s", manifest_path)
    manifest = SeedManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    logger.info("Manifest contains %d papers", manifest.total_papers)

    logger.info("Building citation graph from %s", chunks_dir)
    graph = build_citation_graph(chunks_dir, manifest)

    logger.info(
        "Graph built: %d nodes, %d edges",
        graph.graph.number_of_nodes(),
        graph.graph.number_of_edges(),
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    graph.save(args.output)
    logger.info("Saved graph to %s", args.output)


if __name__ == "__main__":
    main()
