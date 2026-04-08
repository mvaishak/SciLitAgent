"""CLI entry point for citation neighbourhood seeding.

Usage:
    python -m src.ingestion.seed [--max-hops INT] [--max-papers INT] [--output PATH]
"""

import argparse
import asyncio
import logging
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from src.ingestion.seeder import SeedManifest, seed_corpus

DEFAULT_SEEDS: list[str] = [
    "2005.14165",  # RAG (Lewis et al.)
    "2208.09257",  # RAGAS
    "2112.09118",  # RETRO
    "2002.08909",  # FiD
    "2002.10233",  # REALM
    "2212.10560",  # Precise Zero-Shot Dense Retrieval
]

console = Console()
logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seed the paper corpus via citation neighbourhood BFS crawl."
    )
    parser.add_argument(
        "--max-hops",
        type=int,
        default=2,
        help="Maximum BFS hop depth (default: 2)",
    )
    parser.add_argument(
        "--max-papers",
        type=int,
        default=400,
        help="Maximum total papers to discover (default: 400)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/seed_manifest.json"),
        help="Output path for seed_manifest.json (default: data/seed_manifest.json)",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )

    args = _parse_args()
    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task(
            f"Seeding corpus (max {args.max_papers} papers, {args.max_hops} hops)…",
            total=None,
        )
        manifest: SeedManifest = asyncio.run(
            seed_corpus(DEFAULT_SEEDS, args.max_hops, args.max_papers)
        )
        progress.update(
            task,
            description=f"Discovered {manifest.total_papers} papers",
        )

    output_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    console.print(
        f"Seeded {manifest.total_papers} papers across {args.max_hops} hops."
    )
    console.print(f"Write: {output_path}")


if __name__ == "__main__":
    main()
