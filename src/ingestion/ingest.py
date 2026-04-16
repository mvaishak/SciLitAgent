"""Full ingestion pipeline CLI — M1-T10.

Reads seed_manifest.json, downloads sources, parses LaTeX, chunks documents,
annotates equations, and writes chunks + parsing audit report.

Usage:
    python -m src.ingestion.ingest [--max-papers N] [--skip-download] [--skip-annotation]
"""

import argparse
import asyncio
import json
import logging
import sys
import tempfile
from pathlib import Path

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

_DATA_DIR = Path("data")
_MANIFEST_PATH = _DATA_DIR / "seed_manifest.json"
_CHUNKS_DIR = _DATA_DIR / "chunks"
_SOURCES_DIR = _DATA_DIR / "sources"
_AUDIT_PATH = _DATA_DIR / "parsing_audit.json"


class ParsingAudit(BaseModel):
    """Parsing audit report for the ingestion pipeline."""

    model_config = ConfigDict(strict=True)

    total_papers: int
    latex_source_available: int
    abstract_only_fallback: int
    source_availability_rate: float
    total_chunks: int
    chunks_by_type: dict[str, int]
    papers_with_parse_errors: list[str]
    mean_chunks_per_paper: float


async def _process_single_paper(
    arxiv_id: str,
    sources_dir: Path,
    chunks_dir: Path,
    skip_annotation: bool,
    openai_client: "openai.AsyncOpenAI | None" = None,  # type: ignore[name-defined]  # noqa: F821
) -> tuple[list["Chunk"], str | None]:  # type: ignore[name-defined]  # noqa: F821
    """Process a single paper: resolve root tex, parse, chunk, annotate.

    Returns (chunks, error_message_or_none).
    """
    from src.chunking.chunker import Chunk, ParsedDocument, chunk_document
    from src.chunking.equation_annotator import annotate_equations
    from src.parsing.latex_parser import extract_equations, extract_sections
    from src.parsing.root_resolver import resolve_root_tex

    tar_path = sources_dir / f"{arxiv_id}.tar.gz"
    abstract_path = sources_dir / f"{arxiv_id}_abstract.json"

    # Case 1: LaTeX source available
    if tar_path.exists():
        try:
            root_tex = await resolve_root_tex(tar_path)
            if root_tex is None:
                return [], f"No .tex file found in archive for {arxiv_id}"

            sections = extract_sections(root_tex)
            equations = extract_equations(root_tex)

            # Extract abstract from preamble or abstract section
            abstract_text = None
            for section in sections:
                if section.heading.lower() in ("abstract", "preamble"):
                    if "abstract" in section.prose.lower()[:100] or section.heading.lower() == "abstract":
                        abstract_text = section.prose
                        break

            parsed_doc = ParsedDocument(
                arxiv_id=arxiv_id,
                sections=sections,
                equations=equations,
                abstract_text=abstract_text,
            )

            chunks = chunk_document(parsed_doc)

            if not skip_annotation and openai_client:
                chunks = await annotate_equations(chunks, client=openai_client)

            return chunks, None

        except Exception as exc:
            logger.error("Parse error for %s: %s", arxiv_id, exc)
            return [], str(exc)

    # Case 2: Abstract-only fallback
    elif abstract_path.exists():
        try:
            data = json.loads(abstract_path.read_text(encoding="utf-8"))
            abstract = data.get("abstract", "")
            if not abstract:
                return [], None

            from src.chunking.chunker import Chunk
            chunk = Chunk(
                chunk_id=f"{arxiv_id}_abstract_0",
                arxiv_id=arxiv_id,
                chunk_type="abstract",
                text=abstract,
                latex_source=None,
                section_heading="Abstract",
                char_offset=0,
                metadata={"source_type": "abstract_only"},
            )
            return [chunk], None

        except Exception as exc:
            logger.error("Abstract parse error for %s: %s", arxiv_id, exc)
            return [], str(exc)

    else:
        return [], f"No source found on disk for {arxiv_id}"


async def run_ingestion(
    max_papers: int | None = None,
    skip_download: bool = False,
    skip_annotation: bool = False,
) -> ParsingAudit:
    """Run the full M1 ingestion pipeline.

    Steps:
    1. Read seed_manifest.json
    2. Download sources (unless --skip-download)
    3. Parse, chunk, and annotate each paper
    4. Write chunks to data/chunks/{arxiv_id}.json
    5. Write parsing_audit.json
    """
    from src.ingestion.seeder import SeedManifest

    if not _MANIFEST_PATH.exists():
        logger.error("Seed manifest not found at %s", _MANIFEST_PATH)
        raise FileNotFoundError(f"Seed manifest not found at {_MANIFEST_PATH}")

    manifest = SeedManifest.model_validate_json(
        _MANIFEST_PATH.read_text(encoding="utf-8"),
    )

    papers = manifest.papers
    if max_papers:
        papers = papers[:max_papers]

    logger.info("Starting ingestion for %d papers", len(papers))

    # Ensure directories exist
    _CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    _SOURCES_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Download sources
    if not skip_download:
        import aiohttp
        from src.ingestion.arxiv_downloader import download_source

        async with aiohttp.ClientSession() as session:
            for i, entry in enumerate(papers):
                logger.info(
                    "Downloading %d/%d: %s", i + 1, len(papers), entry.arxiv_id
                )
                try:
                    await download_source(entry.arxiv_id, _SOURCES_DIR, session)
                except Exception as exc:
                    logger.error("Download failed for %s: %s", entry.arxiv_id, exc)

    # Step 2: Parse and chunk
    openai_client = None
    if not skip_annotation:
        try:
            import openai
            openai_client = openai.AsyncOpenAI()
        except Exception:
            logger.warning("OpenAI client unavailable, skipping equation annotation")
            skip_annotation = True

    total_chunks = 0
    chunks_by_type: dict[str, int] = {}
    latex_count = 0
    abstract_count = 0
    parse_errors: list[str] = []
    papers_with_chunks = 0

    for i, entry in enumerate(papers):
        logger.info(
            "Processing %d/%d: %s", i + 1, len(papers), entry.arxiv_id
        )

        chunks, error = await _process_single_paper(
            entry.arxiv_id,
            _SOURCES_DIR,
            _CHUNKS_DIR,
            skip_annotation,
            openai_client,
        )

        if error:
            parse_errors.append(entry.arxiv_id)
            logger.warning("Error processing %s: %s", entry.arxiv_id, error)

        if chunks:
            papers_with_chunks += 1
            # Determine source type
            tar_path = _SOURCES_DIR / f"{entry.arxiv_id}.tar.gz"
            if tar_path.exists():
                latex_count += 1
            else:
                abstract_count += 1

            # Write chunks
            chunk_path = _CHUNKS_DIR / f"{entry.arxiv_id}.json"
            chunk_data = [c.model_dump() for c in chunks]
            chunk_path.write_text(
                json.dumps(chunk_data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            total_chunks += len(chunks)
            for chunk in chunks:
                chunks_by_type[chunk.chunk_type] = (
                    chunks_by_type.get(chunk.chunk_type, 0) + 1
                )

    # Build audit report
    total_papers = len(papers)
    source_rate = latex_count / total_papers if total_papers > 0 else 0.0
    mean_chunks = total_chunks / papers_with_chunks if papers_with_chunks > 0 else 0.0

    audit = ParsingAudit(
        total_papers=total_papers,
        latex_source_available=latex_count,
        abstract_only_fallback=abstract_count,
        source_availability_rate=round(source_rate, 4),
        total_chunks=total_chunks,
        chunks_by_type=chunks_by_type,
        papers_with_parse_errors=parse_errors,
        mean_chunks_per_paper=round(mean_chunks, 1),
    )

    _AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    _AUDIT_PATH.write_text(
        audit.model_dump_json(indent=2),
        encoding="utf-8",
    )

    logger.info("Ingestion complete. Audit written to %s", _AUDIT_PATH)
    logger.info(
        "Papers: %d total, %d LaTeX, %d abstract-only, %d errors",
        total_papers,
        latex_count,
        abstract_count,
        len(parse_errors),
    )
    logger.info("Chunks: %d total, by type: %s", total_chunks, chunks_by_type)

    return audit


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run the full M1 ingestion pipeline",
    )
    parser.add_argument(
        "--max-papers",
        type=int,
        default=None,
        help="Limit number of papers to process",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading sources (use existing files)",
    )
    parser.add_argument(
        "--skip-annotation",
        action="store_true",
        help="Skip GPT-4o-mini equation annotation",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    audit = asyncio.run(
        run_ingestion(
            max_papers=args.max_papers,
            skip_download=args.skip_download,
            skip_annotation=args.skip_annotation,
        ),
    )

    print(json.dumps(audit.model_dump(), indent=2))


if __name__ == "__main__":
    main()
