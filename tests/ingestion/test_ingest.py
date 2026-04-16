"""Tests for the full ingestion pipeline (M1-T10)."""

import io
import json
import tarfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.ingestion.ingest import ParsingAudit, _process_single_paper, run_ingestion


def _make_tar_with_tex(tmp_path: Path, arxiv_id: str, tex_content: str) -> Path:
    """Create a .tar.gz with a single main.tex file."""
    sources_dir = tmp_path / "sources"
    sources_dir.mkdir(exist_ok=True)
    tar_path = sources_dir / f"{arxiv_id}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        data = tex_content.encode("utf-8")
        info = tarfile.TarInfo(name="main.tex")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return sources_dir


def _make_abstract_json(tmp_path: Path, arxiv_id: str, abstract: str) -> Path:
    """Create an abstract-only JSON file."""
    sources_dir = tmp_path / "sources"
    sources_dir.mkdir(exist_ok=True)
    abstract_path = sources_dir / f"{arxiv_id}_abstract.json"
    abstract_path.write_text(
        json.dumps({"arxiv_id": arxiv_id, "title": "Test Paper", "abstract": abstract}),
        encoding="utf-8",
    )
    return sources_dir


_SIMPLE_TEX = r"""\documentclass{article}
\begin{document}

\section{Introduction}
This paper presents a novel approach to retrieval-augmented generation
that leverages citation graphs for improved multi-hop reasoning.

\section{Methods}
We use dense passage retrieval combined with graph traversal to find
relevant context across multiple papers in a scientific corpus.

\begin{equation}
\text{score}(q, d) = \text{sim}(E_q(q), E_d(d))
\end{equation}

\section{Results}
Our approach outperforms baseline methods on citation recall and
faithfulness metrics across a benchmark of fifty questions.

\end{document}
"""


class TestProcessSinglePaper:
    @pytest.mark.asyncio
    async def test_processes_latex_source(self, tmp_path: Path) -> None:
        arxiv_id = "2005.14165"
        sources_dir = _make_tar_with_tex(tmp_path, arxiv_id, _SIMPLE_TEX)
        chunks_dir = tmp_path / "chunks"
        chunks_dir.mkdir()

        chunks, error = await _process_single_paper(
            arxiv_id, sources_dir, chunks_dir, skip_annotation=True,
        )

        assert error is None
        assert len(chunks) > 0
        # Should have prose chunks and at least one equation chunk
        types = {c.chunk_type for c in chunks}
        assert "prose" in types

    @pytest.mark.asyncio
    async def test_processes_abstract_only(self, tmp_path: Path) -> None:
        arxiv_id = "2301.00001"
        sources_dir = _make_abstract_json(
            tmp_path, arxiv_id, "A study on multi-hop reasoning."
        )
        chunks_dir = tmp_path / "chunks"
        chunks_dir.mkdir()

        chunks, error = await _process_single_paper(
            arxiv_id, sources_dir, chunks_dir, skip_annotation=True,
        )

        assert error is None
        assert len(chunks) == 1
        assert chunks[0].chunk_type == "abstract"
        assert "multi-hop reasoning" in chunks[0].text

    @pytest.mark.asyncio
    async def test_returns_error_for_missing_source(self, tmp_path: Path) -> None:
        sources_dir = tmp_path / "sources"
        sources_dir.mkdir()
        chunks_dir = tmp_path / "chunks"
        chunks_dir.mkdir()

        chunks, error = await _process_single_paper(
            "9999.99999", sources_dir, chunks_dir, skip_annotation=True,
        )

        assert len(chunks) == 0
        assert error is not None


class TestRunIngestion:
    @pytest.mark.asyncio
    async def test_produces_audit_report(self, tmp_path: Path) -> None:
        """Full pipeline with 2 papers produces a valid audit report."""
        # Set up manifest
        manifest = {
            "papers": [
                {"arxiv_id": "2005.14165", "title": "RAG", "year": 2020, "hop_depth": 0},
                {"arxiv_id": "2301.00001", "title": "Abstract Only", "year": 2023, "hop_depth": 1},
            ],
            "seed_arxiv_ids": ["2005.14165"],
            "total_papers": 2,
        }
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        manifest_path = data_dir / "seed_manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        # Set up sources
        sources_dir = data_dir / "sources"
        sources_dir.mkdir()

        # Create tar for first paper
        tar_path = sources_dir / "2005.14165.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tar:
            data = _SIMPLE_TEX.encode("utf-8")
            info = tarfile.TarInfo(name="main.tex")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

        # Create abstract for second paper
        abstract_path = sources_dir / "2301.00001_abstract.json"
        abstract_path.write_text(
            json.dumps({
                "arxiv_id": "2301.00001",
                "title": "Abstract Only",
                "abstract": "A paper about retrieval methods.",
            }),
            encoding="utf-8",
        )

        chunks_dir = data_dir / "chunks"
        chunks_dir.mkdir()
        audit_path = data_dir / "parsing_audit.json"

        # Patch paths and run
        with (
            patch("src.ingestion.ingest._MANIFEST_PATH", manifest_path),
            patch("src.ingestion.ingest._CHUNKS_DIR", chunks_dir),
            patch("src.ingestion.ingest._SOURCES_DIR", sources_dir),
            patch("src.ingestion.ingest._AUDIT_PATH", audit_path),
        ):
            audit = await run_ingestion(
                skip_download=True,
                skip_annotation=True,
            )

        assert isinstance(audit, ParsingAudit)
        assert audit.total_papers == 2
        assert audit.source_availability_rate >= 0.0
        assert audit.source_availability_rate <= 1.0
        assert audit.total_chunks > 0
        assert audit.mean_chunks_per_paper > 0
        assert isinstance(audit.chunks_by_type, dict)

        # Audit file should be written
        assert audit_path.exists()

        # Chunks should be written
        chunk_files = list(chunks_dir.glob("*.json"))
        assert len(chunk_files) >= 1


class TestParsingAudit:
    def test_audit_model_fields(self) -> None:
        audit = ParsingAudit(
            total_papers=100,
            latex_source_available=85,
            abstract_only_fallback=15,
            source_availability_rate=0.85,
            total_chunks=5000,
            chunks_by_type={"prose": 4000, "equation_block": 500, "abstract": 500},
            papers_with_parse_errors=["2301.12345"],
            mean_chunks_per_paper=50.0,
        )
        data = audit.model_dump()
        assert data["total_papers"] == 100
        assert data["source_availability_rate"] == 0.85
        assert "prose" in data["chunks_by_type"]
