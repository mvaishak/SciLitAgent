"""Eval Row 1: LaTeX parser extracts clean structure.

Gate: M1. If this fails, do not build the graph.

Runs against 10 manually verified .tar.gz source packages.
Asserts: ≥9/10 parse successfully, 0 truncated equations, all cite keys extracted.
"""

import re

import pytest

# These will be implemented in src/parsing/
# from src.parsing.latex_parser import parse_latex_source


EQUATION_END_PATTERNS = [
    r"\\end\{equation\}",
    r"\\end\{align\}",
    r"\\end\{gather\}",
    r"\\end\{multline\}",
    r"\\end\{eqnarray\}",
]

EQUATION_START_PATTERNS = [
    r"\\begin\{equation\}",
    r"\\begin\{align\}",
    r"\\begin\{gather\}",
    r"\\begin\{multline\}",
    r"\\begin\{eqnarray\}",
]


class TestLatexParserExtraction:
    """Eval row 1: verify parser extracts clean structure from .tar.gz source."""

    # TODO: Replace with actual .tar.gz paths once seed papers are downloaded
    SEED_PAPER_SOURCES: list[str] = []

    @pytest.mark.skipif(
        not SEED_PAPER_SOURCES,
        reason="No seed paper sources configured yet — populate SEED_PAPER_SOURCES after M1 ingestion",
    )
    def test_parse_success_rate(self):
        """≥9/10 papers produce parseable output."""
        results = []
        for source_path in self.SEED_PAPER_SOURCES[:10]:
            try:
                # paper = parse_latex_source(source_path)
                # results.append(paper is not None and len(paper.chunks) > 0)
                pass
            except Exception:
                results.append(False)

        success_count = sum(results)
        assert success_count >= 9, (
            f"Only {success_count}/10 papers parsed successfully. "
            f"Threshold is 9/10."
        )

    @pytest.mark.skipif(
        not SEED_PAPER_SOURCES,
        reason="No seed paper sources configured yet",
    )
    def test_no_truncated_equations(self):
        """0 equation blocks contain truncated LaTeX (missing \\end{...})."""
        truncated = []
        for source_path in self.SEED_PAPER_SOURCES[:10]:
            # paper = parse_latex_source(source_path)
            # for chunk in paper.chunks:
            #     if chunk.chunk_type in ("equation_block",):
            #         has_start = any(re.search(p, chunk.content) for p in EQUATION_START_PATTERNS)
            #         has_end = any(re.search(p, chunk.content) for p in EQUATION_END_PATTERNS)
            #         if has_start and not has_end:
            #             truncated.append((paper.arxiv_id, chunk.chunk_id))
            pass

        assert len(truncated) == 0, (
            f"Found {len(truncated)} truncated equation blocks: {truncated}"
        )

    @pytest.mark.skipif(
        not SEED_PAPER_SOURCES,
        reason="No seed paper sources configured yet",
    )
    def test_all_cite_keys_extracted(self):
        """All \\cite{} keys present in .tex source appear in extracted output."""
        missing_keys = []
        for source_path in self.SEED_PAPER_SOURCES[:10]:
            # Read raw .tex and extract all \cite{...} keys as ground truth
            # paper = parse_latex_source(source_path)
            # raw_tex = read_raw_tex(source_path)
            # expected_keys = set(re.findall(r"\\cite\{([^}]+)\}", raw_tex))
            # expected_keys = {k.strip() for keys in expected_keys for k in keys.split(",")}
            # extracted_keys = set(paper.cite_keys)
            # diff = expected_keys - extracted_keys
            # if diff:
            #     missing_keys.append((paper.arxiv_id, diff))
            pass

        assert len(missing_keys) == 0, (
            f"Missing cite keys in {len(missing_keys)} papers: {missing_keys}"
        )


class TestLatexParserFromFixture:
    """Smoke tests using the fixture template (runs without real data)."""

    def test_fixture_has_required_fields(self, sample_parsed_paper):
        """Verify fixture schema matches expected ParsedPaper structure."""
        assert "arxiv_id" in sample_parsed_paper
        assert "chunks" in sample_parsed_paper
        assert len(sample_parsed_paper["chunks"]) > 0

        for chunk in sample_parsed_paper["chunks"]:
            assert "chunk_id" in chunk
            assert "chunk_type" in chunk
            assert chunk["chunk_type"] in ("prose", "equation_block", "equation_inline", "abstract", "reference")
            assert "content" in chunk
            assert len(chunk["content"]) > 0

    def test_equation_chunks_have_annotations(self, sample_parsed_paper):
        """Every equation_block chunk should have a natural-language annotation."""
        equation_chunks = [
            c for c in sample_parsed_paper["chunks"]
            if c["chunk_type"] == "equation_block"
        ]
        for chunk in equation_chunks:
            assert chunk.get("equation_annotation") is not None, (
                f"Equation chunk {chunk['chunk_id']} missing NL annotation"
            )
            assert len(chunk["equation_annotation"]) > 10, (
                f"Equation annotation too short for {chunk['chunk_id']}"
            )

    def test_cite_keys_present(self, sample_parsed_paper):
        """Paper fixture should have extracted cite keys."""
        assert len(sample_parsed_paper["cite_keys"]) > 0
