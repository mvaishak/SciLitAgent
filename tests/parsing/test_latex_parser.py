"""Tests for LaTeX AST walker — prose and section extraction (M1-T06)."""

from pathlib import Path

import pytest

from src.parsing.latex_parser import Section, extract_sections


@pytest.fixture()
def simple_tex(tmp_path: Path) -> Path:
    """A simple LaTeX document with multiple sections."""
    content = r"""\documentclass{article}
\begin{document}

\section{Introduction}
This is the introduction to our paper. We present a novel approach
to retrieval-augmented generation that leverages citation graphs
for improved multi-hop reasoning over scientific literature.

\subsection{Motivation}
Standard vector-only retrieval fails to capture the rich citation
structure present in academic papers. Our method addresses this
limitation by constructing a knowledge graph from citation metadata.

\section{Related Work}
Several prior works have explored graph-augmented retrieval.
Lewis et al. introduced the RAG framework which combines
parametric and non-parametric memory for text generation.

\subsection{Dense Retrieval}
Dense passage retrieval using learned embeddings has shown
strong results on open-domain question answering benchmarks.

\subsubsection{Bi-Encoder Models}
Bi-encoder architectures encode queries and passages independently,
enabling efficient nearest-neighbour search at inference time.

\end{document}
"""
    tex_path = tmp_path / "paper.tex"
    tex_path.write_text(content, encoding="utf-8")
    return tex_path


@pytest.fixture()
def tex_with_figures_tables(tmp_path: Path) -> Path:
    """A document with figures, tables, and environments that should be skipped."""
    content = r"""\documentclass{article}
\begin{document}

\section{Results}
Our model achieves state-of-the-art performance on multiple benchmarks.

\begin{figure}
\centering
\includegraphics{fig1.pdf}
\caption{This figure caption should NOT appear in prose.}
\end{figure}

The improvement is consistent across all datasets tested.

\begin{table}
\centering
\begin{tabular}{ll}
Model & Score \\
Ours & 94.2 \\
\end{tabular}
\caption{This table caption should NOT appear.}
\end{table}

We observe a 3.5 point improvement over the previous best result.

\end{document}
"""
    tex_path = tmp_path / "results.tex"
    tex_path.write_text(content, encoding="utf-8")
    return tex_path


@pytest.fixture()
def tex_with_formatting(tmp_path: Path) -> Path:
    """A document with formatting macros, footnotes, labels, and comments."""
    content = r"""\documentclass{article}
\begin{document}

\section{Methods}
% This is a comment that should not appear
We use \textbf{bold text} and \emph{italic text} in our description.
Our approach\footnote{See Appendix A for details.} builds on prior work.
As shown in Section~\ref{sec:results}\label{sec:methods}, the method works well.

\section{Analysis}
The \textit{key insight} is that citation graphs provide
structural information not captured by embedding similarity alone.

\end{document}
"""
    tex_path = tmp_path / "methods.tex"
    tex_path.write_text(content, encoding="utf-8")
    return tex_path


@pytest.fixture()
def tex_with_abstract(tmp_path: Path) -> Path:
    """A document with an abstract environment."""
    content = r"""\documentclass{article}
\begin{document}

\begin{abstract}
This paper presents a system for multi-hop reasoning over scientific papers.
\end{abstract}

\section{Introduction}
We build on the abstract idea above.

\end{document}
"""
    tex_path = tmp_path / "abstract.tex"
    tex_path.write_text(content, encoding="utf-8")
    return tex_path


@pytest.fixture()
def tex_with_paragraph(tmp_path: Path) -> Path:
    r"""A document using \paragraph{} headings."""
    content = r"""\documentclass{article}
\begin{document}

\section{Approach}
We describe our approach below.

\paragraph{Step One}
First we collect all papers from the citation neighbourhood.

\paragraph{Step Two}
Then we parse the LaTeX source of each paper.

\end{document}
"""
    tex_path = tmp_path / "paragraph.tex"
    tex_path.write_text(content, encoding="utf-8")
    return tex_path


class TestExtractSections:
    def test_extracts_multiple_sections(self, simple_tex: Path) -> None:
        sections = extract_sections(simple_tex)
        assert len(sections) >= 2
        headings = [s.heading for s in sections]
        assert "Introduction" in headings
        assert "Related Work" in headings

    def test_section_hierarchy(self, simple_tex: Path) -> None:
        sections = extract_sections(simple_tex)
        section_map = {s.heading: s for s in sections}

        assert section_map["Introduction"].level == 1
        assert section_map["Motivation"].level == 2
        assert section_map["Related Work"].level == 1
        assert section_map["Dense Retrieval"].level == 2
        assert section_map["Bi-Encoder Models"].level == 3

    def test_prose_is_nonempty(self, simple_tex: Path) -> None:
        sections = extract_sections(simple_tex)
        for section in sections:
            assert len(section.prose) > 0, f"Empty prose in section '{section.heading}'"

    def test_prose_content_correct(self, simple_tex: Path) -> None:
        sections = extract_sections(simple_tex)
        intro = next(s for s in sections if s.heading == "Introduction")
        assert "retrieval-augmented generation" in intro.prose
        assert "citation graphs" in intro.prose

    def test_skips_figure_and_table_content(self, tex_with_figures_tables: Path) -> None:
        sections = extract_sections(tex_with_figures_tables)
        assert len(sections) >= 1
        results = sections[0]
        assert "state-of-the-art" in results.prose
        assert "3.5 point improvement" in results.prose
        # Figure and table captions should NOT be in prose
        assert "This figure caption should NOT appear" not in results.prose
        assert "This table caption should NOT appear" not in results.prose

    def test_strips_comments(self, tex_with_formatting: Path) -> None:
        sections = extract_sections(tex_with_formatting)
        methods = next(s for s in sections if s.heading == "Methods")
        assert "This is a comment" not in methods.prose

    def test_preserves_formatted_text(self, tex_with_formatting: Path) -> None:
        sections = extract_sections(tex_with_formatting)
        methods = next(s for s in sections if s.heading == "Methods")
        assert "bold text" in methods.prose
        assert "italic text" in methods.prose

    def test_inlines_footnotes(self, tex_with_formatting: Path) -> None:
        sections = extract_sections(tex_with_formatting)
        methods = next(s for s in sections if s.heading == "Methods")
        assert "See Appendix A for details" in methods.prose

    def test_strips_label_and_ref(self, tex_with_formatting: Path) -> None:
        sections = extract_sections(tex_with_formatting)
        methods = next(s for s in sections if s.heading == "Methods")
        # \label and \ref content should not appear as separate text
        assert "sec:results" not in methods.prose
        assert "sec:methods" not in methods.prose

    def test_abstract_environment_included(self, tex_with_abstract: Path) -> None:
        sections = extract_sections(tex_with_abstract)
        # Abstract content should appear somewhere (in Preamble section before first \section)
        all_prose = " ".join(s.prose for s in sections)
        assert "multi-hop reasoning" in all_prose

    def test_paragraph_level_heading(self, tex_with_paragraph: Path) -> None:
        sections = extract_sections(tex_with_paragraph)
        headings = {s.heading: s.level for s in sections}
        assert "Step One" in headings
        assert headings["Step One"] == 4
        assert headings["Step Two"] == 4

    def test_raw_latex_present(self, simple_tex: Path) -> None:
        sections = extract_sections(simple_tex)
        for section in sections:
            assert len(section.raw_latex) > 0

    def test_section_is_pydantic_model(self, simple_tex: Path) -> None:
        sections = extract_sections(simple_tex)
        assert len(sections) > 0
        section = sections[0]
        assert isinstance(section, Section)
        # Check it serializes correctly
        data = section.model_dump()
        assert "heading" in data
        assert "level" in data
        assert "prose" in data
        assert "raw_latex" in data
