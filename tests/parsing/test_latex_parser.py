"""Tests for LaTeX AST walker (M1-T06 prose/sections, M1-T07 equations/citations)."""

from pathlib import Path

import pytest

from src.parsing.latex_parser import (
    BibEntry,
    CitationEntry,
    EquationChunk,
    Section,
    extract_bibliography,
    extract_citations,
    extract_equations,
    extract_sections,
)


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


# ---------------------------------------------------------------------------
# M1-T07: Equation extraction tests
# ---------------------------------------------------------------------------


@pytest.fixture()
def tex_with_equations(tmp_path: Path) -> Path:
    """A document with block and inline equations."""
    content = r"""\documentclass{article}
\begin{document}

\section{Model Architecture}
The transformer model uses self-attention to capture long-range dependencies
in the input sequence. The attention function computes a weighted sum of values.

\begin{equation}
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\end{equation}

The output is then passed through a feed-forward network with ReLU activation.

\begin{align}
\text{FFN}(x) &= \max(0, xW_1 + b_1)W_2 + b_2 \\
h &= \text{LayerNorm}(x + \text{FFN}(x))
\end{align}

The loss function used for training is the standard cross-entropy loss
$\mathcal{L} = -\sum_{i} y_i \log(\hat{y}_i)$ applied over the vocabulary.

We define the model dimension as $d$ throughout.

The perplexity is computed as $$\text{PPL} = \exp\left(-\frac{1}{N}\sum_{i=1}^{N}\log p(w_i)\right)$$ for evaluation.

\end{document}
"""
    tex_path = tmp_path / "equations.tex"
    tex_path.write_text(content, encoding="utf-8")
    return tex_path


class TestExtractEquations:
    def test_extracts_block_equations(self, tex_with_equations: Path) -> None:
        equations = extract_equations(tex_with_equations)
        block_eqs = [e for e in equations if e.equation_type == "block"]
        assert len(block_eqs) >= 2  # equation env + align env

    def test_extracts_inline_equations_with_context(self, tex_with_equations: Path) -> None:
        equations = extract_equations(tex_with_equations)
        inline_eqs = [e for e in equations if e.equation_type == "inline"]
        # The cross-entropy loss inline equation has sufficient context
        assert len(inline_eqs) >= 1

    def test_block_equation_contains_latex(self, tex_with_equations: Path) -> None:
        equations = extract_equations(tex_with_equations)
        block_eqs = [e for e in equations if e.equation_type == "block"]
        # At least one should contain "Attention" or "softmax"
        sources = " ".join(e.latex_source for e in block_eqs)
        assert "softmax" in sources or "Attention" in sources

    def test_equation_has_section_heading(self, tex_with_equations: Path) -> None:
        equations = extract_equations(tex_with_equations)
        for eq in equations:
            assert len(eq.section_heading) > 0

    def test_equation_has_surrounding_sentence(self, tex_with_equations: Path) -> None:
        equations = extract_equations(tex_with_equations)
        for eq in equations:
            assert len(eq.surrounding_sentence) > 0

    def test_display_math_is_block(self, tex_with_equations: Path) -> None:
        equations = extract_equations(tex_with_equations)
        block_eqs = [e for e in equations if e.equation_type == "block"]
        # $$...$$ display math should be classified as block
        ppl_eqs = [e for e in block_eqs if "PPL" in e.latex_source or "exp" in e.latex_source]
        assert len(ppl_eqs) >= 1

    def test_equation_is_pydantic_model(self, tex_with_equations: Path) -> None:
        equations = extract_equations(tex_with_equations)
        assert len(equations) > 0
        assert isinstance(equations[0], EquationChunk)
        data = equations[0].model_dump()
        assert "latex_source" in data
        assert "equation_type" in data


# ---------------------------------------------------------------------------
# M1-T07: Citation extraction tests
# ---------------------------------------------------------------------------


@pytest.fixture()
def tex_with_citations(tmp_path: Path) -> Path:
    """A document with various citation styles."""
    content = r"""\documentclass{article}
\begin{document}

\section{Introduction}
Retrieval-augmented generation \cite{lewis2020} has shown strong results.
The approach builds on dense passage retrieval \citep{karpukhin2020}.

\section{Related Work}
Several methods have been proposed \cite{vaswani2017, devlin2019}
for improving language model performance. \citet{brown2020} demonstrated
few-shot learning capabilities. See also \cite[Section 3]{raffel2020}.

\begin{thebibliography}{99}
\bibitem{lewis2020} Lewis et al., Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks, 2020.
\bibitem{karpukhin2020} Karpukhin et al., Dense Passage Retrieval for Open-Domain QA, 2020.
\bibitem{vaswani2017} Vaswani et al., Attention Is All You Need, 2017.
\bibitem{devlin2019} Devlin et al., BERT: Pre-training of Deep Bidirectional Transformers, 2019.
\bibitem{brown2020} Brown et al., Language Models are Few-Shot Learners, 2020.
\bibitem{raffel2020} Raffel et al., Exploring the Limits of Transfer Learning, 2020.
\end{thebibliography}

\end{document}
"""
    tex_path = tmp_path / "citations.tex"
    tex_path.write_text(content, encoding="utf-8")
    return tex_path


class TestExtractCitations:
    def test_extracts_single_cite(self, tex_with_citations: Path) -> None:
        citations = extract_citations(tex_with_citations)
        keys = [c.cite_key for c in citations]
        assert "lewis2020" in keys

    def test_extracts_multi_key_cite(self, tex_with_citations: Path) -> None:
        citations = extract_citations(tex_with_citations)
        keys = [c.cite_key for c in citations]
        assert "vaswani2017" in keys
        assert "devlin2019" in keys

    def test_handles_citep_and_citet(self, tex_with_citations: Path) -> None:
        citations = extract_citations(tex_with_citations)
        keys = [c.cite_key for c in citations]
        assert "karpukhin2020" in keys  # from \citep
        assert "brown2020" in keys      # from \citet

    def test_handles_cite_with_optional_arg(self, tex_with_citations: Path) -> None:
        citations = extract_citations(tex_with_citations)
        keys = [c.cite_key for c in citations]
        assert "raffel2020" in keys  # from \cite[Section 3]{raffel2020}

    def test_citation_has_section_heading(self, tex_with_citations: Path) -> None:
        citations = extract_citations(tex_with_citations)
        for c in citations:
            assert len(c.section_heading) > 0

    def test_citation_has_surrounding_sentence(self, tex_with_citations: Path) -> None:
        citations = extract_citations(tex_with_citations)
        for c in citations:
            assert len(c.surrounding_sentence) > 0

    def test_correct_total_count(self, tex_with_citations: Path) -> None:
        citations = extract_citations(tex_with_citations)
        # lewis2020, karpukhin2020, vaswani2017, devlin2019, brown2020, raffel2020
        assert len(citations) == 6

    def test_citation_is_pydantic_model(self, tex_with_citations: Path) -> None:
        citations = extract_citations(tex_with_citations)
        assert len(citations) > 0
        assert isinstance(citations[0], CitationEntry)


class TestExtractBibliography:
    def test_extracts_bib_entries(self, tex_with_citations: Path) -> None:
        entries = extract_bibliography(tex_with_citations)
        assert len(entries) == 6

    def test_bib_entry_keys(self, tex_with_citations: Path) -> None:
        entries = extract_bibliography(tex_with_citations)
        keys = [e.cite_key for e in entries]
        assert "lewis2020" in keys
        assert "vaswani2017" in keys

    def test_bib_entry_has_raw_text(self, tex_with_citations: Path) -> None:
        entries = extract_bibliography(tex_with_citations)
        for entry in entries:
            assert len(entry.raw_text) > 0

    def test_bib_entry_content(self, tex_with_citations: Path) -> None:
        entries = extract_bibliography(tex_with_citations)
        lewis = next(e for e in entries if e.cite_key == "lewis2020")
        assert "Retrieval-Augmented Generation" in lewis.raw_text

    def test_bib_entry_is_pydantic_model(self, tex_with_citations: Path) -> None:
        entries = extract_bibliography(tex_with_citations)
        assert isinstance(entries[0], BibEntry)
