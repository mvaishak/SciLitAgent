"""LaTeX AST walker for extracting prose, sections, equations, and citations.

M1-T06: prose and section extraction
M1-T07: equation and citation extraction
"""

import logging
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from pylatexenc.latexwalker import (
    LatexCharsNode,
    LatexCommentNode,
    LatexEnvironmentNode,
    LatexGroupNode,
    LatexMacroNode,
    LatexMathNode,
    LatexWalker,
)

logger = logging.getLogger(__name__)

# Section macros mapped to their nesting level
_SECTION_MACROS: dict[str, int] = {
    "section": 1,
    "subsection": 2,
    "subsubsection": 3,
    "paragraph": 4,
}

# Environments to skip entirely during prose extraction
_SKIP_ENVIRONMENTS: frozenset[str] = frozenset({
    "figure", "figure*", "table", "table*",
    "equation", "equation*", "align", "align*",
    "eqnarray", "eqnarray*", "gather", "gather*",
    "multline", "multline*", "flalign", "flalign*",
    "tikzpicture", "lstlisting", "verbatim",
    "thebibliography",
})

# Macros whose content we strip (not rendered as prose)
_STRIP_MACROS: frozenset[str] = frozenset({
    "label", "ref", "eqref", "pageref", "autoref",
    "cite", "citep", "citet", "citealt", "citealp",
    "citeauthor", "citeyear", "nocite",
    "bibliography", "bibliographystyle",
    "includegraphics", "input", "include",
    "usepackage", "newcommand", "renewcommand",
    "def", "let", "DeclareMathOperator",
    "maketitle", "tableofcontents",
})


class Section(BaseModel):
    """A section extracted from a LaTeX document."""

    model_config = ConfigDict(strict=True)

    heading: str
    level: int
    prose: str
    raw_latex: str


def _extract_text_from_group(group_node: LatexGroupNode) -> str:
    """Extract plain text from a LatexGroupNode (e.g., section title braces)."""
    if group_node.nodelist is None:
        return ""
    parts: list[str] = []
    for node in group_node.nodelist:
        if isinstance(node, LatexCharsNode):
            parts.append(node.chars)
        elif isinstance(node, LatexGroupNode):
            parts.append(_extract_text_from_group(node))
        elif isinstance(node, LatexMacroNode):
            # Handle things like \textbf{word} inside headings
            if node.nodeargd and node.nodeargd.argnlist:
                for arg in node.nodeargd.argnlist:
                    if isinstance(arg, LatexGroupNode):
                        parts.append(_extract_text_from_group(arg))
    return "".join(parts)


def _get_macro_name(node: LatexMacroNode) -> str:
    """Get the macro name, stripping the leading backslash."""
    return node.macroname


def _extract_prose_from_nodes(
    nodes: list,  # noqa: ANN401 — pylatexenc node types
    skip_environments: frozenset[str] = _SKIP_ENVIRONMENTS,
) -> str:
    """Recursively extract prose text from a list of pylatexenc AST nodes.

    Skips comments, specified environments, and stripped macros.
    Inlines footnote text in parentheses.
    """
    parts: list[str] = []

    for node in nodes:
        if isinstance(node, LatexCharsNode):
            parts.append(node.chars)

        elif isinstance(node, LatexCommentNode):
            continue

        elif isinstance(node, LatexMacroNode):
            macro_name = _get_macro_name(node)

            if macro_name in _STRIP_MACROS:
                continue

            if macro_name in _SECTION_MACROS:
                # Section macros are structural; don't include heading text in prose
                continue

            if macro_name == "footnote":
                # Inline footnote text
                if node.nodeargd and node.nodeargd.argnlist:
                    for arg in node.nodeargd.argnlist:
                        if isinstance(arg, LatexGroupNode):
                            footnote_text = _extract_prose_from_nodes(
                                arg.nodelist or [],
                                skip_environments,
                            )
                            parts.append(f" ({footnote_text.strip()})")
                continue

            # For other macros with arguments (e.g., \textbf, \emph),
            # extract text from their arguments
            if node.nodeargd and node.nodeargd.argnlist:
                for arg in node.nodeargd.argnlist:
                    if isinstance(arg, LatexGroupNode):
                        inner = _extract_prose_from_nodes(
                            arg.nodelist or [],
                            skip_environments,
                        )
                        parts.append(inner)

        elif isinstance(node, LatexEnvironmentNode):
            env_name = node.environmentname
            if env_name in skip_environments:
                continue
            # For non-skipped environments (e.g., itemize, enumerate, abstract),
            # recurse into content
            if node.nodelist:
                inner = _extract_prose_from_nodes(node.nodelist, skip_environments)
                parts.append(inner)

        elif isinstance(node, LatexGroupNode):
            if node.nodelist:
                inner = _extract_prose_from_nodes(node.nodelist, skip_environments)
                parts.append(inner)

        elif isinstance(node, LatexMathNode):
            # Inline math — keep as-is for now (M1-T07 will handle equation extraction)
            parts.append(node.latex_verbatim())

    return "".join(parts)


def _clean_prose(text: str) -> str:
    """Normalize whitespace and clean up extracted prose text."""
    # Collapse multiple whitespace/newlines into single spaces
    text = re.sub(r"\s+", " ", text)
    # Remove leading/trailing whitespace
    text = text.strip()
    return text


def extract_sections(tex_path: Path) -> list[Section]:
    """Extract sections with prose from a LaTeX source file.

    Parses the LaTeX AST using pylatexenc and extracts:
    - Section headings at all levels (section, subsection, subsubsection, paragraph)
    - Prose text within each section (comments stripped, figures/tables skipped)
    - Footnotes inlined in parentheses

    Content before the first section heading is placed in a section
    with heading "Preamble" at level 0.

    Args:
        tex_path: Path to the .tex file to parse.

    Returns:
        List of Section objects with heading, level, prose, and raw_latex.
    """
    content = tex_path.read_text(encoding="utf-8", errors="ignore")

    try:
        walker = LatexWalker(content, tolerant_parsing=True)
        nodes, _, _ = walker.get_latex_nodes()
    except Exception:
        logger.error("Failed to parse LaTeX AST for %s", tex_path.name)
        raise

    # Find the document environment if it exists
    doc_nodes = nodes
    for node in nodes:
        if (
            isinstance(node, LatexEnvironmentNode)
            and node.environmentname == "document"
        ):
            doc_nodes = node.nodelist or []
            break

    # Split nodes into sections
    sections: list[Section] = []
    current_heading = "Preamble"
    current_level = 0
    current_nodes: list = []
    current_raw_start = 0

    # Track indices to skip (group nodes consumed as section headings)
    skip_indices: set[int] = set()

    for i, node in enumerate(doc_nodes):
        if i in skip_indices:
            continue

        if isinstance(node, LatexMacroNode) and _get_macro_name(node) in _SECTION_MACROS:
            # Flush the current section
            if current_nodes:
                prose = _clean_prose(_extract_prose_from_nodes(current_nodes))
                raw_end = node.pos
                raw_latex = content[current_raw_start:raw_end].strip()
                if prose:
                    sections.append(Section(
                        heading=current_heading,
                        level=current_level,
                        prose=prose,
                        raw_latex=raw_latex,
                    ))

            # Start a new section
            macro_name = _get_macro_name(node)
            current_level = _SECTION_MACROS[macro_name]

            # Extract heading text from the macro's arguments
            heading_text = ""
            if node.nodeargd and node.nodeargd.argnlist:
                for arg in node.nodeargd.argnlist:
                    if isinstance(arg, LatexGroupNode):
                        heading_text = _extract_text_from_group(arg)
                        break

            # pylatexenc may not parse args for \paragraph etc. —
            # if no args found, consume the next group node as heading
            if not heading_text:
                for j in range(i + 1, len(doc_nodes)):
                    next_node = doc_nodes[j]
                    if isinstance(next_node, LatexGroupNode):
                        heading_text = _extract_text_from_group(next_node)
                        skip_indices.add(j)
                        break
                    if not isinstance(next_node, LatexCommentNode):
                        break  # non-comment, non-group — stop looking

            current_heading = heading_text or f"Untitled {macro_name}"
            current_nodes = []
            # raw_latex starts after this macro (and consumed heading group)
            current_raw_start = node.pos + node.len
        else:
            current_nodes.append(node)

    # Flush the last section
    if current_nodes:
        prose = _clean_prose(_extract_prose_from_nodes(current_nodes))
        raw_latex = content[current_raw_start:].strip()
        if prose:
            sections.append(Section(
                heading=current_heading,
                level=current_level,
                prose=prose,
                raw_latex=raw_latex,
            ))

    logger.info(
        "Extracted %d sections from %s",
        len(sections),
        tex_path.name,
    )
    return sections


# ---------------------------------------------------------------------------
# M1-T07: Equation and citation extraction
# ---------------------------------------------------------------------------

# Block equation environments
_BLOCK_EQUATION_ENVS: frozenset[str] = frozenset({
    "equation", "equation*", "align", "align*",
    "eqnarray", "eqnarray*", "gather", "gather*",
    "multline", "multline*", "flalign", "flalign*",
})

# Citation macros
_CITE_MACROS: frozenset[str] = frozenset({
    "cite", "citep", "citet", "citealt", "citealp",
    "citeauthor", "citeyear",
})


class EquationChunk(BaseModel):
    """An equation extracted from a LaTeX document."""

    model_config = ConfigDict(strict=True)

    latex_source: str
    equation_type: str  # "block" or "inline"
    section_heading: str
    surrounding_sentence: str


class CitationEntry(BaseModel):
    """A citation reference extracted from a LaTeX document."""

    model_config = ConfigDict(strict=True)

    cite_key: str
    surrounding_sentence: str
    section_heading: str


class BibEntry(BaseModel):
    """A bibliography entry extracted from a LaTeX document."""

    model_config = ConfigDict(strict=True)

    cite_key: str
    raw_text: str


def _get_surrounding_sentence(content: str, pos: int, context_chars: int = 200) -> str:
    """Extract the sentence surrounding a position in the source text."""
    start = max(0, pos - context_chars)
    end = min(len(content), pos + context_chars)
    fragment = content[start:end]
    # Clean up LaTeX noise
    fragment = re.sub(r"%[^\n]*", "", fragment)  # strip comments
    fragment = re.sub(r"\s+", " ", fragment).strip()
    return fragment


def _current_section_heading(
    sections: list[Section],
    pos: int,
    content: str,
) -> str:
    """Determine which section heading covers a given character position."""
    # Walk through section macros in the content to find which section we're in
    # Use a simple regex approach since we need character positions
    heading = "Preamble"
    for match in re.finditer(
        r"\\(section|subsection|subsubsection|paragraph)\s*\{([^}]*)\}",
        content,
    ):
        if match.start() > pos:
            break
        heading = match.group(2).strip()
    return heading


def _count_surrounding_words(content: str, pos: int, radius: int = 200) -> int:
    """Count words in the text surrounding a position (excluding LaTeX commands)."""
    start = max(0, pos - radius)
    end = min(len(content), pos + radius)
    fragment = content[start:end]
    # Strip LaTeX commands and math
    fragment = re.sub(r"\\[a-zA-Z]+(\{[^}]*\})*", " ", fragment)
    fragment = re.sub(r"\$[^$]*\$", " ", fragment)
    words = fragment.split()
    return len(words)


def extract_equations(tex_path: Path) -> list[EquationChunk]:
    """Extract equations from a LaTeX source file.

    Extracts:
    - Block equations: \\begin{equation}, \\begin{align}, $$...$$ environments
    - Inline equations: $...$ — only when surrounded by >= 10 words
      (avoids capturing lone variable names)

    Args:
        tex_path: Path to the .tex file to parse.

    Returns:
        List of EquationChunk objects.
    """
    content = tex_path.read_text(encoding="utf-8", errors="ignore")
    equations: list[EquationChunk] = []

    try:
        walker = LatexWalker(content, tolerant_parsing=True)
        nodes, _, _ = walker.get_latex_nodes()
    except Exception:
        logger.error("Failed to parse LaTeX AST for equations in %s", tex_path.name)
        raise

    # Find document body
    doc_nodes = nodes
    for node in nodes:
        if (
            isinstance(node, LatexEnvironmentNode)
            and node.environmentname == "document"
        ):
            doc_nodes = node.nodelist or []
            break

    def _walk_for_equations(node_list: list) -> None:  # noqa: ANN401
        for node in node_list:
            if isinstance(node, LatexEnvironmentNode):
                if node.environmentname in _BLOCK_EQUATION_ENVS:
                    # Block equation environment
                    latex_src = node.latex_verbatim()
                    # Extract just the content inside the environment
                    inner = content[node.pos:node.pos + node.len]
                    equations.append(EquationChunk(
                        latex_source=inner.strip(),
                        equation_type="block",
                        section_heading=_current_section_heading([], node.pos, content),
                        surrounding_sentence=_get_surrounding_sentence(content, node.pos),
                    ))
                elif node.nodelist:
                    _walk_for_equations(node.nodelist)

            elif isinstance(node, LatexMathNode):
                latex_src = node.latex_verbatim()
                if node.displaytype == "display":
                    # $$...$$ display math
                    equations.append(EquationChunk(
                        latex_source=latex_src.strip(),
                        equation_type="block",
                        section_heading=_current_section_heading([], node.pos, content),
                        surrounding_sentence=_get_surrounding_sentence(content, node.pos),
                    ))
                else:
                    # $...$ inline math — only if >= 10 surrounding words
                    if _count_surrounding_words(content, node.pos) >= 10:
                        equations.append(EquationChunk(
                            latex_source=latex_src.strip(),
                            equation_type="inline",
                            section_heading=_current_section_heading([], node.pos, content),
                            surrounding_sentence=_get_surrounding_sentence(content, node.pos),
                        ))

            elif isinstance(node, LatexGroupNode):
                if node.nodelist:
                    _walk_for_equations(node.nodelist)
            elif isinstance(node, LatexMacroNode):
                if node.nodeargd and node.nodeargd.argnlist:
                    for arg in node.nodeargd.argnlist:
                        if arg and hasattr(arg, "nodelist") and arg.nodelist:
                            _walk_for_equations(arg.nodelist)

    _walk_for_equations(doc_nodes)

    logger.info(
        "Extracted %d equations (%d block, %d inline) from %s",
        len(equations),
        sum(1 for e in equations if e.equation_type == "block"),
        sum(1 for e in equations if e.equation_type == "inline"),
        tex_path.name,
    )
    return equations


def extract_citations(tex_path: Path) -> list[CitationEntry]:
    r"""Extract citation entries from a LaTeX source file.

    Handles \cite{}, \citep{}, \citet{}, and multi-key citations
    like \cite{vaswani2017, devlin2019}.

    Args:
        tex_path: Path to the .tex file to parse.

    Returns:
        List of CitationEntry objects, one per cite key.
    """
    content = tex_path.read_text(encoding="utf-8", errors="ignore")
    citations: list[CitationEntry] = []

    # Use regex to find all citation macros — more reliable than AST for this
    cite_pattern = re.compile(
        r"\\(cite[a-z]*)\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}",
    )

    for match in cite_pattern.finditer(content):
        macro = match.group(1)
        if macro not in _CITE_MACROS:
            continue

        keys_str = match.group(2)
        keys = [k.strip() for k in keys_str.split(",") if k.strip()]

        surrounding = _get_surrounding_sentence(content, match.start())
        heading = _current_section_heading([], match.start(), content)

        for key in keys:
            citations.append(CitationEntry(
                cite_key=key,
                surrounding_sentence=surrounding,
                section_heading=heading,
            ))

    logger.info("Extracted %d citation entries from %s", len(citations), tex_path.name)
    return citations


def extract_bibliography(tex_path: Path) -> list[BibEntry]:
    r"""Extract bibliography entries from a LaTeX source file.

    Parses \bibitem entries and extracts cite key + raw text.

    Args:
        tex_path: Path to the .tex file to parse.

    Returns:
        List of BibEntry objects.
    """
    content = tex_path.read_text(encoding="utf-8", errors="ignore")
    entries: list[BibEntry] = []

    # Match \bibitem{key} followed by text until next \bibitem or \end{thebibliography}
    bibitem_pattern = re.compile(
        r"\\bibitem\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}\s*(.*?)(?=\\bibitem|\\end\{thebibliography\}|\Z)",
        re.DOTALL,
    )

    for match in bibitem_pattern.finditer(content):
        cite_key = match.group(1).strip()
        raw_text = re.sub(r"\s+", " ", match.group(2)).strip()
        if cite_key:
            entries.append(BibEntry(cite_key=cite_key, raw_text=raw_text))

    logger.info("Extracted %d bibliography entries from %s", len(entries), tex_path.name)
    return entries
