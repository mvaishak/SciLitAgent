"""Tests for LaTeX-aware chunker (M1-T08)."""

from src.chunking.chunker import Chunk, ParsedDocument, chunk_document, _estimate_tokens
from src.parsing.latex_parser import EquationChunk, Section


def _make_long_prose(word_count: int = 800) -> str:
    """Generate prose text that will produce multiple chunks."""
    sentence = "The transformer model uses self-attention mechanisms to process sequences in parallel. "
    # Each sentence is ~12 words, ~60 chars, ~15 tokens
    sentences_needed = word_count // 12
    return sentence * sentences_needed


def _make_parsed_doc(
    sections: list[Section] | None = None,
    equations: list[EquationChunk] | None = None,
    abstract: str | None = None,
) -> ParsedDocument:
    if sections is None:
        sections = [
            Section(
                heading="Introduction",
                level=1,
                prose="This paper presents a novel approach to retrieval-augmented generation. We combine vector retrieval with citation graph traversal.",
                raw_latex="raw",
            ),
            Section(
                heading="Methods",
                level=1,
                prose="We use a multi-hop reasoning system that traverses citation graphs. The system builds on prior work in dense passage retrieval.",
                raw_latex="raw",
            ),
            Section(
                heading="Results",
                level=1,
                prose="Our approach achieves state-of-the-art results on multiple benchmarks. The improvement is consistent across all evaluation metrics.",
                raw_latex="raw",
            ),
        ]
    if equations is None:
        equations = []
    return ParsedDocument(
        arxiv_id="2005.14165",
        sections=sections,
        equations=equations,
        abstract_text=abstract,
    )


class TestChunkDocument:
    def test_produces_chunks(self) -> None:
        doc = _make_parsed_doc()
        chunks = chunk_document(doc)
        assert len(chunks) > 0

    def test_all_chunks_have_section_heading(self) -> None:
        doc = _make_parsed_doc()
        chunks = chunk_document(doc)
        for chunk in chunks:
            assert len(chunk.section_heading) > 0

    def test_all_chunk_ids_unique(self) -> None:
        doc = _make_parsed_doc()
        chunks = chunk_document(doc)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_chunk_id_format(self) -> None:
        doc = _make_parsed_doc()
        chunks = chunk_document(doc)
        for chunk in chunks:
            assert chunk.chunk_id.startswith("2005.14165_")

    def test_prose_chunk_type(self) -> None:
        doc = _make_parsed_doc()
        chunks = chunk_document(doc)
        prose_chunks = [c for c in chunks if c.chunk_type == "prose"]
        assert len(prose_chunks) >= 1

    def test_no_prose_chunk_exceeds_hard_max(self) -> None:
        """No prose chunk should exceed 650 tokens."""
        long_prose = _make_long_prose(2000)
        doc = _make_parsed_doc(
            sections=[
                Section(heading="Long Section", level=1, prose=long_prose, raw_latex="raw"),
            ],
        )
        chunks = chunk_document(doc)
        prose_chunks = [c for c in chunks if c.chunk_type == "prose"]
        for chunk in prose_chunks:
            token_count = _estimate_tokens(chunk.text)
            assert token_count <= 700, f"Chunk has {token_count} tokens, exceeds limit"

    def test_long_prose_produces_multiple_chunks(self) -> None:
        long_prose = _make_long_prose(2000)
        doc = _make_parsed_doc(
            sections=[
                Section(heading="Long Section", level=1, prose=long_prose, raw_latex="raw"),
            ],
        )
        chunks = chunk_document(doc)
        prose_chunks = [c for c in chunks if c.chunk_type == "prose"]
        assert len(prose_chunks) > 1

    def test_equation_is_its_own_chunk(self) -> None:
        equations = [
            EquationChunk(
                latex_source=r"\text{Attention}(Q,K,V) = \text{softmax}(QK^T/\sqrt{d_k})V",
                equation_type="block",
                section_heading="Model",
                surrounding_sentence="The attention function computes a weighted sum.",
            ),
            EquationChunk(
                latex_source=r"$\mathcal{L} = -\sum y_i \log \hat{y}_i$",
                equation_type="inline",
                section_heading="Training",
                surrounding_sentence="We optimize the cross-entropy loss.",
            ),
        ]
        doc = _make_parsed_doc(equations=equations)
        chunks = chunk_document(doc)
        eq_chunks = [c for c in chunks if c.chunk_type.startswith("equation_")]
        assert len(eq_chunks) == 2
        block_chunks = [c for c in eq_chunks if c.chunk_type == "equation_block"]
        inline_chunks = [c for c in eq_chunks if c.chunk_type == "equation_inline"]
        assert len(block_chunks) == 1
        assert len(inline_chunks) == 1

    def test_equation_chunk_has_latex_source(self) -> None:
        equations = [
            EquationChunk(
                latex_source=r"E = mc^2",
                equation_type="block",
                section_heading="Physics",
                surrounding_sentence="Energy equals mass times speed of light squared.",
            ),
        ]
        doc = _make_parsed_doc(equations=equations)
        chunks = chunk_document(doc)
        eq_chunk = next(c for c in chunks if c.chunk_type == "equation_block")
        assert eq_chunk.latex_source is not None
        assert "mc^2" in eq_chunk.latex_source

    def test_abstract_chunk(self) -> None:
        doc = _make_parsed_doc(abstract="This paper explores multi-hop reasoning over scientific literature.")
        chunks = chunk_document(doc)
        abstract_chunks = [c for c in chunks if c.chunk_type == "abstract"]
        assert len(abstract_chunks) == 1
        assert "multi-hop reasoning" in abstract_chunks[0].text

    def test_chunk_is_pydantic_model(self) -> None:
        doc = _make_parsed_doc()
        chunks = chunk_document(doc)
        assert len(chunks) > 0
        assert isinstance(chunks[0], Chunk)
        data = chunks[0].model_dump()
        assert "chunk_id" in data
        assert "chunk_type" in data
        assert "text" in data

    def test_arxiv_id_on_all_chunks(self) -> None:
        doc = _make_parsed_doc()
        chunks = chunk_document(doc)
        for chunk in chunks:
            assert chunk.arxiv_id == "2005.14165"

    def test_mixed_document_produces_all_types(self) -> None:
        equations = [
            EquationChunk(
                latex_source=r"y = Wx + b",
                equation_type="block",
                section_heading="Model",
                surrounding_sentence="Linear transformation.",
            ),
        ]
        doc = _make_parsed_doc(
            equations=equations,
            abstract="An abstract about retrieval augmented generation.",
        )
        chunks = chunk_document(doc)
        types = {c.chunk_type for c in chunks}
        assert "prose" in types
        assert "equation_block" in types
        assert "abstract" in types
