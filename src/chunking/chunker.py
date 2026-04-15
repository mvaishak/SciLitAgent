"""LaTeX-aware chunker producing typed Chunk objects ready for embedding.

M1-T08: Splits parsed documents into prose, equation, and abstract chunks
with configurable token targets and sentence-boundary-aware splitting.
"""

import hashlib
import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.parsing.latex_parser import (
    EquationChunk,
    Section,
    extract_equations,
    extract_sections,
)

logger = logging.getLogger(__name__)

_TARGET_TOKENS_MIN = 400
_TARGET_TOKENS_MAX = 600
_HARD_MAX_TOKENS = 650


class Chunk(BaseModel):
    """A typed chunk ready for embedding and storage."""

    model_config = ConfigDict(strict=True)

    chunk_id: str
    arxiv_id: str
    chunk_type: str  # "prose", "equation_block", "equation_inline", "abstract"
    text: str
    latex_source: str | None
    section_heading: str
    char_offset: int
    metadata: dict[str, str | int | float | bool | None]
    annotation: str | None = None


class ParsedDocument(BaseModel):
    """A fully parsed LaTeX document ready for chunking."""

    model_config = ConfigDict(strict=True)

    arxiv_id: str
    sections: list[Section]
    equations: list[EquationChunk]
    abstract_text: str | None = None


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English text."""
    return max(1, len(text) // 4)


def _sentence_split(text: str) -> list[str]:
    """Split text into sentences using nltk."""
    try:
        import nltk
        return nltk.sent_tokenize(text)
    except Exception:
        # Fallback: split on period + space
        parts = text.split(". ")
        return [p + "." if i < len(parts) - 1 else p for i, p in enumerate(parts)]


def _chunk_prose(
    text: str,
    arxiv_id: str,
    section_heading: str,
    base_offset: int,
) -> list[Chunk]:
    """Split prose text into chunks respecting sentence boundaries."""
    sentences = _sentence_split(text)
    if not sentences:
        return []

    chunks: list[Chunk] = []
    current_sentences: list[str] = []
    current_tokens = 0
    current_offset = base_offset

    for sentence in sentences:
        sentence_tokens = _estimate_tokens(sentence)

        # If adding this sentence would exceed max, flush current chunk
        if current_sentences and current_tokens + sentence_tokens > _TARGET_TOKENS_MAX:
            chunk_text = " ".join(current_sentences)
            chunk_id = f"{arxiv_id}_prose_{current_offset}"
            chunks.append(Chunk(
                chunk_id=chunk_id,
                arxiv_id=arxiv_id,
                chunk_type="prose",
                text=chunk_text,
                latex_source=None,
                section_heading=section_heading,
                char_offset=current_offset,
                metadata={},
            ))
            current_offset += len(chunk_text)
            current_sentences = []
            current_tokens = 0

        current_sentences.append(sentence)
        current_tokens += sentence_tokens

    # Flush remaining
    if current_sentences:
        chunk_text = " ".join(current_sentences)
        chunk_id = f"{arxiv_id}_prose_{current_offset}"
        chunks.append(Chunk(
            chunk_id=chunk_id,
            arxiv_id=arxiv_id,
            chunk_type="prose",
            text=chunk_text,
            latex_source=None,
            section_heading=section_heading,
            char_offset=current_offset,
            metadata={},
        ))

    return chunks


def chunk_document(parsed_doc: ParsedDocument) -> list[Chunk]:
    """Produce typed Chunk objects from a parsed LaTeX document.

    Chunking rules:
    - Prose: split on paragraph/sentence boundaries; target 400-600 tokens;
      never split mid-sentence.
    - Each equation is its own chunk regardless of length (atomic unit rule).
    - Abstract text becomes a single "abstract" chunk.
    - All chunk IDs are unique: "{arxiv_id}_{chunk_type}_{char_offset}".
    """
    chunks: list[Chunk] = []
    char_offset = 0

    # Abstract chunk
    if parsed_doc.abstract_text:
        chunk_id = f"{parsed_doc.arxiv_id}_abstract_{char_offset}"
        chunks.append(Chunk(
            chunk_id=chunk_id,
            arxiv_id=parsed_doc.arxiv_id,
            chunk_type="abstract",
            text=parsed_doc.abstract_text,
            latex_source=None,
            section_heading="Abstract",
            char_offset=char_offset,
            metadata={},
        ))
        char_offset += len(parsed_doc.abstract_text)

    # Prose chunks from sections
    for section in parsed_doc.sections:
        if section.heading == "Preamble" and not section.prose.strip():
            continue

        # Check if this section's prose is the abstract
        if section.heading == "Preamble" and parsed_doc.abstract_text:
            # Abstract already handled; check if prose is just the abstract
            if section.prose.strip() == parsed_doc.abstract_text.strip():
                continue

        prose_chunks = _chunk_prose(
            section.prose,
            parsed_doc.arxiv_id,
            section.heading,
            char_offset,
        )
        for chunk in prose_chunks:
            char_offset = chunk.char_offset + len(chunk.text)
        chunks.extend(prose_chunks)

    # Equation chunks — each is atomic
    for eq in parsed_doc.equations:
        chunk_type = f"equation_{eq.equation_type}"
        chunk_id = f"{parsed_doc.arxiv_id}_{chunk_type}_{char_offset}"
        chunks.append(Chunk(
            chunk_id=chunk_id,
            arxiv_id=parsed_doc.arxiv_id,
            chunk_type=chunk_type,
            text=eq.surrounding_sentence,
            latex_source=eq.latex_source,
            section_heading=eq.section_heading,
            char_offset=char_offset,
            metadata={"equation_type": eq.equation_type},
        ))
        char_offset += len(eq.latex_source)

    # Verify uniqueness of chunk IDs
    ids = [c.chunk_id for c in chunks]
    if len(ids) != len(set(ids)):
        logger.warning(
            "Duplicate chunk IDs detected for %s — adding hash suffixes",
            parsed_doc.arxiv_id,
        )
        seen: set[str] = set()
        for chunk in chunks:
            if chunk.chunk_id in seen:
                suffix = hashlib.sha256(chunk.text.encode()).hexdigest()[:8]
                chunk.chunk_id = f"{chunk.chunk_id}_{suffix}"
            seen.add(chunk.chunk_id)

    logger.info(
        "Chunked %s: %d chunks (prose=%d, eq_block=%d, eq_inline=%d, abstract=%d)",
        parsed_doc.arxiv_id,
        len(chunks),
        sum(1 for c in chunks if c.chunk_type == "prose"),
        sum(1 for c in chunks if c.chunk_type == "equation_block"),
        sum(1 for c in chunks if c.chunk_type == "equation_inline"),
        sum(1 for c in chunks if c.chunk_type == "abstract"),
    )
    return chunks
