"""Core data models used across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class ChunkType(str, Enum):
    PROSE = "prose"
    EQUATION_BLOCK = "equation_block"
    EQUATION_INLINE = "equation_inline"
    ABSTRACT = "abstract"
    REFERENCE = "reference"


@dataclass
class ParsedChunk:
    chunk_id: str
    paper_id: str
    arxiv_id: str
    section_heading: str
    chunk_type: ChunkType
    content: str
    char_offset: int
    equation_annotation: Optional[str] = None  # NL annotation for equation chunks


@dataclass
class CitationEdge:
    source_arxiv_id: str
    target_arxiv_id: str
    relationship: str  # "cites", "cited_by", "co_cited"
    context_sentence: Optional[str] = None  # sentence surrounding the \cite{} call


@dataclass
class ParsedPaper:
    arxiv_id: str
    title: str
    authors: list[str]
    chunks: list[ParsedChunk] = field(default_factory=list)
    cite_keys: list[str] = field(default_factory=list)
    source_type: str = "latex"  # "latex" or "abstract_only"


@dataclass
class BenchmarkClaim:
    paper_arxiv_id: str
    model_name: str
    dataset_name: str
    metric_name: str
    metric_value: float
    section: str


@dataclass
class ContradictionFlag:
    claim_a: BenchmarkClaim
    claim_b: BenchmarkClaim
    description: str


@dataclass
class SynthesisResult:
    answer: str
    attributions: list[dict]  # [{"claim": str, "source": "[Author, Year, Section]"}]
    contradiction_flags: list[ContradictionFlag] = field(default_factory=list)
    graph_hops_taken: int = 0
    papers_used: list[str] = field(default_factory=list)
