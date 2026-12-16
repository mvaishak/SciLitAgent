# Technical Reference

## Table of Contents

1. [Data Models](#data-models)
2. [Ingestion Pipeline](#ingestion-pipeline)
3. [LaTeX Parsing](#latex-parsing)
4. [Chunking and Equation Annotation](#chunking-and-equation-annotation)
5. [Citation Graph](#citation-graph)
6. [Vector Retrieval](#vector-retrieval)
7. [LangGraph Orchestrator](#langgraph-orchestrator)
8. [Synthesis Agent](#synthesis-agent)
9. [Contradiction Detector](#contradiction-detector)
10. [Evaluation Framework](#evaluation-framework)
11. [Observability](#observability)
12. [LLM Configuration](#llm-configuration)
13. [Caching Layer](#caching-layer)

---

## Data Models

All shared Pydantic models live in `src/models.py`. All models use `ConfigDict(strict=True)` — no coercion, no silent type conversions.

### Chunk

Represents a single unit of text extracted from a paper. The `chunk_type` field determines how the chunk is embedded and displayed.

```python
class ChunkType(str, Enum):
    PROSE = "prose"
    EQUATION_BLOCK = "equation_block"
    EQUATION_INLINE = "equation_inline"
    ABSTRACT = "abstract"

class Chunk(BaseModel):
    chunk_id: str                    # SHA-256 of (arxiv_id + text)
    arxiv_id: str
    chunk_type: ChunkType
    text: str                        # Raw prose or LaTeX equation string
    annotation: str | None           # GPT-4o-mini description (equation chunks only)
    section: str | None              # Section heading this chunk came from
    page_number: int | None
    cite_keys: list[str]             # \cite{} keys found in this chunk's section
```

**Embedding text**: For `equation_block` and `equation_inline` chunks, the vector store embeds `annotation` (not `text`). For all other types, `text` is embedded directly.

### BenchmarkClaim

Structured representation of a numeric result reported in a paper.

```python
class BenchmarkClaim(BaseModel):
    arxiv_id: str
    model_name: str         # e.g., "RAG", "FiD", "DPR"
    dataset_name: str       # e.g., "Natural Questions", "TriviaQA"
    metric_name: str        # e.g., "Exact Match", "F1"
    metric_value: float
    unit: str | None        # e.g., "%", "points"
    context_chunk_id: str   # Chunk this claim was extracted from
```

### SynthesisResponse

Structured output from the synthesis agent.

```python
class Citation(BaseModel):
    arxiv_id: str
    claim: str              # The specific claim this paper supports

class SynthesisResponse(BaseModel):
    answer: str             # Full answer text
    citations: list[Citation]
    contradictions: list[ContradictionPair]  # Empty if none detected
    confidence: float       # 0.0–1.0
    context_token_count: int
```

### ContradictionPair

```python
class ContradictionPair(BaseModel):
    paper_a_arxiv_id: str
    paper_b_arxiv_id: str
    model_name: str
    dataset_name: str
    metric_name: str
    value_a: float
    value_b: float
    description: str        # Human-readable description of the disagreement
```

---

## Ingestion Pipeline

Entry point: `python -m src.ingestion.ingest`

### Phase 1 — Seed (`src/ingestion/seed.py`)

Reads the 6 hardcoded seed arXiv IDs from `src/ingestion/seeder.py`, calls Semantic Scholar to retrieve their reference and citation lists, and BFS-expands up to 2 hops. Writes `data/seed_manifest.json`.

**Rate limiting**: Semantic Scholar unauthenticated requests are limited to 5,000/day. With a `SEMANTIC_SCHOLAR_API_KEY`, this rises to 100,000/day. The seeder sleeps 0.2s between requests by default.

### Phase 2 — Download (`src/ingestion/arxiv_downloader.py`)

For each arXiv ID in the manifest:
1. Attempts to download `.tar.gz` LaTeX source via `arxiv.org/e-print/{id}`
2. Extracts to a temporary directory
3. Falls back to abstract-only if download fails or archive contains no `.tex` files

### Phase 3 — Parse + Chunk

`src/parsing/root_resolver.py` identifies the root `.tex` file in the archive (looks for `main.tex`, then searches for `\documentclass`, then falls back to the largest `.tex` file).

`src/parsing/latex_parser.py` walks the AST with `pylatexenc.latexwalker` to extract:
- Section structure (headings → section stack)
- Prose text (with LaTeX commands stripped)
- `\begin{equation}` / `\begin{align}` blocks → `equation_block` chunks
- Inline `$...$` math → `equation_inline` chunks  
- `\cite{key1,key2}` → citation keys accumulated per section
- Abstract text → `abstract` chunk

### Phase 4 — Equation Annotation (`src/chunking/equation_annotator.py`)

For each equation chunk, GPT-4o-mini receives the LaTeX string plus the surrounding prose context and generates a one-sentence natural-language description. Result is written to `data/annotation_cache.json` keyed by SHA-256 of the input.

### Phase 5 — Indexing

Each chunk (with annotation substituted for equation text) is embedded with `text-embedding-3-small` and upserted to Qdrant collection `sci_lit_chunks`. Payload includes all `Chunk` fields for retrieval.

### Phase 6 — Graph Construction (`src/graph/citation_graph.py`)

For each paper's citation keys, attempts to resolve them to arXiv IDs using Semantic Scholar's search. Adds directed edges in the NetworkX `DiGraph`. Graph enrichment (`src/graph/graph_enrichment.py`) adds:
- **Co-citation edges**: Papers cited together in ≥3 chunks get an undirected co-citation edge.
- **Evaluates edges**: Papers that appear in `BenchmarkClaim` objects for the same model+dataset get an `evaluates` edge.

Serialised to `data/citation_graph.json` in NetworkX node-link format.

### Phase 7 — Entity Extraction (`src/agents/entity_extractor.py`)

GPT-4o-mini with `instructor` extracts `BenchmarkClaim` objects from each prose chunk. Uses SHA-256 cache at `data/entity_cache.json`. Results accumulated in `data/benchmark_claims.json`.

---

## LaTeX Parsing

**File**: `src/parsing/latex_parser.py`

The parser uses `pylatexenc.latexwalker` with `tolerant_parsing=True` so malformed LaTeX doesn't crash ingestion.

### Chunk boundaries

| Source | Chunk type | Boundary |
|--------|-----------|----------|
| `\begin{equation}...\end{equation}` | `equation_block` | Environment delimiters |
| `\begin{align}...\end{align}` | `equation_block` | Environment delimiters |
| `$...$` | `equation_inline` | Dollar delimiters |
| `\abstract{...}` or abstract environment | `abstract` | Environment |
| All other text within a section | `prose` | Section boundaries or 512-token sliding window |

### What is intentionally excluded

- PDF layout classification
- Table extraction
- Figure caption parsing
- Custom macro expansion (macros render as-is or are stripped)
- Bibliography section content (after `\bibliography` or `\begin{thebibliography}`)

---

## Chunking and Equation Annotation

**Files**: `src/chunking/chunker.py`, `src/chunking/equation_annotator.py`

### Chunker

The chunker wraps the parser output and enforces size constraints:
- **Max tokens per prose chunk**: 512 (by tiktoken `cl100k_base` count)
- **Overlap**: 64 tokens between adjacent prose chunks to preserve context
- Equation blocks are never split — they are always one chunk

Each chunk gets a `chunk_id` = `sha256(f"{arxiv_id}:{text}")[:16]`.

### Equation Annotator

Prompt sent to GPT-4o-mini:

```
You are a scientific writing assistant. Given a LaTeX equation and its surrounding context, write a single sentence describing what the equation represents mathematically and its role in the paper.

Context: {surrounding_prose}
Equation: {latex_string}

Respond with only the description sentence.
```

The annotation is stored in the `Chunk.annotation` field and used instead of the raw LaTeX when embedding.

---

## Citation Graph

**File**: `src/graph/citation_graph.py`

### Node schema

Each node in the `DiGraph` has these attributes:

```python
{
    "arxiv_id": str,
    "title": str,
    "year": int | None,
    "authors": list[str],
    "abstract_chunk_id": str | None,
    "in_corpus": bool   # True if paper was downloaded and chunked
}
```

### Edge types

| Type | Direction | Meaning |
|------|-----------|---------|
| `cites` | A → B | Paper A has a `\cite{}` key that resolves to paper B |
| `co_cited` | undirected | A and B are cited together in ≥3 chunks |
| `evaluates` | A → B | A reports benchmark results on the same model+dataset as B |

### BFS traversal

`src/graph/graph_traversal_agent.py` takes `seed_paper_ids` from the vector retrieval step and runs BFS up to `max_hops=2`. Only traverses `cites` and `co_cited` edges. Returns the `arxiv_id` list of discovered papers. The orchestrator then fetches chunks for discovered papers from Qdrant and merges with vector retrieval results (deduplication by `chunk_id`).

---

## Vector Retrieval

**Files**: `src/retrieval/vector_store.py`, `src/retrieval/reranker.py`, `src/retrieval/vector_retrieval_agent.py`

### Retrieval pipeline

1. Embed query with `text-embedding-3-small`
2. Search Qdrant collection `sci_lit_chunks`, `top_k=20`, cosine similarity
3. Pass top-20 to Cohere `rerank-english-v3.0` with original query string
4. Return top-5 reranked chunks
5. Extract `arxiv_id` from each chunk payload → `seed_paper_ids`

### Qdrant collection schema

```
Collection: sci_lit_chunks
Vector size: 1536
Distance: Cosine
Payload fields: chunk_id, arxiv_id, chunk_type, text, annotation, section, cite_keys
```

---

## LangGraph Orchestrator

**File**: `src/agents/orchestrator.py`

### State

```python
class PipelineState(TypedDict):
    query: str
    mode: Literal["vector_only", "graph_augmented"]
    retrieved_chunks: list[Chunk]
    seed_paper_ids: list[str]
    graph_chunks: list[Chunk]
    merged_chunks: list[Chunk]
    contradictions: list[ContradictionPair]
    response: SynthesisResponse | None
```

### Graph definition

```
START
  │
  ▼
vector_retrieval_node
  │
  ├─ (if mode == "vector_only") ──────────────────────────┐
  │                                                        │
  ▼                                                        │
graph_traversal_node                                       │
  │                                                        │
  ▼                                                        │
merge_and_dedup_node ◀─────────────────────────────────────┘
  │
  ▼
contradiction_detection_node
  │
  ▼
synthesis_node
  │
  ▼
END
```

### Context window management

Before synthesis, `merged_chunks` are sorted by Cohere rerank score and truncated to fit within 8,000 tokens (measured by tiktoken). If truncation occurs, a warning is logged to Langfuse with the original token count.

---

## Synthesis Agent

**File**: `src/agents/synthesis_agent.py`

Uses GPT-4o with `instructor` to produce a `SynthesisResponse`. The prompt provides:
1. The user query
2. Assembled context chunks (formatted as `[PAPER arxiv_id] text`)
3. Any `ContradictionPair` objects detected upstream

The agent is instructed to:
- Only make claims supported by chunks in the context
- Cite each claim with the `arxiv_id` of the supporting paper
- If contradictions are present, surface them in the `contradictions` field rather than collapsing to one value
- Never invent statistics or paper titles

**Model**: `gpt-4o` (never `gpt-4o-mini` — synthesis quality matters)

---

## Contradiction Detector

**File**: `src/agents/contradiction_detector.py`

Scope: detects cases where two papers report different numeric values for the same `(model_name, dataset_name, metric_name)` tuple.

Algorithm:
1. For each pair of `BenchmarkClaim` objects in the assembled context that share `(model_name, dataset_name, metric_name)`
2. Check if `|value_a - value_b| > threshold` (default: 0.5 percentage points)
3. If so, emit a `ContradictionPair`

This is intentionally narrow. It does not:
- Detect qualitative contradictions
- Handle different evaluation protocols for the same benchmark
- Resolve "which paper is correct"

---

## Evaluation Framework

### A/B Citation Recall

**File**: `src/evaluation/evaluator.py`, `src/evaluation/run_eval.py`

For each question in `data/benchmark_questions.json`:
```python
{
    "question_id": "Q01",
    "question": "...",
    "ground_truth_arxiv_ids": ["1706.03762", "2005.14165", ...]
}
```

Metric: `citation_recall = |retrieved_ids ∩ ground_truth_ids| / |ground_truth_ids|`

Results schema in `data/ab_comparison.json`:
```python
{
    "evaluation_type": "vector_only" | "graph_augmented",
    "evaluated_questions": int,
    "results": [...],
    "mean_citation_recall": float,
    "mean_latency_ms": float,
    "timestamp": float
}
```

### Benchmark Question Schema

```python
class BenchmarkQuestion(BaseModel):
    question_id: str       # "Q01" – "Q50"
    question: str
    ground_truth_arxiv_ids: list[str]
    difficulty: Literal["easy", "medium", "hard"]
    requires_multi_hop: bool
```

### Contradiction Detector Evaluation

**File**: `src/evaluation/eval_contradiction.py`

Ground truth in `data/contradiction_eval_set.json` — 30 hand-labelled cases, each with `is_contradiction: bool`, the two paper IDs, and the claim details. Computes precision and recall separately.

---

## Observability

**File**: `src/observability/tracer.py`

Every pipeline run creates a Langfuse trace. Each agent node creates a span:

| Span name | Captured |
|-----------|---------|
| `vector_retrieval` | query, top-20 chunk IDs, reranked top-5, latency |
| `graph_traversal` | seed IDs, discovered IDs, hop count |
| `merge_dedup` | input count, output count, dedup count |
| `contradiction_detection` | claims examined, contradictions found |
| `synthesis` | context token count, response, model |

If `LANGFUSE_HOST` is not set, the tracer no-ops silently.

---

## LLM Configuration

**File**: `src/llm_config.py`

Centralised provider abstraction. All agent code uses `get_async_client()` and `get_model_id(task)` rather than instantiating OpenAI clients directly.

```python
from src.llm_config import get_async_client, get_model_id

client = get_async_client()
model = get_model_id("entity_extraction")   # "gpt-4o-mini" or local model
```

### Task-to-model mapping

| Task key | OpenAI model | Local default |
|----------|-------------|---------------|
| `synthesis` | `gpt-4o` | `qwen/qwen3.5-9b` |
| `entity_extraction` | `gpt-4o-mini` | `qwen/qwen3.5-9b` |
| `equation_annotation` | `gpt-4o-mini` | `qwen/qwen3.5-9b` |

---

## Caching Layer

All GPT-4o-mini batch operations use a JSON-file cache to avoid redundant API calls.

| Cache file | Operation | Key |
|-----------|-----------|-----|
| `data/annotation_cache.json` | Equation annotation | `sha256(latex_string + context)` |
| `data/entity_cache.json` | Entity extraction | `sha256(chunk_text)` |

Cache format:
```json
{
    "sha256_hash": {
        "result": "...",
        "timestamp": 1234567890.0
    }
}
```

Cache is read-before-write. After a successful API response, the result is immediately written. Cache files are gitignored but preserved across ingestion runs.
