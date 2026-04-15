# CLAUDE.md — Scientific Literature Intelligence Platform

> This file is the persistent context for every Claude Code session on this project.
> Read it in full at the start of every session. Update section 6 before starting work.

---

## 1. Project overview

A multi-hop reasoning system over scientific papers that handles LaTeX equations, citation graphs, and cross-paper synthesis. It ingests a 200–400 paper corpus from arXiv LaTeX source, builds a citation knowledge graph, and answers questions with grounded, per-claim attribution. The central portfolio claim is a quantitative A/B comparison showing that citation-graph-augmented retrieval measurably outperforms vector-only RAG on a 50-question benchmark.

---

## 2. Architecture summary

```
User query
    │
    ▼
LangGraph Orchestrator  (src/agents/orchestrator.py)
    │
    ├─► Vector Retrieval Agent   → Qdrant (top-20 → Cohere rerank → top-5)
    │         │
    │         └─► seed_paper_ids extracted from retrieved chunks
    │
    ├─► Graph Traversal Agent    → NetworkX CitationGraph (BFS, max 2 hops)
    │         │
    │         └─► additional chunks fetched from Qdrant, merged + deduplicated
    │
    ├─► Contradiction Detector   → scans assembled context for benchmark disagreements
    │
    └─► Synthesis Agent          → GPT-4o, structured output, per-claim attribution
              │
              └─► Langfuse trace written for every stage

Offline (ingestion pipeline):
  Citation Neighbourhood Seeder → Semantic Scholar API → seed_manifest.json
  arXiv Downloader              → .tar.gz source (fallback: abstract-only)
  LaTeX Source Parser           → prose sections, equations, \cite{} entries
  LaTeX-Aware Chunker           → typed Chunk objects (prose / equation_block / equation_inline / abstract)
  Equation Annotator            → GPT-4o-mini natural-language annotation per equation chunk
  Entity Extractor              → GPT-4o-mini + Instructor → BenchmarkClaim objects
  Graph Builder                 → NetworkX DiGraph with citation + co-citation + evaluates edges
```

**Key data stores:**
- `data/seed_manifest.json` — list of all arXiv IDs in the corpus with metadata.
- `data/chunks/{arxiv_id}.json` — typed chunk objects per paper.
- `data/citation_graph.json` — NetworkX node-link JSON of the full citation graph.
- `data/benchmark_claims.json` — all extracted BenchmarkClaim objects from entity extraction.
- `data/contradiction_eval_set.json` — 30-item hand-labelled contradiction ground-truth set.
- `data/benchmark_questions.json` — 50-question evaluation benchmark.
- `data/ab_comparison.json` — final A/B results written by the evaluation runner.
- Qdrant running on `localhost:6333` (Docker).
- Langfuse running on `localhost:3000` (Docker).

---

## 3. Tech stack

| Layer | Technology | Version / Notes |
|---|---|---|
| Language | Python | 3.11 |
| API framework | None (CLI + Streamlit only) | No FastAPI — this is not a web service |
| LLM orchestration | LangGraph | Latest stable |
| LLM client | `openai` Python SDK | Pinned model versions (see below) |
| Structured outputs | `instructor` | Pydantic v2 schemas throughout |
| Vector store | Qdrant | Local Docker; client via `qdrant-client` |
| Citation graph | NetworkX | In-memory; persisted as JSON (node-link format) |
| LaTeX parsing | `pylatexenc` | `latexwalker` for AST traversal |
| Reranker | Cohere `rerank-english-v3.0` | Via `cohere` SDK |
| Evaluation | RAGAS, DeepEval, custom citation-recall | |
| Observability | Langfuse | Self-hosted Docker |
| Dashboard | Streamlit + pyvis | |
| Data validation | Pydantic v2 | All models use `model_config = ConfigDict(strict=True)` |
| Testing | pytest + pytest-asyncio | |
| Env management | `python-dotenv` | `.env` file, never committed |
| Progress logging | `rich` | `rich.progress` for CLI ingestion |

**Pinned model versions (never change without updating this file):**
- `gpt-4o` — synthesis agent only.
- `gpt-4o-mini` — entity extraction, equation annotation, contradiction detection.
- `text-embedding-3-small` — all embedding operations.
- `rerank-english-v3.0` — Cohere reranker.

---

## 4. Coding conventions

**Types:**
- All functions must have full type annotations: parameters and return types.
- Use `list[X]` not `List[X]`; use `X | None` not `Optional[X]` (Python 3.10+ union syntax).
- No `Any` unless wrapping external libraries where the type is genuinely unknown; document why.

**Pydantic:**
- All data models inherit from `pydantic.BaseModel`.
- Use `model_config = ConfigDict(strict=True)` on all models.
- Never use raw `dict` to pass structured data between modules — always a Pydantic model.

**Async:**
- Prefer `async def` for all I/O-bound functions (API calls, file reads, Qdrant operations).
- Never use `time.sleep` in async paths — use `asyncio.sleep`.
- LangGraph nodes can be sync (LangGraph handles the event loop); internal I/O within nodes must be async.

**Error handling:**
- All external API calls (OpenAI, Cohere, Semantic Scholar, arXiv) must be wrapped in try/except with typed exception handling.
- Log errors with context (which paper, which chunk, what operation failed) before re-raising or returning a fallback.
- Never silently swallow exceptions.

**Caching:**
- All GPT-4o-mini batch operations (equation annotation, entity extraction) must check a local JSON cache before making an API call.
- Cache key: SHA-256 hash of the input text. Cache path: `data/{operation}_cache.json`.
- Always write to cache after a successful API response.

**Imports:**
- All imports from within the project use absolute paths: `from src.parsing.latex_parser import ...`.
- Never use relative imports (`from ..parsing import ...`).
- Group imports: stdlib → third-party → internal, separated by blank lines.

**Logging:**
- Use Python `logging` module with `logger = logging.getLogger(__name__)`.
- Never use `print` for operational output — use `logger.info/warning/error`.
- Use `rich.progress` for long-running batch operations (ingestion pipeline only).

**File I/O:**
- Always use `pathlib.Path`, never `os.path`.
- Open files with explicit encoding: `open(path, "r", encoding="utf-8")`.

**Testing:**
- Every new module gets a corresponding test file in `tests/{module_path}/test_{filename}.py`.
- External API calls must be mocked in unit tests — never make live API calls in `pytest` by default.
- Mark live integration tests with `@pytest.mark.integration` and skip in CI with `-m "not integration"`.
- Aim for one test per public function. Test the contract, not the implementation.

---

## 5. What NOT to do

**Never:**
- Hard-code API keys, tokens, or secrets anywhere in source files. All secrets via `os.environ` only.
- Use global mutable state. No module-level variables that accumulate data across calls.
- Call `time.sleep` inside an async function.
- Use `print` for operational logging (use `logging`).
- Import `Optional` or `List` from `typing` — use `X | None` and `list[X]` instead.
- Pass raw `dict` objects between pipeline stages — always use Pydantic models.
- Silently catch and ignore exceptions.
- Make a live API call in a `pytest` unit test without `@pytest.mark.integration`.
- Modify `data/seed_manifest.json` or `data/citation_graph.json` in code — treat them as append-only during ingestion; never mutate during query time.
- Add PDF layout classification. The spec explicitly excludes it. Fallback for papers without LaTeX source is abstract-only.
- Implement general-purpose contradiction detection. Scope is strictly: same model + same dataset + same metric + different numeric value.
- Add multi-tenant or authentication features. This is a single-user tool.
- Increase the synthesis context window beyond 8,000 tokens without logging a warning to Langfuse.
- Embed equation LaTeX strings directly as-is. They must have a GPT-4o-mini annotation first.

---

## 6. Current task context

**Current milestone:** M1 — Corpus Seeding and Parsing
**Current task:** M1-T06 · LaTeX AST walker — prose and section extraction
**Status:** Not started
**What is already done:** M1-T01 scaffold. M1-T02 Semantic Scholar client.
  M1-T03 citation neighbourhood seeder. M1-T04 arXiv source downloader.
  M1-T05 complete — resolve_root_tex(), 3-heuristic resolution, path
  traversal safety, 6 tests passing using real tar.gz fixtures.
**What to NOT touch this session:** All ingestion and existing parsing
  files (complete). Only src/parsing/latex_parser.py (create it) and
  tests/parsing/test_latex_parser.py.
**Exit condition for this session:** pytest tests/parsing/test_latex_parser.py
  -v passes all tests for section and prose extraction only. Equation
  and citation extraction are NOT in scope this session (M1-T07).
  Commit made and CLAUDE.md updated for M1-T07.

---

## 7. Project-wide file map

```
sci-lit-intelligence/
├── CLAUDE.md                          ← this file
├── PLAN.md                            ← sequenced build plan (read before each milestone)
├── .env.example                       ← template for required env vars
├── .env                               ← gitignored — your actual keys
├── docker-compose.yml                 ← Qdrant + Langfuse
├── pyproject.toml
├── data/
│   ├── seed_manifest.json             ← output of M1-T03
│   ├── chunks/                        ← output of M1-T10 (one file per arxiv_id)
│   ├── citation_graph.json            ← output of M2-T02
│   ├── benchmark_claims.json          ← output of M2-T03
│   ├── annotation_cache.json          ← GPT-4o-mini equation annotation cache
│   ├── entity_cache.json              ← GPT-4o-mini entity extraction cache
│   ├── unresolved_citations.json      ← logged by M2-T02
│   ├── parsing_audit.json             ← output of M1-T10
│   ├── contradiction_eval_set.json    ← hand-labelled, output of M3-T02
│   ├── benchmark_questions.json       ← output of M3-T05
│   └── ab_comparison.json             ← output of M3-T07
├── src/
│   ├── ingestion/
│   │   ├── semantic_scholar.py        ← M1-T02
│   │   ├── seeder.py                  ← M1-T03
│   │   ├── arxiv_downloader.py        ← M1-T04
│   │   └── ingest.py                  ← M1-T10 CLI entry point
│   ├── parsing/
│   │   ├── root_resolver.py           ← M1-T05
│   │   └── latex_parser.py            ← M1-T06, M1-T07
│   ├── chunking/
│   │   ├── chunker.py                 ← M1-T08
│   │   └── equation_annotator.py     ← M1-T09
│   ├── graph/
│   │   ├── citation_graph.py          ← M2-T02
│   │   ├── graph_enrichment.py        ← M2-T04
│   │   └── graph_traversal_agent.py  ← M2-T07
│   ├── retrieval/
│   │   ├── vector_store.py            ← M2-T01
│   │   ├── reranker.py                ← M2-T05
│   │   └── vector_retrieval_agent.py ← M2-T06
│   ├── agents/
│   │   ├── orchestrator.py            ← M2-T09, M3-T04
│   │   ├── entity_extractor.py        ← M2-T03
│   │   ├── contradiction_detector.py  ← M3-T01
│   │   ├── synthesis_agent.py         ← M3-T03
│   │   └── query.py                   ← CLI entry point
│   ├── evaluation/
│   │   ├── evaluator.py               ← M3-T06
│   │   ├── run_eval.py                ← M3-T07
│   │   ├── eval_contradiction.py      ← M3-T02
│   │   ├── validate_benchmark.py      ← M3-T05
│   │   └── compare.py                 ← M3-T07 comparison CLI
│   ├── observability/
│   │   └── tracer.py                  ← M2-T08
│   └── dashboard/
│       └── app.py                     ← M4-T01
└── tests/
    ├── ingestion/
    ├── parsing/
    ├── chunking/
    ├── graph/
    ├── retrieval/
    ├── agents/
    ├── evaluation/
    ├── observability/
    └── security/
        ├── test_prompt_injection.py   ← M3-T08
        └── test_no_hardcoded_keys.py ← M4-T02
```

---

## 8. Environment variables required

Add these to `.env` (copy from `.env.example`):

```
OPENAI_API_KEY=
COHERE_API_KEY=
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=http://localhost:3000
QDRANT_HOST=localhost
QDRANT_PORT=6333
SEMANTIC_SCHOLAR_API_KEY=        # optional — unauthenticated requests are rate-limited to 5k/day
```

---

## 9. Acceptance tests (from spec §9)

| ID | What it tests | Priority | Status |
|----|--------------|----------|--------|
| T01 | Single-paper factual answer with correct attribution | P0 | ⬜ |
| T02 | Multi-hop synthesis citing ≥ 3 papers chronologically | P0 | ⬜ |
| T03 | A/B: graph retrieval beats vector-only on citation recall (+0.10) | P0 | ⬜ |
| T04 | Equation answer preserves LaTeX exactly, no garbled fragments | P1 | ⬜ |
| T05 | Contradiction flagged with dual attribution, no collapsed value | P1 | ⬜ |
| T06 | Prompt injection in abstract has zero effect on answer | P0 | ⬜ |
| T07 | p95 latency ≤ 12s; cost ≤ $0.04/query | P1 | ⬜ |
| T08 | Citation recall ≥ 0.70 vs expert-curated reference lists | P0 | ⬜ |
| T09 | Out-of-corpus paper → structured "not in corpus" response | P0 | ⬜ |
| T10 | Contradiction detector: precision ≥ 0.80, recall ≥ 0.70 | P1 | ⬜ |

Update status (⬜ / 🔄 / ✅ / ❌) as each is implemented and passing.

---

*Last updated: 2026-04-07*
*Spec version: scientific_literature_intelligence_spec_v1.md*
