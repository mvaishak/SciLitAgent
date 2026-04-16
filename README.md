# Scientific Literature Intelligence Platform

A multi-hop reasoning system over scientific papers that handles LaTeX equations, citation graphs, and cross-paper synthesis. It ingests a 200-400 paper corpus from arXiv LaTeX source, builds a citation knowledge graph, and answers questions with grounded, per-claim attribution. The central claim: **citation-graph-augmented retrieval measurably outperforms vector-only RAG** on a 50-question benchmark.

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────┐
│              LangGraph Orchestrator              │
│                                                  │
│  ┌──────────────────┐  ┌──────────────────────┐ │
│  │ Vector Retrieval  │  │  Graph Traversal     │ │
│  │ Agent             │  │  Agent               │ │
│  │                   │  │                      │ │
│  │ Qdrant (top-20)   │  │ NetworkX BFS         │ │
│  │ → Cohere rerank   │  │ (max 2 hops)         │ │
│  │ → top-5           │  │ → merge + dedup      │ │
│  └──────────────────┘  └──────────────────────┘ │
│                   │                              │
│                   ▼                              │
│  ┌──────────────────────────────────────────┐   │
│  │         Contradiction Detector           │   │
│  │  (same model + dataset + metric check)   │   │
│  └──────────────────────────────────────────┘   │
│                   │                              │
│                   ▼                              │
│  ┌──────────────────────────────────────────┐   │
│  │           Synthesis Agent (GPT-4o)       │   │
│  │  Structured output + per-claim citation  │   │
│  └──────────────────────────────────────────┘   │
└─────────────────────────────────────────────────┘
```

### Offline Ingestion Pipeline

```
Seed Papers → Semantic Scholar API → Citation Neighbourhood (BFS, 2 hops)
    → arXiv Source Download (.tar.gz or abstract fallback)
    → LaTeX AST Parsing (pylatexenc)
    → Typed Chunking (prose / equation / abstract)
    → GPT-4o-mini Equation Annotation
    → Qdrant Vector Indexing
    → NetworkX Citation Graph Construction
```

## Corpus Scoping Rationale

The corpus targets 200-400 papers rather than thousands because:

1. **Internal resolution rate**: A smaller, citation-connected corpus achieves higher edge resolution in the knowledge graph. Random sampling would produce sparse, disconnected subgraphs.
2. **Neighbourhood seeding**: Starting from 6 foundational RAG papers and expanding via citation BFS produces a coherent topical cluster where cross-paper synthesis is meaningful.
3. **Cost control**: Each paper requires LaTeX parsing, embedding, and optional GPT-4o-mini annotation. 300 papers keeps total ingestion cost under $5.

## Key Architectural Decisions

1. **LaTeX source over PDF**: Parsing LaTeX AST (via `pylatexenc`) yields clean prose, equation boundaries, and citation keys. PDF layout classification was explicitly rejected — papers without LaTeX source fall back to abstract-only.

2. **Citation neighbourhood seeding**: Rather than random arXiv sampling, we BFS-expand from seed papers through Semantic Scholar references. This produces a connected graph where multi-hop traversal is meaningful.

3. **Narrow contradiction scope**: The contradiction detector checks only `(model, dataset, metric, value)` tuples across papers. General-purpose contradiction detection was out of scope — we detect only benchmark numeric disagreements.

## Eval Results

Run the evaluation to generate results:

```bash
python -m src.evaluation.run_eval --benchmark data/benchmark_questions.json --mode vector_only
python -m src.evaluation.run_eval --benchmark data/benchmark_questions.json --mode graph_augmented
python -m src.evaluation.compare
```

Results are written to `data/ab_comparison.json`.

## Contradiction Detector

Evaluated against a 30-item hand-labelled set (`data/contradiction_eval_set.json`):

```bash
python -m src.evaluation.eval_contradiction
```

Target: precision >= 0.80, recall >= 0.70.

## Quickstart

### 1. Clone and install

```bash
git clone <repo-url>
cd sci-lit-intelligence
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure environment

```bash
cp .env.example .env
# Fill in: OPENAI_API_KEY, COHERE_API_KEY
# Optional: SEMANTIC_SCHOLAR_API_KEY, LANGFUSE keys
```

### 3. Start services

```bash
docker compose up -d  # Qdrant on :6333, Langfuse on :3000
```

### 4. Run ingestion

```bash
# Seed the corpus (requires Semantic Scholar API)
python -m src.ingestion.seed

# Download sources and parse (takes ~30 min for full corpus)
python -m src.ingestion.ingest --max-papers 10  # start small
```

### 5. Query

```bash
python -m src.agents.query --query "How does RAG compare to FiD for open-domain QA?" --mode graph_augmented
```

### 6. Dashboard

```bash
streamlit run src/dashboard/app.py
```

## Project Structure

```
├── src/
│   ├── ingestion/          # Semantic Scholar client, seeder, arXiv downloader
│   ├── parsing/            # LaTeX root resolver, AST walker (sections, equations, citations)
│   ├── chunking/           # Typed chunker, equation annotator (GPT-4o-mini)
│   ├── graph/              # Citation graph (NetworkX), graph enrichment, traversal agent
│   ├── retrieval/          # Qdrant vector store, Cohere reranker, retrieval agent
│   ├── agents/             # Orchestrator, entity extractor, contradiction detector, synthesis
│   ├── evaluation/         # Evaluator, A/B runner, contradiction eval, benchmark validator
│   ├── observability/      # Langfuse tracer
│   └── dashboard/          # Streamlit app
├── tests/                  # Mirrors src/ structure; ~100 unit tests
├── data/                   # Generated artifacts (gitignored except manifests)
├── docker-compose.yml      # Qdrant + Langfuse
├── CLAUDE.md               # AI assistant context
└── PLAN.md                 # Sequenced build plan
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11+ |
| LLM Orchestration | LangGraph |
| Synthesis | GPT-4o |
| Entity Extraction | GPT-4o-mini + Instructor |
| Embeddings | text-embedding-3-small |
| Vector Store | Qdrant |
| Reranker | Cohere rerank-english-v3.0 |
| Citation Graph | NetworkX |
| LaTeX Parsing | pylatexenc |
| Observability | Langfuse |
| Dashboard | Streamlit + pyvis |
| Data Validation | Pydantic v2 |
| Testing | pytest + pytest-asyncio |

## Limitations and Known Failure Modes

- **LaTeX macro expansion**: Papers with heavy custom macros may produce incomplete prose extraction. The parser uses `tolerant_parsing=True` to avoid crashes.
- **Abstract-only papers**: Papers without LaTeX source (~10-15%) fall back to abstract-only, which limits retrieval quality for those papers.
- **Citation resolution**: Internal resolution rate depends on corpus coverage. Citations to papers outside the seed neighbourhood are logged but unresolved.
- **Equation annotation**: GPT-4o-mini annotations are one-sentence descriptions. Complex multi-line derivations may lose context.
- **Contradiction scope**: Only detects `(model, dataset, metric)` numeric disagreements. Does not handle qualitative contradictions or methodology disagreements.
- **Single-user**: No authentication or multi-tenancy. Designed as a local research tool.

## Running Tests

```bash
pytest -v                           # All unit tests
pytest -m "not integration" -v      # Skip live API tests
pytest tests/security/ -v           # Security audit
```
