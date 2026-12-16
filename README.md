# SciLitAgent

SciLitAgent explores whether following citations helps retrieve evidence from scientific papers. It searches paper passages by meaning, then expands the results through a citation graph to find related papers that vector search may miss. The repository includes ingestion tools, retrieval code, answer synthesis components, a dashboard, and a saved comparison of vector-only and graph-augmented retrieval.

A question about how two research methods relate may need evidence spread across several papers. This project uses citation links to find that evidence and keeps paper identifiers attached to the retrieved passages.

## What is implemented

The ingestion pipeline downloads arXiv LaTeX sources, parses prose and equations, and writes typed chunks. Equation annotation turns mathematical expressions into text for embedding. Qdrant stores the embeddings, while a NetworkX graph records relationships between papers.

At query time, vector retrieval finds candidate chunks and Cohere reranks them. Graph-augmented mode follows citation relationships up to two hops and retrieves additional passages with a filter for each related paper. Vector-only mode skips that expansion.

The code also includes structured answer synthesis with claim citations, extraction of numeric benchmark claims, and a detector for disagreements about the same model, dataset, and metric. These components do not all run automatically: the command-line orchestrator and saved evaluation use retrieval without a synthesis callback. Their outputs should not be read as completed answer-quality evaluations. The orchestrator is a sequential Python pipeline; LangGraph is listed as a dependency, but this path does not build a LangGraph state machine.

## Saved retrieval comparison

The checked-in [benchmark](data/benchmark_questions.json) has 30 questions. The [saved comparison](data/ab_comparison.json) reports:

| Metric | Vector-only | Graph-augmented |
| --- | ---: | ---: |
| Mean citation recall | 0.3944 | 0.8222 |
| Mean retrieval latency | 2,284.0 ms | 5,388.6 ms |

Graph expansion recovers more reference papers in this run, with higher latency. It wins on citation recall for 24 questions and ties on six. Citation recall measures the fraction of the question’s reference paper IDs found among retrieved chunks.

This is an exploratory result. `scripts/generate_benchmark.py` generates questions from selected paper clusters with a language model, and those clusters specify their target citations. The questions are not an independently curated, held-out benchmark. Graph mode also retrieves additional chunks without a matched retrieval budget, so this comparison does not isolate graph structure from context size.

The saved `faithfulness` and `token_cost` fields are zero placeholders. `answer_relevancy` is word overlap between the question and retrieved text, not a judgment of a generated answer. The result files do not record a complete environment, model, or vector-store snapshot; the table describes the saved run and is not a guarantee of reproducibility or broader performance.

## Install and configure

Use Python 3.11 or later and Docker for Qdrant. OpenAI embeddings and Cohere reranking require their respective API keys. Annotation, entity extraction, and synthesis can use OpenAI or a configured local endpoint.

```bash
git clone https://github.com/mvaishak/SciLitAgent.git
cd SciLitAgent
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env
```

Fill in `OPENAI_API_KEY` and `COHERE_API_KEY` in `.env`. `SEMANTIC_SCHOLAR_API_KEY` is optional for citation discovery. Start the vector store:

```bash
docker compose up -d qdrant
```

Qdrant listens on `localhost:6333`. The Compose file also contains an optional local Langfuse setup. It uses development credentials and an unpinned image, so its compatibility depends on the image version installed. Langfuse is not required to inspect the saved results.

For a local OpenAI-compatible model server, set these values in `.env`:

```dotenv
LLM_PROVIDER=local
LOCAL_LLM_BASE_URL=http://127.0.0.1:1234/v1
LOCAL_SYNTHESIS_MODEL=your_loaded_model_id
LOCAL_ENTITY_EXTRACTION_MODEL=your_loaded_model_id
LOCAL_ANNOTATION_MODEL=your_loaded_model_id
```

Local generation does not replace OpenAI embeddings or Cohere reranking. Some utility scripts also construct OpenAI clients directly; inspect their configuration before running them.

## Build a corpus and query it

Run commands from the repository root. Downloading papers, annotating equations, indexing embeddings, and querying can call external services and incur usage charges.

The included `data/seed_manifest.json` preserves the local paper list. To discover a fresh citation neighbourhood instead, run `python -m src.ingestion.seed`; that replaces the manifest. Start with a small ingestion run before processing the full list:

```bash
python -m src.ingestion.ingest --max-papers 10
python -m scripts.index_qdrant
python -m scripts.build_graph
```

Ingestion writes parsed chunks and a parsing audit; indexing and graph construction are separate steps. `scripts/resolve_citations.py` provides an additional citation-resolution workflow, and the other scripts cover corpus expansion, entity extraction, and benchmark generation. `boot.sh` automates several stages and can start Docker, install dependencies, and fall back to hosted models, so review it before running a full pipeline.

Inspect retrieval with the orchestrator:

```bash
python -m src.agents.orchestrator \
  --query 'How does RAG compare to FiD for open-domain QA?' \
  --mode graph_augmented
```

Use `--mode vector_only` for the baseline. The command prints retrieval state, seed papers, and graph paths. Synthesis remains unset unless a caller supplies a synthesis callback. `src/agents/query.py` is a placeholder, not the query entry point.

The Streamlit interface is available through `streamlit run src/dashboard/app.py` after setting up the corpus and services.

## Run the retrieval evaluation

The saved benchmark, individual result files, and comparison are included under `data/`. To rerun retrieval after rebuilding the corpus and vector store:

```bash
python -m src.evaluation.run_eval --mode vector_only
python -m src.evaluation.run_eval --mode graph_augmented
python -m src.evaluation.compare
```

These commands overwrite the corresponding saved result files. To inspect the checked-in comparison without live retrieval, run only the last command. Benchmark generation is a separate step and changes the questions being evaluated.

## Tests and repository layout

Run the unit tests without the corpus-dependent evaluation suite or marked live integration tests:

```bash
python -m pytest --ignore=tests/eval -m 'not integration'
```

`tests/eval/` checks a populated corpus and retrieval setup. Some checks need data artifacts or live services beyond the compact files included here.

| Path | Contents |
| --- | --- |
| `src/ingestion/`, `src/parsing/`, `src/chunking/` | Source download, LaTeX parsing, typed chunks, equation annotation |
| `src/retrieval/`, `src/graph/` | Vector search, reranking, graph building, citation traversal |
| `src/agents/` | Orchestration, synthesis, claim extraction, disagreement detection |
| `src/evaluation/` | Retrieval metrics and comparison commands |
| `src/dashboard/` | Streamlit interface |
| `scripts/` | Corpus preparation and indexing utilities |
| `data/` | Paper manifest, graph, benchmark, extracted claims, and saved evaluation evidence |
| `docs/TECHNICAL.md` | Additional implementation notes; some describe intended behavior beyond the default retrieval path |

Downloaded sources, parsed full-text chunks, model caches, credentials, and vector-store files stay local. Rebuild them to run retrieval on a new machine. The saved parsing audit describes an earlier ingestion run and need not match the current manifest or every local chunk file.

## Current limits

Citation coverage depends on what the downloader and resolver can recover. Custom LaTeX macros, missing sources, and unresolved references can leave gaps. Graph expansion can add irrelevant context and increase query latency. The numeric disagreement detector cannot establish general scientific contradictions, and citation-bearing model output still needs source checking. This is a local research prototype without a deployed service or authentication layer.
