#!/usr/bin/env bash
# boot.sh — Start services and run the full ingestion + evaluation pipeline.
#
# Usage:
#   ./boot.sh                   # full run
#   ./boot.sh --skip-seed       # skip seeding (reuse existing seed_manifest.json)
#   ./boot.sh --skip-ingest     # skip download + parse (reuse existing data/chunks/)
#   ./boot.sh --skip-eval       # skip A/B evaluation
#   ./boot.sh --max-papers 20   # limit ingestion to N papers (useful for testing)

set -euo pipefail

# ── Colours ──────────────────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
BOLD='\033[1m'
RESET='\033[0m'

step()  { echo -e "\n${BLUE}${BOLD}▶ $*${RESET}"; }
ok()    { echo -e "${GREEN}✓ $*${RESET}"; }
warn()  { echo -e "${YELLOW}⚠ $*${RESET}"; }
die()   { echo -e "${RED}✗ $*${RESET}" >&2; exit 1; }

# ── Flags ─────────────────────────────────────────────────────────────────────
SKIP_SEED=false
SKIP_INGEST=false
SKIP_EVAL=false
MAX_PAPERS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-seed)    SKIP_SEED=true ;;
    --skip-ingest)  SKIP_INGEST=true ;;
    --skip-eval)    SKIP_EVAL=true ;;
    --max-papers)   MAX_PAPERS="$2"; shift ;;
    *) die "Unknown flag: $1" ;;
  esac
  shift
done

# ── Working directory ─────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo -e "${BOLD}Scientific Literature Intelligence Platform — Boot Script${RESET}"
echo -e "Working directory: ${SCRIPT_DIR}\n"

# ── Step 1: Prerequisites ─────────────────────────────────────────────────────
step "Checking prerequisites"

[[ -f .env ]] || die ".env not found. Copy .env.example and fill in your keys:\n  cp .env.example .env"

# Load env to validate required keys
set -a
# shellcheck source=/dev/null
source .env
set +a

[[ -n "${OPENAI_API_KEY:-}" ]]  || die "OPENAI_API_KEY is not set in .env"
[[ -n "${COHERE_API_KEY:-}" ]]  || die "COHERE_API_KEY is not set in .env"
ok "Environment variables present"

command -v docker &>/dev/null  || die "docker not found — install Docker Desktop"
command -v python3 &>/dev/null || die "python3 not found"
ok "Docker and Python available"

# ── Step 2: Python environment ────────────────────────────────────────────────
step "Setting up Python environment"

# Prefer, in order:
#   1. An existing .venv in the project root
#   2. The active virtualenv/conda env if it already has core packages installed
#   3. The conda py311 environment (Python 3.11, matches project requirement)
#   4. Any python3.11 on PATH
#   5. python3 fallback

CONDA_PY311="/opt/homebrew/Caskroom/miniforge/base/envs/py311/bin/python"

_has_core_deps() {
  "$1" -c "import qdrant_client, openai, langgraph" &>/dev/null
}

if [[ -f .venv/bin/python ]] && _has_core_deps ".venv/bin/python"; then
  PYTHON=".venv/bin/python"
  ok "Using existing .venv (deps already installed)"
elif [[ -n "${CONDA_PREFIX:-}" ]] && _has_core_deps "$(command -v python3)"; then
  PYTHON="$(command -v python3)"
  ok "Using active conda/venv: ${CONDA_PREFIX}"
elif [[ -x "$CONDA_PY311" ]] && _has_core_deps "$CONDA_PY311"; then
  PYTHON="$CONDA_PY311"
  ok "Using conda py311 environment"
elif command -v python3.11 &>/dev/null && _has_core_deps "$(command -v python3.11)"; then
  PYTHON="$(command -v python3.11)"
  ok "Using system python3.11"
else
  # Last resort: create a venv with whatever Python 3 is available
  warn "No suitable Python with project deps found — creating .venv and installing"
  VENV_PYTHON="${CONDA_PY311}"
  [[ -x "$VENV_PYTHON" ]] || VENV_PYTHON="$(command -v python3)"
  "$VENV_PYTHON" -m venv .venv
  PYTHON=".venv/bin/python"
  "$PYTHON" -m pip install -q -e ".[dev]"
fi

ok "Python: $("$PYTHON" --version)"

# Ensure the project itself is importable from whichever Python we chose
if ! "$PYTHON" -c "import src.ingestion.seeder" &>/dev/null; then
  warn "Project not installed in chosen Python — running pip install"
  "$PYTHON" -m pip install -q -e ".[dev]"
fi
ok "Project package importable"

# ── LLM provider check ────────────────────────────────────────────────────────
LLM_PROVIDER="${LLM_PROVIDER:-openai}"
LOCAL_LLM_BASE_URL="${LOCAL_LLM_BASE_URL:-http://127.0.0.1:1234/v1}"

if [[ "$LLM_PROVIDER" == "local" ]]; then
  LOCAL_HOST=$(echo "$LOCAL_LLM_BASE_URL" | sed 's|http://||;s|/.*||')
  if curl -sf --max-time 3 "http://${LOCAL_HOST}/v1/models" &>/dev/null; then
    ok "Local LLM reachable at ${LOCAL_LLM_BASE_URL}"
  else
    warn "LLM_PROVIDER=local but local server not reachable at ${LOCAL_LLM_BASE_URL}"
    warn "Falling back to OpenAI for this pipeline run (OPENAI_API_KEY is set)"
    export LLM_PROVIDER=openai
  fi
else
  ok "LLM provider: OpenAI"
fi

# ── Step 3: Docker services ───────────────────────────────────────────────────
step "Starting Docker services (Qdrant + Langfuse)"

# If Docker daemon is not running, try to launch Docker Desktop on macOS
if ! docker info &>/dev/null 2>&1; then
  warn "Docker daemon not running — attempting to start Docker Desktop"
  open -a Docker 2>/dev/null || true
  echo -n "  Waiting for Docker daemon "
  for i in $(seq 1 30); do
    if docker info &>/dev/null 2>&1; then break; fi
    echo -n "."; sleep 3
  done
  echo
  docker info &>/dev/null 2>&1 || die "Docker daemon did not start. Please open Docker Desktop manually and re-run."
fi

# Start Qdrant (critical). Start Langfuse (optional — observability only).
# Allow Langfuse to fail if its port is already taken by another process.
docker compose up -d qdrant || die "Failed to start Qdrant"
docker compose up -d langfuse-db langfuse 2>&1 | grep -v "already allocated" || true
ok "Docker services started"

# Wait for Qdrant to be ready (up to 90 seconds)
echo -n "  Waiting for Qdrant on :6333 "
QDRANT_READY=false
for i in $(seq 1 45); do
  if curl -sf http://localhost:6333/healthz &>/dev/null; then
    QDRANT_READY=true
    break
  fi
  echo -n "."; sleep 2
done
echo

if [[ "$QDRANT_READY" == "true" ]]; then
  ok "Qdrant is healthy"
else
  die "Qdrant did not become healthy after 90 seconds. Check: docker compose logs qdrant"
fi

# ── Step 4: Seed corpus ───────────────────────────────────────────────────────
if [[ "$SKIP_SEED" == "true" ]]; then
  [[ -f data/seed_manifest.json ]] || die "--skip-seed given but data/seed_manifest.json not found"
  warn "Skipping seed (using existing data/seed_manifest.json)"
else
  step "Seeding citation neighbourhood"
  if [[ -f data/seed_manifest.json ]]; then
    warn "data/seed_manifest.json already exists — re-seeding to refresh"
  fi
  SEED_ARGS="--max-papers 400 --max-hops 2"
  "$PYTHON" -m src.ingestion.seed $SEED_ARGS
  ok "Seed complete → data/seed_manifest.json"
fi

# ── Step 5: Download, parse, chunk, annotate ──────────────────────────────────
if [[ "$SKIP_INGEST" == "true" ]]; then
  [[ -d data/chunks ]] || die "--skip-ingest given but data/chunks/ not found"
  warn "Skipping ingestion (using existing data/chunks/)"
else
  step "Running ingestion pipeline (download → parse → chunk → annotate)"
  INGEST_ARGS="--skip-download=false"
  if [[ -n "$MAX_PAPERS" ]]; then
    INGEST_ARGS="--max-papers $MAX_PAPERS"
    warn "Limited to $MAX_PAPERS papers"
  fi
  "$PYTHON" -m src.ingestion.ingest $INGEST_ARGS
  ok "Ingestion complete → data/chunks/"
fi

# ── Step 6: Build citation graph ──────────────────────────────────────────────
step "Building citation graph"
"$PYTHON" scripts/build_graph.py
ok "Citation graph saved → data/citation_graph.json"

# ── Step 7: Index chunks into Qdrant ─────────────────────────────────────────
step "Indexing chunks into Qdrant"
"$PYTHON" scripts/index_qdrant.py
ok "Chunks indexed"

# ── Step 8: Extract entities ──────────────────────────────────────────────────
step "Extracting benchmark entities (GPT-4o-mini)"
"$PYTHON" scripts/extract_entities.py
ok "Entities extracted → data/benchmark_claims.json"

# ── Step 9: A/B evaluation ────────────────────────────────────────────────────
if [[ "$SKIP_EVAL" == "true" ]]; then
  warn "Skipping A/B evaluation"
else
  if [[ ! -f data/benchmark_questions.json ]]; then
    warn "data/benchmark_questions.json not found — skipping evaluation"
  else
    step "Running A/B evaluation"

    echo "  → vector-only mode"
    "$PYTHON" -m src.evaluation.run_eval \
      --benchmark data/benchmark_questions.json \
      --mode vector_only

    echo "  → graph-augmented mode"
    "$PYTHON" -m src.evaluation.run_eval \
      --benchmark data/benchmark_questions.json \
      --mode graph_augmented

    ok "Evaluation complete"

    step "A/B Comparison Results"
    "$PYTHON" -m src.evaluation.compare
  fi
fi

# ── Done ──────────────────────────────────────────────────────────────────────
echo
echo -e "${GREEN}${BOLD}Pipeline complete.${RESET}"
echo
echo "  Query the system:"
echo "    $PYTHON -m src.agents.query --query \"<your question>\" --mode graph_augmented"
echo
echo "  Launch dashboard:"
echo "    streamlit run src/dashboard/app.py"
echo
