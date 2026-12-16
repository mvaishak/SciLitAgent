"""Generate a proper multi-hop benchmark grounded in actual chunk content.

Strategy:
  1. For each SOURCE paper, take its top prose chunks and ask GPT-4o-mini to
     generate a question whose answer comes FROM those chunks. This guarantees
     the query will semantically match the source paper in vector search.
  2. The GT includes the source paper + all confirmed citation-graph neighbours
     (TARGET papers). Graph augmentation should reach the targets; vector-only
     will find only the source.

Usage:
    python scripts/generate_benchmark.py [--output data/benchmark_questions.json]
"""

import asyncio
import json
import logging
from pathlib import Path

import openai
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

_MANIFEST_PATH = Path("data/seed_manifest.json")
_CHUNKS_DIR = Path("data/chunks")
_OUTPUT_PATH = Path("data/benchmark_questions.json")

# Confirmed citation edges from resolve_citations output.
# SOURCE = primary paper whose chunks ground the query.
# TARGETS = papers reachable from SOURCE via citation graph (but unlikely to
#           appear in the top-5 vector results for a SOURCE-grounded query).
#
# Verified edge directions (from scripts/resolve_citations.py output):
#   2208.09257 --[cites]--> 2002.08909   (A→FiD)
#   2208.09257 --[cites]--> 2004.04906   (A→DPR)
#   2112.09118 --[cites]--> 2002.08909   (B→FiD)
#   2112.09118 --[cites]--> 2004.04906   (B→DPR)
#   2212.10560 --[cites]--> 2104.08773   (C→D)
#   2002.08909 --[cites]--> 1810.04805   (FiD→BERT)
#   2004.04906 --[cites]--> 2002.08909   (DPR→FiD)
#   2004.04906 --[cites]--> 2005.11401   (DPR→RAG)
#   2005.11401 --[cites]--> 2002.08909   (RAG→FiD)
#   2005.11401 --[cites]--> 2004.04906   (RAG→DPR)

CLUSTER_DEFS: list[dict] = [
    # 5 questions where A (2208.09257) is source, FiD (2002.08909) is target
    {"source": "2208.09257", "targets": ["2002.08909"], "n_questions": 5},
    # 4 questions where A (2208.09257) is source, DPR (2004.04906) is target
    {"source": "2208.09257", "targets": ["2004.04906"], "n_questions": 4},
    # 4 questions where B (2112.09118) is source, FiD (2002.08909) is target
    {"source": "2112.09118", "targets": ["2002.08909"], "n_questions": 4},
    # 3 questions where B (2112.09118) is source, DPR (2004.04906) is target
    {"source": "2112.09118", "targets": ["2004.04906"], "n_questions": 3},
    # 4 questions where C (2212.10560) is source, D (2104.08773) is target
    {"source": "2212.10560", "targets": ["2104.08773"], "n_questions": 4},
    # 3 questions where DPR (2004.04906) is source, FiD (2002.08909) is target
    {"source": "2004.04906", "targets": ["2002.08909"], "n_questions": 3},
    # 2 questions where FiD (2002.08909) is source + multi-targets
    {"source": "2002.08909", "targets": ["2112.09118", "2004.04906"], "n_questions": 2},
    # 2 questions where A (2208.09257) is source, multi-targets
    {"source": "2208.09257", "targets": ["2002.08909", "2004.04906"], "n_questions": 2},
    # 3 questions where C (2212.10560) is source, multi-target
    {"source": "2212.10560", "targets": ["2104.08773", "2002.08909"], "n_questions": 3},
]


def _get_prose_chunks(arxiv_id: str, n: int = 4) -> list[str]:
    """Return up to n prose chunk texts for a paper."""
    p = _CHUNKS_DIR / f"{arxiv_id}.json"
    if not p.exists():
        return []
    chunks = json.loads(p.read_text(encoding="utf-8"))
    prose = [c["text"] for c in chunks if c.get("chunk_type") in ("prose", "abstract") and len(c.get("text", "")) > 120]
    return prose[:n]


async def _generate_questions_from_chunks(
    client: openai.AsyncOpenAI,
    source_id: str,
    target_ids: list[str],
    n_questions: int,
    manifest_lookup: dict,
) -> list[dict]:
    """Generate n questions whose answers come from source_id's chunks."""
    chunks = _get_prose_chunks(source_id, n=6)
    if not chunks:
        logger.warning("No prose chunks for %s — skipping", source_id)
        return []

    context = "\n\n".join(chunks[:4])
    source_title = manifest_lookup.get(source_id, {}).get("title", source_id)
    target_titles = [manifest_lookup.get(t, {}).get("title", t) for t in target_ids]

    prompt = f"""You are creating evaluation questions for a retrieval benchmark.

Below is text from a scientific paper (arxiv:{source_id} — "{source_title}").
Generate exactly {n_questions} distinct questions that:
1. Are answerable from the text below (the answer is IN the text)
2. Sound like natural research questions (not "what does this paper say about X")
3. Are specific enough that ONLY this paper's content would answer them
4. Do NOT mention the paper title or arxiv ID in the question

Text:
{context}

Return a JSON array of {n_questions} question strings. Example format:
["Question 1?", "Question 2?"]"""

    resp = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=600,
        temperature=0.4,
        response_format={"type": "json_object"},
    )

    raw = resp.choices[0].message.content.strip()
    try:
        parsed = json.loads(raw)
        # Handle both {"questions": [...]} and direct [...]
        if isinstance(parsed, dict):
            questions_list = next(iter(parsed.values()))
        else:
            questions_list = parsed
        questions_list = [q for q in questions_list if isinstance(q, str)][:n_questions]
    except Exception as exc:
        logger.error("Failed to parse questions for %s: %s — raw: %s", source_id, exc, raw[:200])
        return []

    # Generate a ground-truth answer summary for each question
    results = []
    for q in questions_list:
        answer_resp = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Answer based only on the provided text. Be concise (2-3 sentences)."},
                {"role": "user", "content": f"Text:\n{context}\n\nQuestion: {q}\n\nAnswer:"},
            ],
            max_tokens=150,
            temperature=0.1,
        )
        summary = answer_resp.choices[0].message.content.strip()
        results.append({
            "query": q,
            "ground_truth_citations": [source_id] + target_ids,
            "ground_truth_answer_summary": summary,
            "num_hops": 1 + len(target_ids),
        })

    return results


async def generate_benchmark(output_path: Path) -> None:
    client = openai.AsyncOpenAI()
    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_lookup = {p["arxiv_id"]: p for p in manifest["papers"]}

    questions = []
    q_idx = 1

    for cluster in CLUSTER_DEFS:
        source = cluster["source"]
        targets = cluster["targets"]
        n = cluster["n_questions"]
        logger.info("Generating %d questions from %s → %s", n, source, targets)

        new_qs = await _generate_questions_from_chunks(client, source, targets, n, manifest_lookup)
        for q in new_qs:
            q["id"] = f"Q{q_idx:02d}"
            q_idx += 1
            questions.append(q)
            logger.info("  %s: %s", q["id"], q["query"][:70])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Written %d questions → %s", len(questions), output_path)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=_OUTPUT_PATH)
    args = parser.parse_args()
    asyncio.run(generate_benchmark(args.output))


if __name__ == "__main__":
    main()
