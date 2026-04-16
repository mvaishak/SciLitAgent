"""Synthesis agent using GPT-4o with structured output and per-claim attribution.

M3-T03: Assembles context, runs synthesis via GPT-4o, returns structured result
with attributed claims, contradiction flags, and out-of-corpus detection.

Uses shared LLM configuration from src.llm_config for seamless provider switching.
"""

import json
import logging
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.agents.contradiction_detector import Contradiction, detect_contradictions
from src.chunking.chunker import Chunk
from src.llm_config import get_async_client, get_model_id
from src.retrieval.vector_retrieval_agent import PipelineState

logger = logging.getLogger(__name__)

_MAX_CONTEXT_TOKENS = 8000
_MANIFEST_PATH = Path("data/seed_manifest.json")


class AttributedClaim(BaseModel):
    """A claim in the synthesis answer with source attribution."""

    model_config = ConfigDict(strict=True)

    claim_text: str
    source: str  # "[Author, Year, Section]"
    arxiv_id: str


class SynthesisResult(BaseModel):
    """Structured output from the synthesis agent."""

    model_config = ConfigDict(strict=True)

    answer: str
    claims: list[AttributedClaim]
    contradictions_flagged: list[Contradiction]
    out_of_corpus_detected: bool


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _build_context(state: PipelineState) -> str:
    """Assemble context from retrieved chunks, respecting token limit."""
    parts: list[str] = []
    total_tokens = 0

    for sc in state.retrieved_chunks:
        chunk = sc.chunk
        chunk_text = f"[{chunk.arxiv_id} | {chunk.section_heading}]\n{chunk.text}"
        chunk_tokens = _estimate_tokens(chunk_text)

        if total_tokens + chunk_tokens > _MAX_CONTEXT_TOKENS:
            logger.warning(
                "Context window exceeded %d tokens, truncating at %d chunks",
                _MAX_CONTEXT_TOKENS,
                len(parts),
            )
            break

        parts.append(chunk_text)
        total_tokens += chunk_tokens

    return "\n\n---\n\n".join(parts)


def _check_out_of_corpus(query: str) -> bool:
    """Check if query references papers not in the seed manifest."""
    if not _MANIFEST_PATH.exists():
        return False

    try:
        data = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
        known_ids = {p["arxiv_id"] for p in data.get("papers", [])}
    except (json.JSONDecodeError, OSError):
        return False

    # Simple heuristic: check for arXiv ID patterns in query
    arxiv_pattern = re.compile(r"\d{4}\.\d{4,5}")
    mentioned_ids = arxiv_pattern.findall(query)

    for mid in mentioned_ids:
        if mid not in known_ids:
            return True

    return False


class SynthesisAgent:
    """LangGraph node that synthesises an answer from retrieved context."""

    def __init__(
        self,
        client: "openai.AsyncOpenAI | None" = None,  # type: ignore[name-defined]  # noqa: F821
    ) -> None:
        if client is None:
            self._client = get_async_client()
        else:
            self._client = client

    async def synthesize(self, state: PipelineState) -> PipelineState:
        """Run synthesis on the pipeline state."""
        context = _build_context(state)

        # Detect contradictions
        chunks = [sc.chunk for sc in state.retrieved_chunks]
        contradictions = detect_contradictions(chunks)

        # Check for out-of-corpus references
        out_of_corpus = _check_out_of_corpus(state.query)

        # Build system prompt
        system_prompt = (
            "You are a scientific literature synthesis agent. "
            "Given context from multiple scientific papers, answer the query with "
            "per-claim attribution. Each claim must cite the source paper. "
            "Format: for each key claim, provide the claim text, the source "
            "paper ID, and section. If papers disagree on benchmark numbers, "
            "flag the contradiction with both values and sources."
        )

        if contradictions:
            contradiction_text = "\n".join(
                f"- {c.model_name} on {c.dataset_name}/{c.metric_name}: "
                f"{c.claim_a.value} (paper {c.paper_a}) vs {c.claim_b.value} (paper {c.paper_b})"
                for c in contradictions
            )
            system_prompt += f"\n\nKnown contradictions to flag:\n{contradiction_text}"

        if out_of_corpus:
            system_prompt += (
                "\n\nIMPORTANT: The query references papers not in our corpus. "
                "Acknowledge this limitation in your response."
            )

        user_prompt = f"Query: {state.query}\n\nContext:\n{context}"

        try:
            model_name = get_model_id("synthesis")
            logger.info("Running synthesis with model: %s", model_name)

            response = await self._client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=1500,
                temperature=0.1,
            )

            answer = response.choices[0].message.content or ""

            # Parse claims from the answer (simple extraction)
            claims = self._extract_claims(answer, state)

            result = SynthesisResult(
                answer=answer,
                claims=claims,
                contradictions_flagged=contradictions,
                out_of_corpus_detected=out_of_corpus,
            )

            state.synthesis_result = result.model_dump()
            state.contradictions = [c.model_dump() for c in contradictions]

            return state

        except Exception as exc:
            logger.error("Synthesis failed: %s", exc)
            result = SynthesisResult(
                answer=f"Synthesis failed: {exc}",
                claims=[],
                contradictions_flagged=contradictions,
                out_of_corpus_detected=out_of_corpus,
            )
            state.synthesis_result = result.model_dump()
            return state

    def _extract_claims(
        self,
        answer: str,
        state: PipelineState,
    ) -> list[AttributedClaim]:
        """Extract attributed claims from the synthesis answer."""
        claims: list[AttributedClaim] = []
        paper_ids = list({sc.chunk.arxiv_id for sc in state.retrieved_chunks})

        # Split answer into sentences and attribute each to the most likely paper
        sentences = re.split(r"(?<=[.!?])\s+", answer)

        for sentence in sentences:
            if len(sentence.strip()) < 20:
                continue

            # Find which paper ID is mentioned or most relevant
            attributed_id = ""
            for pid in paper_ids:
                if pid in sentence:
                    attributed_id = pid
                    break

            if not attributed_id and paper_ids:
                attributed_id = paper_ids[0]

            if attributed_id:
                claims.append(AttributedClaim(
                    claim_text=sentence.strip(),
                    source=f"[{attributed_id}]",
                    arxiv_id=attributed_id,
                ))

        return claims

    def __call__(self, state: PipelineState) -> PipelineState:
        """Sync wrapper for LangGraph node interface."""
        import asyncio
        return asyncio.run(self.synthesize(state))
