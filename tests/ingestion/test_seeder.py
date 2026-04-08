"""Tests for the citation neighbourhood seeder."""

from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest

from src.ingestion.seeder import ManifestEntry, SeedManifest, seed_corpus
from src.ingestion.semantic_scholar import SemanticScholarPaper


def _make_paper(
    arxiv_id: str | None,
    title: str = "Test Paper",
    year: int = 2021,
    s2_id: str | None = None,
) -> SemanticScholarPaper:
    return SemanticScholarPaper(
        s2_id=s2_id or f"s2_{arxiv_id}",
        arxiv_id=arxiv_id,
        title=title,
        year=year,
        reference_count=0,
    )


def _patch_seeder(mocker, get_refs_side_effect, sleep_side_effect=None):
    """Patch get_references and asyncio.sleep used inside seeder.py."""
    mock_refs = mocker.patch(
        "src.ingestion.seeder.get_references",
        new=AsyncMock(side_effect=get_refs_side_effect),
    )
    mocker.patch(
        "src.ingestion.seeder.asyncio.sleep",
        new=AsyncMock(return_value=None),
    )
    # Mock aiohttp.ClientSession to avoid real network connections
    mock_session = AsyncMock(spec=aiohttp.ClientSession)
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=None)
    mocker.patch("src.ingestion.seeder.aiohttp.ClientSession", return_value=mock_session)
    return mock_refs


# ---------------------------------------------------------------------------
# Test 1
# ---------------------------------------------------------------------------


async def test_seed_corpus_includes_all_seeds_at_hop_0(mocker) -> None:
    """Seeds must appear at hop_depth=0 even when they have no references."""

    async def empty_refs(paper_id: str, session) -> list[SemanticScholarPaper]:
        return []

    _patch_seeder(mocker, empty_refs)

    manifest = await seed_corpus(["2005.14165", "2208.09257"], max_hops=2)

    arxiv_ids = [e.arxiv_id for e in manifest.papers]
    assert "2005.14165" in arxiv_ids
    assert "2208.09257" in arxiv_ids

    for entry in manifest.papers:
        assert entry.hop_depth == 0

    assert manifest.total_papers == 2
    assert manifest.total_papers == len(manifest.papers)


# ---------------------------------------------------------------------------
# Test 2
# ---------------------------------------------------------------------------


async def test_seed_corpus_discovers_hop_1_papers(mocker) -> None:
    """References of the seed paper must appear at hop_depth=1."""

    async def refs_for_seed(paper_id: str, session) -> list[SemanticScholarPaper]:
        if paper_id == "arXiv:2005.14165":
            return [
                _make_paper("1111.0001", title="Hop-1 Paper A", year=2020),
                _make_paper("1111.0002", title="Hop-1 Paper B", year=2021),
            ]
        return []

    _patch_seeder(mocker, refs_for_seed)

    manifest = await seed_corpus(["2005.14165"], max_hops=1)

    arxiv_ids = [e.arxiv_id for e in manifest.papers]
    assert "2005.14165" in arxiv_ids
    assert "1111.0001" in arxiv_ids
    assert "1111.0002" in arxiv_ids
    assert manifest.total_papers == 3

    hop1 = {e.arxiv_id: e.hop_depth for e in manifest.papers}
    assert hop1["1111.0001"] == 1
    assert hop1["1111.0002"] == 1


# ---------------------------------------------------------------------------
# Test 3
# ---------------------------------------------------------------------------


async def test_seed_corpus_deduplicates_across_hops(mocker) -> None:
    """A paper already seen at hop 1 must not be re-added at hop 2 (no duplicates)."""

    async def circular_refs(paper_id: str, session) -> list[SemanticScholarPaper]:
        if paper_id == "arXiv:2005.14165":
            return [_make_paper("1111.0001", title="Hop-1 Paper")]
        if paper_id == "arXiv:1111.0001":
            # Circular: references back to the seed
            return [_make_paper("2005.14165", title="Seed Paper (circular)")]
        return []

    _patch_seeder(mocker, circular_refs)

    manifest = await seed_corpus(["2005.14165"], max_hops=2)

    arxiv_ids = [e.arxiv_id for e in manifest.papers]
    assert arxiv_ids.count("2005.14165") == 1, "seed must appear exactly once"
    assert manifest.total_papers == 2
    assert manifest.total_papers == len(manifest.papers)


# ---------------------------------------------------------------------------
# Test 4
# ---------------------------------------------------------------------------


async def test_seed_corpus_respects_max_papers(mocker) -> None:
    """total_papers must stay well below unconstrained growth when max_papers is set."""
    call_count = [0]

    async def always_10_new(paper_id: str, session) -> list[SemanticScholarPaper]:
        batch = call_count[0]
        call_count[0] += 1
        return [
            _make_paper(f"gen.{batch:04d}.{i:04d}", title=f"Gen {batch}-{i}")
            for i in range(10)
        ]

    _patch_seeder(mocker, always_10_new)

    manifest = await seed_corpus(["2005.14165"], max_hops=2, max_papers=5)

    # May slightly exceed during final paper's reference list processing
    assert manifest.total_papers <= 5 + 10
    # Must be nowhere near unconstrained growth (would be >100 without the cap)
    assert manifest.total_papers < 50
    assert manifest.total_papers == len(manifest.papers)


# ---------------------------------------------------------------------------
# Test 5
# ---------------------------------------------------------------------------


async def test_seed_corpus_skips_papers_without_arxiv_id(mocker) -> None:
    """References with arxiv_id=None must be silently skipped."""

    async def refs_with_none(paper_id: str, session) -> list[SemanticScholarPaper]:
        if paper_id == "arXiv:2005.14165":
            return [
                _make_paper("1111.0001", title="Has arXiv ID"),
                _make_paper(None, title="No arXiv ID", s2_id="s2_no_arxiv"),
            ]
        return []

    _patch_seeder(mocker, refs_with_none)

    manifest = await seed_corpus(["2005.14165"], max_hops=1)

    arxiv_ids = [e.arxiv_id for e in manifest.papers]
    assert "1111.0001" in arxiv_ids
    assert None not in arxiv_ids
    assert manifest.total_papers == 2


# ---------------------------------------------------------------------------
# Test 6
# ---------------------------------------------------------------------------


def test_manifest_serialises_and_deserialises() -> None:
    """SeedManifest must round-trip through model_dump_json / model_validate_json."""
    original = SeedManifest(
        papers=[
            ManifestEntry(arxiv_id="2005.14165", title="RAG Paper", year=2020, hop_depth=0),
            ManifestEntry(arxiv_id="1111.0001", title="Ref Paper", year=2021, hop_depth=1),
        ],
        seed_arxiv_ids=["2005.14165"],
        total_papers=2,
        internal_resolution_rate=None,
    )

    json_str = original.model_dump_json()
    restored = SeedManifest.model_validate_json(json_str)

    assert restored == original
    assert len(restored.papers) == 2
    assert restored.papers[0].hop_depth == 0
    assert restored.papers[1].hop_depth == 1
    assert restored.total_papers == 2


# ---------------------------------------------------------------------------
# Integration test (skipped in CI)
# ---------------------------------------------------------------------------


@pytest.mark.integration
async def test_live_seed_single_hop() -> None:
    """Live S2 API: single seed, 1 hop, max 30 papers."""
    manifest = await seed_corpus(["2005.14165"], max_hops=1, max_papers=30)

    assert manifest.total_papers >= 10
    assert all(e.hop_depth in {0, 1} for e in manifest.papers)
    # Validate that the object is a valid SeedManifest (structural check)
    SeedManifest.model_validate(manifest.model_dump())
