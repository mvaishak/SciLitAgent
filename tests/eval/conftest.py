"""Shared fixtures for eval tests."""

import json
from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_parsed_paper():
    with open(FIXTURES_DIR / "sample_parsed_paper.json") as f:
        return json.load(f)


@pytest.fixture
def benchmark_contradictions():
    with open(FIXTURES_DIR / "benchmark_contradictions.json") as f:
        return json.load(f)


@pytest.fixture
def multihop_questions():
    with open(FIXTURES_DIR / "multihop_questions.json") as f:
        return json.load(f)


@pytest.fixture
def factual_questions():
    with open(FIXTURES_DIR / "factual_questions.json") as f:
        return json.load(f)
