import importlib
from pathlib import Path


def test_src_importable():
    """Assert that `import src` succeeds."""
    mod = importlib.import_module("src")
    assert mod is not None


def test_env_example_has_all_keys():
    """Assert .env.example contains all 8 required variable names."""
    env_path = Path(__file__).resolve().parent.parent / ".env.example"
    assert env_path.exists(), ".env.example not found"
    content = env_path.read_text(encoding="utf-8")
    required_keys = [
        "OPENAI_API_KEY",
        "COHERE_API_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
        "QDRANT_HOST",
        "QDRANT_PORT",
        "SEMANTIC_SCHOLAR_API_KEY",
    ]
    for key in required_keys:
        assert key in content, f"Missing env var: {key}"


def test_docker_compose_exists():
    """Assert docker-compose.yml exists and contains qdrant and langfuse services."""
    dc_path = Path(__file__).resolve().parent.parent / "docker-compose.yml"
    assert dc_path.exists(), "docker-compose.yml not found"
    content = dc_path.read_text(encoding="utf-8")
    assert "qdrant:" in content, "qdrant service not found in docker-compose.yml"
    assert "langfuse:" in content, "langfuse service not found in docker-compose.yml"
