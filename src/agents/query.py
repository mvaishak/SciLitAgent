"""CLI entry point for querying the pipeline.

Usage:
    python -m src.agents.query --query "What is RAG?" --mode graph_augmented
"""

from src.agents.orchestrator import main

if __name__ == "__main__":
    main()
