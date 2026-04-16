"""Streamlit results dashboard.

M4-T01: Query interface, A/B comparison, graph visualization, eval scores.
"""

import json
import logging
from pathlib import Path

import streamlit as st

logger = logging.getLogger(__name__)

_DATA_DIR = Path("data")
_AB_PATH = _DATA_DIR / "ab_comparison.json"
_BENCHMARK_PATH = _DATA_DIR / "benchmark_questions.json"
_GRAPH_PATH = _DATA_DIR / "citation_graph.json"


def _load_json(path: Path) -> dict | list | None:  # noqa: ANN401
    """Load JSON file, returning None if not found."""
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
    return None


def tab_query_interface() -> None:
    """Tab 1: Query interface with mode selector and answer display."""
    st.header("Query Interface")

    query = st.text_input("Enter your query:", placeholder="What is retrieval-augmented generation?")
    mode = st.selectbox("Retrieval mode:", ["graph_augmented", "vector_only"])

    if st.button("Run Query") and query:
        st.info(f"Running query in **{mode}** mode...")
        st.warning(
            "Live query requires Qdrant and API keys to be configured. "
            "Start Docker services and configure .env before running queries."
        )

        # Placeholder for live query execution
        st.json({
            "query": query,
            "mode": mode,
            "status": "Configure services to run live queries",
        })


def tab_ab_comparison() -> None:
    """Tab 2: A/B comparison bar charts."""
    st.header("A/B Comparison: Vector-Only vs Graph-Augmented")

    ab_data = _load_json(_AB_PATH)
    if ab_data is None:
        st.warning(f"No A/B comparison data found at {_AB_PATH}. Run the evaluation first.")
        st.code("python -m src.evaluation.run_eval --benchmark data/benchmark_questions.json --mode vector_only\n"
                "python -m src.evaluation.run_eval --benchmark data/benchmark_questions.json --mode graph_augmented\n"
                "python -m src.evaluation.compare", language="bash")
        return

    vo = ab_data.get("vector_only", {})
    ga = ab_data.get("graph_augmented", {})
    delta = ab_data.get("delta", {})

    # Metrics comparison
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            "Faithfulness",
            f"{ga.get('mean_faithfulness', 0):.4f}",
            f"{delta.get('faithfulness', 0):+.4f}",
        )
    with col2:
        st.metric(
            "Citation Recall",
            f"{ga.get('mean_citation_recall', 0):.4f}",
            f"{delta.get('citation_recall', 0):+.4f}",
        )
    with col3:
        st.metric(
            "Answer Relevancy",
            f"{ga.get('mean_answer_relevancy', 0):.4f}",
            f"{delta.get('answer_relevancy', 0):+.4f}",
        )

    # Bar chart
    import pandas as pd

    metrics = ["Faithfulness", "Citation Recall", "Answer Relevancy"]
    vo_values = [
        vo.get("mean_faithfulness", 0),
        vo.get("mean_citation_recall", 0),
        vo.get("mean_answer_relevancy", 0),
    ]
    ga_values = [
        ga.get("mean_faithfulness", 0),
        ga.get("mean_citation_recall", 0),
        ga.get("mean_answer_relevancy", 0),
    ]

    df = pd.DataFrame({
        "Metric": metrics * 2,
        "Score": vo_values + ga_values,
        "Mode": ["Vector-Only"] * 3 + ["Graph-Augmented"] * 3,
    })

    st.bar_chart(df.pivot(index="Metric", columns="Mode", values="Score"))

    # Win/loss summary
    st.subheader("Question-Level Results")
    col1, col2, col3 = st.columns(3)
    col1.metric("Graph Wins", ab_data.get("questions_where_graph_wins", 0))
    col2.metric("Vector Wins", ab_data.get("questions_where_vector_wins", 0))
    col3.metric("Ties", ab_data.get("ties", 0))


def tab_graph_visualization() -> None:
    """Tab 3: Citation graph visualization using pyvis."""
    st.header("Citation Graph Visualization")

    graph_data = _load_json(_GRAPH_PATH)
    if graph_data is None:
        st.warning(f"No citation graph found at {_GRAPH_PATH}. Run the ingestion pipeline first.")
        return

    try:
        import networkx as nx
        from pyvis.network import Network
        import tempfile

        g = nx.node_link_graph(graph_data)

        st.write(f"**Nodes:** {g.number_of_nodes()} | **Edges:** {g.number_of_edges()}")

        # Limit display for performance
        max_nodes = st.slider("Max nodes to display:", 10, min(200, g.number_of_nodes()), 50)

        # Take subgraph of top nodes by degree
        top_nodes = sorted(g.nodes, key=lambda n: g.degree(n), reverse=True)[:max_nodes]
        subgraph = g.subgraph(top_nodes)

        net = Network(height="600px", width="100%", notebook=False)
        net.from_nx(subgraph)

        # Color nodes by hop depth if available
        for node in net.nodes:
            hop = g.nodes.get(node["id"], {}).get("hop_depth", 0)
            colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]
            node["color"] = colors[min(hop, len(colors) - 1)]

        with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as f:
            net.save_graph(f.name)
            html_content = Path(f.name).read_text()
            st.components.v1.html(html_content, height=620, scrolling=True)

    except ImportError as exc:
        st.error(f"Missing dependency for graph visualization: {exc}")


def tab_eval_scores() -> None:
    """Tab 4: Table of all benchmark questions with per-question scores."""
    st.header("Evaluation Scores")

    # Check for eval results
    vo_path = _DATA_DIR / "eval_results_vector_only.json"
    ga_path = _DATA_DIR / "eval_results_graph_augmented.json"

    if not vo_path.exists() and not ga_path.exists():
        st.warning("No evaluation results found. Run the evaluation first.")
        return

    import pandas as pd

    rows = []
    for mode, path in [("vector_only", vo_path), ("graph_augmented", ga_path)]:
        data = _load_json(path)
        if data:
            for r in data:
                rows.append({
                    "Question ID": r.get("question_id", ""),
                    "Mode": mode,
                    "Faithfulness": r.get("faithfulness", 0),
                    "Citation Recall": r.get("citation_recall", 0),
                    "Answer Relevancy": r.get("answer_relevancy", 0),
                    "Latency (ms)": r.get("latency_ms", 0),
                })

    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)

        # Summary stats
        st.subheader("Summary Statistics")
        st.dataframe(
            df.groupby("Mode")[["Faithfulness", "Citation Recall", "Answer Relevancy"]].mean(),
            use_container_width=True,
        )
    else:
        st.info("No results to display.")


def main() -> None:
    """Main Streamlit app entry point."""
    st.set_page_config(
        page_title="Scientific Literature Intelligence",
        page_icon="🔬",
        layout="wide",
    )

    st.title("Scientific Literature Intelligence Platform")
    st.caption("Multi-hop reasoning over scientific papers with citation graph augmented retrieval")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Query Interface",
        "A/B Comparison",
        "Graph Visualization",
        "Eval Scores",
    ])

    with tab1:
        tab_query_interface()
    with tab2:
        tab_ab_comparison()
    with tab3:
        tab_graph_visualization()
    with tab4:
        tab_eval_scores()


if __name__ == "__main__":
    main()
