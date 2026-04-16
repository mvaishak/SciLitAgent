"""Graph enrichment with extracted entities.

M2-T04: Adds entity attributes and 'evaluates' edges to the citation graph.
"""

import logging

from src.agents.entity_extractor import EntityExtractionResult
from src.graph.citation_graph import CitationGraph

logger = logging.getLogger(__name__)


def enrich_graph(
    graph: CitationGraph,
    entity_results: dict[str, EntityExtractionResult],
) -> CitationGraph:
    """Enrich the citation graph with entity data from extraction results.

    For each paper (keyed by arxiv_id):
    - Adds node attributes: models_mentioned, datasets_mentioned, benchmark_claims
    - Adds 'evaluates' edges between papers sharing (model_name, dataset_name) pairs

    Args:
        graph: The citation graph to enrich.
        entity_results: Mapping of arxiv_id to extraction results.

    Returns:
        The same graph instance, enriched in-place.
    """
    # Aggregate entity results per paper
    paper_entities: dict[str, EntityExtractionResult] = {}
    for paper_id, result in entity_results.items():
        if paper_id not in paper_entities:
            paper_entities[paper_id] = EntityExtractionResult(
                model_names=[],
                dataset_names=[],
                metric_names=[],
                benchmark_claims=[],
            )
        existing = paper_entities[paper_id]
        existing.model_names.extend(result.model_names)
        existing.dataset_names.extend(result.dataset_names)
        existing.metric_names.extend(result.metric_names)
        existing.benchmark_claims.extend(result.benchmark_claims)

    # Deduplicate and add node attributes
    for paper_id, entities in paper_entities.items():
        if paper_id not in graph.graph.nodes:
            continue

        graph.graph.nodes[paper_id]["models_mentioned"] = sorted(set(entities.model_names))
        graph.graph.nodes[paper_id]["datasets_mentioned"] = sorted(set(entities.dataset_names))
        graph.graph.nodes[paper_id]["benchmark_claims"] = [
            c.model_dump() for c in entities.benchmark_claims
        ]

    # Add 'evaluates' edges between papers sharing (model, dataset) pairs
    paper_ids = list(paper_entities.keys())
    for i, paper_a in enumerate(paper_ids):
        claims_a = paper_entities[paper_a].benchmark_claims
        pairs_a = {(c.model_name, c.dataset_name) for c in claims_a}
        if not pairs_a:
            continue

        for paper_b in paper_ids[i + 1 :]:
            claims_b = paper_entities[paper_b].benchmark_claims
            pairs_b = {(c.model_name, c.dataset_name) for c in claims_b}
            shared = pairs_a & pairs_b
            if shared:
                graph.add_evaluates_edge(paper_a, paper_b)
                logger.info(
                    "Added evaluates edge: %s <-> %s (shared: %s)",
                    paper_a,
                    paper_b,
                    shared,
                )

    logger.info(
        "Graph enrichment complete: %d papers enriched",
        len(paper_entities),
    )
    return graph
