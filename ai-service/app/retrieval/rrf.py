from typing import Any


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[dict]:
    """Merge ranked results with RRF: ``weight / (k + rank)``."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("Weights must match the number of ranked lists")

    fused: dict[str, dict[str, Any]] = {}
    for list_index, results in enumerate(ranked_lists):
        weight = weights[list_index]
        for rank, result in enumerate(results, start=1):
            document_id = result.get("id")
            if not document_id:
                continue
            if document_id not in fused:
                fused[document_id] = {
                    **result,
                    "id": document_id,
                    "rrf_score": 0.0,
                    "retrieval_sources": [],
                    "source_ranks": {},
                }
            entry = fused[document_id]
            entry["rrf_score"] += weight / (k + rank)
            source = result.get("retrieval_source", f"source_{list_index}")
            if source not in entry["retrieval_sources"]:
                entry["retrieval_sources"].append(source)
            entry["source_ranks"][source] = rank

    return sorted(
        fused.values(),
        key=lambda item: (
            -item["rrf_score"],
            -len(item["retrieval_sources"]),
            "bm25" not in item["retrieval_sources"],
            min(item["source_ranks"].values()),
        ),
    )
