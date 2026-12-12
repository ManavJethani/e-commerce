import math
from typing import Iterable


def precision_at_k(ranking: list[str], relevant: set[str] | dict[str, int], k: int = 5) -> float | None:
    if not relevant:
        return None
    hits = sum(1 for document_id in ranking[:k] if document_id in relevant)
    return hits / min(k, len(ranking[:k])) if ranking[:k] else None


def recall_at_k(ranking: list[str], relevant: set[str] | dict[str, int], k: int = 5) -> float | None:
    if not relevant:
        return None
    retrieved = set(ranking[:k])
    return len(retrieved.intersection(set(relevant))) / len(relevant)


def reciprocal_rank(ranking: list[str], relevant: set[str] | dict[str, int], k: int = 5) -> float | None:
    if not relevant:
        return None
    for rank, document_id in enumerate(ranking[:k], start=1):
        if document_id in relevant:
            return 1.0 / rank
    return 0.0


def dcg(relevance: Iterable[float]) -> float:
    return sum(score / math.log2(rank + 1) for rank, score in enumerate(relevance, start=1))


def ndcg_at_k(ranking: list[str], relevant: dict[str, int], k: int = 5) -> float | None:
    if not relevant:
        return None
    gain = [relevant.get(document_id, 0) for document_id in ranking[:k]]
    ideal = sorted(relevant.values(), reverse=True)[:k]
    ideal_gain = dcg(ideal)
    if ideal_gain <= 0:
        return None
    return dcg(gain) / ideal_gain


def aggregate_retrieval_metrics(rows: list[dict]) -> dict:
    names = ("precision_at_5", "recall_at_5", "mrr_at_5", "ndcg_at_5")
    result = {}
    for name in names:
        values = [row[name] for row in rows if row.get(name) is not None]
        result[name] = {
            "average": sum(values) / len(values) if values else None,
            "applicable": len(values),
            "not_applicable": len(rows) - len(values),
        }
    return result
