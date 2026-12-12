import asyncio

from app.services.retrieval_service import RetrievalService


class FakeHybridRetriever:
    def __init__(self, results):
        self.results = results
        self.calls = []

    async def search(self, query, top_k):
        self.calls.append((query, top_k))
        return self.results


class FakeReranker:
    def __init__(self):
        self.calls = []

    def rerank(self, query, candidates, top_k):
        self.calls.append((query, candidates, top_k))
        return list(reversed(candidates))[:top_k]


def test_retrieval_fetches_extra_candidates_and_assigns_final_rank():
    candidates = [
        {"id": "A", "document": "A", "rrf_score": 0.1, "reranker_score": 0.1, "retrieval_sources": ["semantic"], "source_ranks": {"semantic": 1}},
        {"id": "B", "document": "B", "rrf_score": 0.2, "reranker_score": 0.2, "retrieval_sources": ["bm25"], "source_ranks": {"bm25": 1}},
    ]
    hybrid, reranker = FakeHybridRetriever(candidates), FakeReranker()
    results = asyncio.run(RetrievalService(hybrid, reranker).retrieve("query", top_k=3))

    assert hybrid.calls == [("query", 20)]
    assert reranker.calls[0][2] == 3
    assert [result["id"] for result in results] == ["B", "A"]
    assert [result["final_rank"] for result in results] == [1, 2]


def test_retrieval_skips_reranker_when_hybrid_returns_no_candidates():
    hybrid, reranker = FakeHybridRetriever([]), FakeReranker()
    assert asyncio.run(RetrievalService(hybrid, reranker).retrieve("query")) == []
    assert reranker.calls == []


def test_retrieval_candidate_limit_is_capped_at_forty():
    hybrid, reranker = FakeHybridRetriever([]), FakeReranker()
    asyncio.run(RetrievalService(hybrid, reranker).retrieve("query", top_k=20))
    assert hybrid.calls == [("query", 40)]
