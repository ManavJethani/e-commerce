import asyncio

from app.retrieval.hybrid_retriever import HybridRetriever


class FakeEmbeddingService:
    def __init__(self):
        self.queries = []

    async def embed_texts(self, texts):
        self.queries.extend(texts)
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeCollection:
    def query(self, **kwargs):
        return {
            "ids": [["A", "B"]],
            "documents": [["Semantic result A", "Semantic result B"]],
            "metadatas": [[{"type": "product"}, {"type": "faq"}]],
            "distances": [[0.1, 0.2]],
        }


class FakeBM25Retriever:
    def search(self, query, top_k=10):
        return [
            {"id": "B", "document": "Lexical result B", "metadata": {"type": "faq"}, "score": 10.0, "rank": 1},
            {"id": "C", "document": "Lexical result C", "metadata": {"type": "policy"}, "score": 8.0, "rank": 2},
        ]


def build_retriever():
    return HybridRetriever(FakeCollection(), FakeBM25Retriever(), FakeEmbeddingService())


def test_semantic_search_maps_chroma_result_shape():
    results = asyncio.run(build_retriever().semantic_search("running shoes", top_k=2))
    assert [result["id"] for result in results] == ["A", "B"]
    assert results[0]["retrieval_source"] == "semantic"
    assert results[1]["distance"] == 0.2


def test_hybrid_search_fuses_semantic_and_lexical_results():
    results = asyncio.run(build_retriever().search("running shoes", top_k=3))
    assert [result["id"] for result in results] == ["B", "A", "C"]
    assert results[0]["retrieval_sources"] == ["semantic", "bm25"]


def test_hybrid_search_handles_empty_query_without_embedding():
    retriever = build_retriever()
    assert asyncio.run(retriever.search("")) == []
    assert retriever.embedding_service.queries == []


def test_hybrid_search_respects_top_k():
    results = asyncio.run(build_retriever().search("running shoes", top_k=1))
    assert len(results) == 1
