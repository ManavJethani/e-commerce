import pytest

from app.retrieval.bm25_retriever import BM25Retriever, tokenize


class FakeCollection:
    def get(self, include=None):
        return {
            "ids": ["product-1", "product-2", "policy-1"],
            "documents": [
                "Nike Air Zoom Pegasus Lite running shoes",
                "Adidas Ultraboost running shoes",
                "Customers can return products within 10 days",
            ],
            "metadatas": [
                {"source_type": "product", "product_id": "P1001"},
                {"source_type": "product", "product_id": "P1002"},
                {"source_type": "policy"},
            ],
        }


def test_tokenize():
    assert tokenize("Nike Air Zoom P1001") == ["nike", "air", "zoom", "p1001"]


def test_build_index():
    retriever = BM25Retriever(FakeCollection())
    assert retriever.build_index() == 3


def test_search_returns_best_lexical_match():
    retriever = BM25Retriever(FakeCollection())
    retriever.build_index()
    results = retriever.search("Nike Pegasus running", top_k=2)
    assert results[0]["id"] == "product-1"
    assert results[0]["rank"] == 1


def test_search_returns_metadata_and_positive_scores():
    retriever = BM25Retriever(FakeCollection())
    retriever.build_index()
    result = retriever.search("return policy")[0]
    assert result["metadata"] == {"source_type": "policy"}
    assert result["score"] > 0


def test_search_ignores_nonmatching_documents():
    retriever = BM25Retriever(FakeCollection())
    retriever.build_index()
    assert retriever.search("television") == []


def test_search_rejects_empty_query_and_nonpositive_limit():
    retriever = BM25Retriever(FakeCollection())
    retriever.build_index()
    assert retriever.search("") == []
    assert retriever.search("Nike", top_k=0) == []


def test_search_requires_built_index():
    with pytest.raises(RuntimeError):
        BM25Retriever(FakeCollection()).search("Nike")
