import pytest

from app.retrieval.rrf import reciprocal_rank_fusion


def test_rrf_rewards_documents_returned_by_multiple_sources():
    semantic = [{"id": "A", "retrieval_source": "semantic"}, {"id": "B", "retrieval_source": "semantic"}]
    bm25 = [{"id": "B", "retrieval_source": "bm25"}, {"id": "C", "retrieval_source": "bm25"}]
    results = reciprocal_rank_fusion([semantic, bm25])
    assert results[0]["id"] == "B"
    assert results[0]["retrieval_sources"] == ["semantic", "bm25"]


def test_rrf_deduplicates_same_document():
    results = reciprocal_rank_fusion([[{"id": "A", "retrieval_source": "semantic"}], [{"id": "A", "retrieval_source": "bm25"}]])
    assert len(results) == 1
    assert set(results[0]["retrieval_sources"]) == {"semantic", "bm25"}


def test_rrf_preserves_source_ranks():
    results = reciprocal_rank_fusion([[{"id": "A", "retrieval_source": "semantic"}, {"id": "B", "retrieval_source": "semantic"}], [{"id": "B", "retrieval_source": "bm25"}]])
    result_b = next(item for item in results if item["id"] == "B")
    assert result_b["source_ranks"] == {"semantic": 2, "bm25": 1}


def test_rrf_empty_results():
    assert reciprocal_rank_fusion([[], []]) == []


def test_rrf_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], k=0)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[{"id": "A"}], [{"id": "B"}]], weights=[1.0])


def test_rrf_prefers_bm25_on_equal_single_source_scores():
    semantic = [{"id": "irrelevant-product", "retrieval_source": "semantic"}]
    bm25 = [{"id": "returns-policy", "retrieval_source": "bm25"}]

    results = reciprocal_rank_fusion([semantic, bm25])

    assert results[0]["id"] == "returns-policy"
