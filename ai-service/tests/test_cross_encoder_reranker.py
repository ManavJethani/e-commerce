import numpy as np
import pytest

from app.retrieval.cross_encoder_reranker import CrossEncoderReranker


class FakeCrossEncoder:
    def __init__(self):
        self.last_pairs = None
        self.last_options = None

    def predict(self, pairs, batch_size=8, show_progress_bar=False, convert_to_numpy=True):
        self.last_pairs = pairs
        self.last_options = (batch_size, show_progress_bar, convert_to_numpy)
        return np.array([0.1, 0.9, 0.3])


@pytest.fixture
def model():
    return FakeCrossEncoder()


@pytest.fixture
def reranker(model):
    return CrossEncoderReranker(model=model)


@pytest.fixture
def candidates():
    return [
        {"id": "A", "document": "A product description", "metadata": {"type": "product"}},
        {"id": "B", "document": "The return policy", "metadata": {"type": "policy"}},
        {"id": "C", "document": "Shipping information", "metadata": {"type": "policy"}},
    ]


def test_reranks_by_relevance_score(reranker, candidates):
    results = reranker.rerank("What is the return policy?", candidates, top_k=3)
    assert [result["id"] for result in results] == ["B", "C", "A"]
    assert results[0]["reranker_score"] == 0.9
    assert results[0]["reranker_rank"] == 1


def test_preserves_candidate_fields(reranker, candidates):
    result = reranker.rerank("policy", candidates)[0]
    assert result["metadata"] == {"type": "policy"}
    assert "reranker_score" not in candidates[1]


def test_passes_configured_batch_options(model, candidates):
    reranker = CrossEncoderReranker(model=model, batch_size=2)
    reranker.rerank("policy", candidates)
    assert model.last_options == (2, False, True)
    assert model.last_pairs[0] == ("policy", "A product description")


def test_respects_top_k(reranker, candidates):
    assert len(reranker.rerank("policy", candidates, top_k=2)) == 2


def test_rejects_empty_query(reranker, candidates):
    assert reranker.rerank("   ", candidates) == []


def test_skips_missing_or_empty_documents(reranker):
    assert reranker.rerank("policy", [{"id": "A"}, {"id": "B", "document": ""}]) == []


def test_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        CrossEncoderReranker(model=FakeCrossEncoder(), batch_size=0)
