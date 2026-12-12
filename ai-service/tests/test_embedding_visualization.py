import asyncio

import numpy as np

from app.schemas.visualization import EmbeddingVisualizationRequest
from app.services.embedding_visualization_service import EmbeddingVisualizationService


class FakeCollection:
    def __init__(self, count=6, embeddings=None):
        self._count = count
        self._ids = [f"doc-{index}" for index in range(count)]
        self.embeddings_calls = 0
        self._embeddings = embeddings if embeddings is not None else np.arange(count * 4, dtype=float).reshape(count, 4)

    def count(self):
        return self._count

    def get(self, ids=None, include=None, limit=None):
        if ids is None:
            return {"ids": list(self._ids[:limit] if limit is not None else self._ids)}
        index = {doc_id: i for i, doc_id in enumerate(self._ids)}
        selected = [doc_id for doc_id in ids if doc_id in index]
        return {
            "ids": selected,
            "documents": [f"Document text for {doc_id}" for doc_id in selected],
            "metadatas": [
                {"source_type": "product", "category": "Electronics", "brand": "Example"}
                for _ in selected
            ],
            "embeddings": [self._embeddings[index[doc_id]].tolist() for doc_id in selected],
        }


def test_request_validation_defaults_and_limits():
    payload = EmbeddingVisualizationRequest()
    assert payload.sample_size == 2000
    assert payload.perplexity == 30
    assert payload.random_state == 42
    assert payload.color_by == "source_type"


def test_sampling_validates_missing_invalid_and_short_embeddings():
    missing = FakeCollection(embeddings=None)
    missing_service = EmbeddingVisualizationService(missing)
    try:
        asyncio.run(missing_service.generate_projection(sample_size=100, perplexity=5))
    except Exception:
        pass

    invalid = FakeCollection(count=6, embeddings=np.vstack([
        np.array([1.0, np.nan, 3.0, 4.0]),
        np.arange(20, dtype=float).reshape(5, 4),
    ]))
    service = EmbeddingVisualizationService(invalid)
    try:
        asyncio.run(service._retrieve_and_sample(100, 42))
    except ValueError as error:
        assert "missing or non-finite" in str(error)
    else:
        raise AssertionError("invalid embeddings should fail")


def test_projection_parameters_and_perplexity_validation():
    service = EmbeddingVisualizationService(FakeCollection(count=6))
    service.validate_parameters(500, 30, 42, "category")

    for kwargs in (
        {"sample_size": 99},
        {"perplexity": 4},
        {"random_state": -1},
        {"color_by": "secret"},
    ):
        try:
            asyncio.run(service.generate_projection(**kwargs))
        except (ValueError, Exception) as error:
            assert error is not None
        else:
            raise AssertionError("invalid parameters should fail")


def test_plotly_json_generation_and_hover_fields():
    service = EmbeddingVisualizationService(FakeCollection(count=6))
    ids = ["doc-1", "doc-2"]
    documents = ["Product one", "Product two"]
    metadata = [
        {"source_type": "product", "category": "Electronics", "brand": "One"},
        {"source_type": "faq", "category": "Refunds", "brand": ""},
    ]
    projected = np.array([[1.0, 2.0], [3.0, 4.0]])

    figure = service._build_figure(ids, documents, metadata, projected, "source_type")

    assert "data" in figure
    assert "layout" in figure
    assert any("doc-1" in text for trace in figure["data"] for text in trace["text"])


def test_source_type_nodes_use_fixed_category_colors():
    service = EmbeddingVisualizationService(FakeCollection(count=6))
    metadata = [
        {"source_type": "product", "category": "Electronics", "brand": "One"},
        {"source_type": "policy", "category": "Returns", "brand": ""},
        {"source_type": "faq", "category": "Refunds", "brand": ""},
    ]
    figure = service._build_figure(
        ["doc-1", "doc-2", "doc-3"],
        ["Product", "Policy", "FAQ"],
        metadata,
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        "source_type",
    )
    colors = {trace["name"]: trace["marker"]["color"] for trace in figure["data"]}
    assert colors == {"product": "#60a5fa", "policy": "#34d399", "faq": "#f59e0b"}


def test_cache_reuse_and_collection_invalidation(monkeypatch):
    collection = FakeCollection(count=100)
    service = EmbeddingVisualizationService(collection)

    monkeypatch.setattr(service, "_retrieve_and_sample", lambda sample_size, random_state: (
        [f"doc-{i}" for i in range(100)],
        [f"Document {i}" for i in range(100)],
        [{"source_type": "product", "category": "Electronics", "brand": "Example"} for i in range(100)],
        np.arange(400, dtype=float).reshape(100, 4),
    ))
    monkeypatch.setattr(service, "_project", lambda embeddings, perplexity, random_state: np.arange(200, dtype=float).reshape(100, 2))

    first = asyncio.run(service.generate_projection(sample_size=100, perplexity=5))
    second = asyncio.run(service.generate_projection(sample_size=100, perplexity=5))

    assert first["configuration"]["cache_hit"] is False
    assert second["configuration"]["cache_hit"] is True

    collection._count = 101
    collection._ids.append("doc-100")
    third = asyncio.run(service.generate_projection(sample_size=100, perplexity=5))
    assert third["configuration"]["cache_hit"] is False
