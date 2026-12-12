
import asyncio
from types import SimpleNamespace

from app.embeddings.embedding_service import EmbeddingService


class FakeEmbeddings:
    async def create(self, model, input):
        return SimpleNamespace(
            data=[
                SimpleNamespace(
                    index=index,
                    embedding=[float(index)] * 1536,
                )
                for index in reversed(range(len(input)))
            ]
        )


class FakeClient:
    def __init__(self):
        self.embeddings = FakeEmbeddings()


def test_content_hash_is_deterministic():
    service = EmbeddingService(client=FakeClient())

    first = service.content_hash("Product description")
    second = service.content_hash("Product description")

    assert first == second


def test_content_hash_changes_when_content_changes():
    service = EmbeddingService(client=FakeClient())

    first = service.content_hash("Product description")
    second = service.content_hash("Updated product description")

    assert first != second


def test_batch_respects_item_limit():
    service = EmbeddingService(
        client=FakeClient(),
        batch_size=2,
    )

    batches = list(
        service.build_batches(["first", "second", "third"])
    )

    assert len(batches) == 2
    assert len(batches[0][1]) == 2
    assert len(batches[1][1]) == 1


def test_batch_rejects_empty_input():
    service = EmbeddingService(client=FakeClient())

    try:
        list(service.build_batches(["valid", ""]))
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_embedding_response_order_is_preserved():
    service = EmbeddingService(client=FakeClient())

    result = asyncio.run(
        service.embed_texts(["first", "second", "third"])
    )

    assert len(result) == 3
    assert result[0][0] == 0.0
    assert result[1][0] == 1.0
    assert result[2][0] == 2.0
    assert all(len(vector) == 1536 for vector in result)
