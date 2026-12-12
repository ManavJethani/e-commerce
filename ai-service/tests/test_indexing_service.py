import asyncio
import hashlib
import json

from app.vectorstore.indexing_service import IndexingService


class FakeEmbedder:
    def __init__(self):
        self.calls = 0

    def content_hash(self, text):
        return hashlib.sha256(text.encode()).hexdigest()

    async def embed_texts(self, texts):
        self.calls += 1
        return [[float(index)] * 3 for index, _ in enumerate(texts)]


class FakeCollection:
    def __init__(self):
        self.records = {}

    def get(self, ids, include):
        found = [(chunk_id, self.records[chunk_id]["metadata"]) for chunk_id in ids if chunk_id in self.records]
        return {"ids": [item[0] for item in found], "metadatas": [item[1] for item in found]}

    def upsert(self, ids, embeddings, documents, metadatas):
        for chunk_id, embedding, document, metadata in zip(ids, embeddings, documents, metadatas):
            self.records[chunk_id] = {"embedding": embedding, "document": document, "metadata": metadata}

    def count(self):
        return len(self.records)


class FakeChroma:
    def __init__(self):
        self.collection = FakeCollection()

    def get_collection(self):
        return self.collection


def write_dataset(path, records):
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")


def test_indexing_handles_new_unchanged_and_modified_chunks(tmp_path):
    dataset = tmp_path / "chunks.jsonl"
    records = [
        {"chunk_id": "one", "document_id": "doc", "content": "original", "metadata": {"nested": {"a": 1}}},
        {"chunk_id": "two", "document_id": "doc", "content": "second", "metadata": {}},
    ]
    write_dataset(dataset, records)
    chroma, embedder = FakeChroma(), FakeEmbedder()
    service = IndexingService(chroma, embedder, batch_size=1)

    first = asyncio.run(service.index_file(dataset))
    assert first == {"processed": 2, "inserted": 2, "updated": 0, "skipped": 0, "planned_inserts": 2, "planned_updates": 0}
    assert chroma.collection.count() == 2
    assert chroma.collection.records["one"]["metadata"]["nested"] == '{"a": 1}'

    second = asyncio.run(service.index_file(dataset))
    assert second["skipped"] == 2
    assert second["inserted"] == second["updated"] == 0
    assert embedder.calls == 2

    records[0]["content"] = "updated"
    write_dataset(dataset, records)
    third = asyncio.run(service.index_file(dataset))
    assert third["updated"] == 1
    assert third["skipped"] == 1
    assert chroma.collection.count() == 2


def test_dry_run_plans_without_embedding_or_writing(tmp_path):
    dataset = tmp_path / "chunks.jsonl"
    write_dataset(dataset, [{"chunk_id": "one", "content": "content", "metadata": {}}])
    chroma, embedder = FakeChroma(), FakeEmbedder()

    report = asyncio.run(IndexingService(chroma, embedder).index_file(dataset, dry_run=True))

    assert report["processed"] == report["planned_inserts"] == 1
    assert report["inserted"] == report["updated"] == 0
    assert chroma.collection.count() == 0
    assert embedder.calls == 0
