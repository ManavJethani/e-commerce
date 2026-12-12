from app.vectorstore.chroma_client import ChromaClient


def test_chroma_collection_creation(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "app.vectorstore.chroma_client.CHROMA_DIR",
        tmp_path / "chroma",
    )

    client = ChromaClient()
    collection = client.connect()

    assert collection.name == "ecommerce_knowledge"
    assert collection.count() == 0

    health = client.health()

    assert health["collection"] == "ecommerce_knowledge"
    assert health["count"] == 0

    client.close()