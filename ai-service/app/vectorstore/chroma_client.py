import os
from pathlib import Path

import chromadb


AI_SERVICE_ROOT = Path(__file__).resolve().parents[2]

CHROMA_DIR = Path(
    os.getenv(
        "CHROMA_PERSIST_DIR",
        str(AI_SERVICE_ROOT / "data" / "chroma"),
    )
)

COLLECTION_NAME = "ecommerce_knowledge"

class ChromaClient:

    def __init__(self):
        self.client = None
        self.collection = None

    def connect(self):
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={
                "description": "E-commerce product and knowledge embeddings",
                "hnsw:space": "cosine",
            },
        )

        return self.collection

    def get_collection(self):
        if self.collection is None:
            raise RuntimeError(
                "ChromaDB is not connected. Call connect() first."
            )

        return self.collection

    def health(self):
        collection = self.get_collection()

        return {
            "collection": collection.name,
            "count": collection.count(),
            "persist_directory": str(CHROMA_DIR),
        }

    def close(self):
        self.collection = None
        self.client = None


chroma_client = ChromaClient()