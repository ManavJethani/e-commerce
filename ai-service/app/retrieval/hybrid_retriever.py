from typing import Any

from app.retrieval.rrf import reciprocal_rank_fusion


class HybridRetriever:
    def __init__(self, collection: Any, bm25_retriever: Any, embedding_service: Any, rrf_k: int = 60):
        self.collection = collection
        self.bm25_retriever = bm25_retriever
        self.embedding_service = embedding_service
        self.rrf_k = rrf_k

    async def semantic_search(self, query: str, top_k: int = 10) -> list[dict]:
        """Retrieve semantically similar documents from ChromaDB."""
        if not query or not query.strip() or top_k <= 0:
            return []
        embeddings = await self.embedding_service.embed_texts([query])
        if not embeddings:
            return []
        result = self.collection.query(
            query_embeddings=[embeddings[0]],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        ids = (result.get("ids") or [[]])[0] or []
        documents = (result.get("documents") or [[]])[0] or []
        metadatas = (result.get("metadatas") or [[]])[0] or []
        distances = (result.get("distances") or [[]])[0] or []
        return [
            {
                "id": document_id,
                "document": document,
                "metadata": metadata or {},
                "distance": float(distance),
                "rank": rank,
                "retrieval_source": "semantic",
            }
            for rank, (document_id, document, metadata, distance) in enumerate(
                zip(ids, documents, metadatas, distances), start=1
            )
        ]

    async def search(self, query: str, top_k: int = 10) -> list[dict]:
        if not query or not query.strip() or top_k <= 0:
            return []
        semantic_results = await self.semantic_search(query, top_k=top_k)
        lexical_results = [
            {**result, "retrieval_source": "bm25"}
            for result in self.bm25_retriever.search(query, top_k=top_k)
        ]
        return reciprocal_rank_fusion([semantic_results, lexical_results], k=self.rrf_k)[:top_k]
