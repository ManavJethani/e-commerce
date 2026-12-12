import asyncio
from pathlib import Path

from dotenv import load_dotenv

from app.embeddings.embedding_service import EmbeddingService
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.vectorstore.chroma_client import ChromaClient

AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(AI_SERVICE_ROOT.parent / ".env")
load_dotenv(AI_SERVICE_ROOT / ".env", override=False)


async def main() -> None:
    client = ChromaClient()
    client.connect()
    try:
        collection = client.get_collection()
        bm25 = BM25Retriever(collection)
        print(f"BM25 documents indexed: {bm25.build_index()}")
        retriever = HybridRetriever(collection, bm25, EmbeddingService())
        for query in [
            "Nike Air Zoom Pegasus Lite",
            "comfortable shoes for long-distance running",
            "What is the return policy?",
            "How can I track my order?",
            "How long does shipping take?",
        ]:
            print(f"\n{'=' * 70}\nQuery: {query}")
            for result in await retriever.search(query, top_k=5):
                print({
                    "id": result["id"],
                    "rrf_score": round(result["rrf_score"], 6),
                    "sources": result["retrieval_sources"],
                    "ranks": result["source_ranks"],
                    "preview": result["document"][:120],
                })
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
