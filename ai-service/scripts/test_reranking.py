import asyncio
import time
from pathlib import Path

from dotenv import load_dotenv

from app.embeddings.embedding_service import EmbeddingService
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.cross_encoder_reranker import CrossEncoderReranker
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
        hybrid = HybridRetriever(collection, bm25, EmbeddingService())
        print("Loading local cross-encoder...")
        reranker = CrossEncoderReranker()

        for query in [
            "What is the return policy?",
            "How long does shipping take?",
            "comfortable shoes for long-distance running",
            "Nike Air Zoom Pegasus Lite",
        ]:
            started = time.perf_counter()
            candidates = await hybrid.search(query, top_k=10)
            results = reranker.rerank(query, candidates, top_k=5)
            elapsed_ms = (time.perf_counter() - started) * 1000
            print(f"\nQuery: {query} ({elapsed_ms:.0f} ms)")
            for result in results:
                print({
                    "id": result["id"],
                    "reranker_score": round(result["reranker_score"], 4),
                    "rrf_score": round(result["rrf_score"], 6),
                    "preview": result["document"][:120],
                })
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
