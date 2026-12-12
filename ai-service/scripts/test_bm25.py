from app.retrieval.bm25_retriever import BM25Retriever
from app.vectorstore.chroma_client import ChromaClient


def main() -> None:
    client = ChromaClient()
    client.connect()
    try:
        retriever = BM25Retriever(client.get_collection())
        count = retriever.build_index()
        print(f"\nBM25 documents indexed: {count}")
        for query in [
            "Nike Air Zoom Pegasus Lite",
            "return policy",
            "how can I track my order",
            "shipping delivery time",
        ]:
            print(f"\nQuery: {query}")
            for result in retriever.search(query, top_k=3):
                print({
                    "id": result["id"],
                    "score": round(result["score"], 4),
                    "metadata": result["metadata"],
                    "preview": result["document"][:120],
                })
    finally:
        client.close()


if __name__ == "__main__":
    main()
