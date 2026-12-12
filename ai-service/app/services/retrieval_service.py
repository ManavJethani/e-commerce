from typing import Any

from starlette.concurrency import run_in_threadpool


class RetrievalService:
    """Coordinates hybrid candidate retrieval and synchronous reranking."""

    def __init__(self, hybrid_retriever: Any, reranker: Any) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker

    async def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        candidate_k = min(max(top_k * 4, 20), 40)
        candidates = await self.hybrid_retriever.search(query, top_k=candidate_k)
        if not candidates:
            return []

        reranked = await run_in_threadpool(
            self.reranker.rerank,
            query,
            candidates,
            top_k,
        )
        return [
            {**result, "final_rank": rank}
            for rank, result in enumerate(reranked, start=1)
        ]
