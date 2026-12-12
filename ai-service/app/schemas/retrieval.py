from typing import Any

from pydantic import BaseModel, Field


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)


class RetrievedDocument(BaseModel):
    document_id: str
    document: str
    metadata: dict[str, Any]
    rrf_score: float
    reranker_score: float
    retrieval_sources: list[str]
    source_ranks: dict[str, int]
    final_rank: int


class RetrievalResponse(BaseModel):
    query: str
    results: list[RetrievedDocument]
    total_results: int
