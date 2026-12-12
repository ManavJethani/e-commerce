import logging

from fastapi import APIRouter, HTTPException, Request

from app.schemas.retrieval import RetrievalRequest, RetrievedDocument, RetrievalResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["Retrieval"])


@router.post("/retrieve", response_model=RetrievalResponse)
async def retrieve(request: Request, payload: RetrievalRequest) -> RetrievalResponse:
    service = getattr(request.app.state, "retrieval_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Retrieval is currently unavailable.")

    try:
        raw_results = await service.retrieve(payload.query, payload.top_k)
        results = [
            RetrievedDocument(
                document_id=result["id"],
                document=result["document"],
                metadata=result.get("metadata", {}),
                rrf_score=result["rrf_score"],
                reranker_score=result["reranker_score"],
                retrieval_sources=result["retrieval_sources"],
                source_ranks=result["source_ranks"],
                final_rank=result["final_rank"],
            )
            for result in raw_results
        ]
        return RetrievalResponse(query=payload.query, results=results, total_results=len(results))
    except Exception as error:
        logger.exception("Retrieval request failed")
        raise HTTPException(status_code=500, detail="Retrieval failed.") from error
