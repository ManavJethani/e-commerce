import logging

from fastapi import APIRouter, HTTPException, Request

from app.schemas.visualization import EmbeddingVisualizationRequest, EmbeddingVisualizationResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["Visualization"])


@router.post("/visualization/embeddings", response_model=EmbeddingVisualizationResponse)
async def visualize_embeddings(
    payload: EmbeddingVisualizationRequest,
    request: Request,
) -> EmbeddingVisualizationResponse:
    service = getattr(request.app.state, "embedding_visualization_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Embedding visualization is currently unavailable.")

    try:
        result = await service.generate_projection(
            sample_size=payload.sample_size,
            perplexity=payload.perplexity,
            random_state=payload.random_state,
            color_by=payload.color_by,
        )
        return EmbeddingVisualizationResponse(**result)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        logger.exception("Embedding visualization failed")
        raise HTTPException(status_code=500, detail="Embedding visualization failed.") from error
