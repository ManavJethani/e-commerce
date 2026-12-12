from typing import Literal

from pydantic import BaseModel, Field


SupportedColorField = Literal["source_type", "category", "brand"]


class EmbeddingVisualizationRequest(BaseModel):
    sample_size: int = Field(default=2000, ge=100, le=5000)
    perplexity: int = Field(default=30, ge=5, le=500)
    random_state: int = Field(default=42, ge=0, le=1000000)
    color_by: SupportedColorField = "source_type"


class EmbeddingVisualizationResponse(BaseModel):
    figure: dict
    total_indexed_documents: int
    projected_points: int
    original_embedding_dimensions: int
    projection_dimensions: int
    sampling: dict
    configuration: dict
