from typing import Any, Literal

from pydantic import BaseModel, Field


class SourceDocument(BaseModel):
    """A complete source document before chunking."""

    document_id: str
    content: str = Field(min_length=1)
    source: str
    source_type: Literal["product", "policy", "faq", "manual"]
    metadata: dict[str, Any] = Field(default_factory=dict)
    version: int = 1


class DocumentChunk(BaseModel):
    """A searchable chunk derived from a source document."""

    document_id: str
    chunk_id: str
    content: str = Field(min_length=1)
    source: str
    source_type: str
    chunk_index: int
    metadata: dict[str, Any] = Field(default_factory=dict)
    version: int = 1
