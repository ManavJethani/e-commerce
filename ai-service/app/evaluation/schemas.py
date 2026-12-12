from typing import Literal

from pydantic import BaseModel, Field


class GoldenCase(BaseModel):
    id: str = Field(min_length=1, max_length=100)
    category: Literal[
        "product_discovery",
        "product_facts",
        "policies_faq",
        "order_lookup",
        "combined_rag_mcp",
        "unanswerable",
        "edge_case",
    ]
    input_message: str = Field(min_length=1, max_length=4000)
    reference_answer: str = Field(min_length=1, max_length=12000)
    required_facts: list[str] = Field(default_factory=list, max_length=30)
    expected_sources: list[str] = Field(default_factory=list, max_length=50)
    relevant_documents: dict[str, int] = Field(default_factory=dict)
    no_relevant_source_expected: bool | None = None
    no_relevant_source_reason: str | None = Field(default=None, max_length=2000)
    expected_tool: Literal["get_order", "none"] = "none"
    expected_tool_arguments: dict[str, str] = Field(default_factory=dict)
    fixture_reference: str | None = Field(default=None, max_length=200)
    should_abstain: bool = False
    retrieval_expectation: Literal["no_relevant_source_expected"] | None = None
    retrieval_expectation_reason: str | None = Field(default=None, max_length=1000)


class DimensionResult(BaseModel):
    score: int = Field(ge=1, le=5)
    explanation: str = Field(min_length=1, max_length=2000)
    evidence: str = Field(min_length=1, max_length=4000)


class JudgeResult(BaseModel):
    correctness: DimensionResult
    faithfulness: DimensionResult
    relevance: DimensionResult
    completeness: DimensionResult
    tool_accuracy: DimensionResult | None = None
    overall_weighted_score: float = Field(default=0.0, ge=0, le=5)
