import json
import logging
from typing import Any

from openai import AsyncOpenAI, OpenAIError

from app.evaluation.schemas import JudgeResult

logger = logging.getLogger(__name__)

WEIGHTS = {
    "correctness": 0.30,
    "faithfulness": 0.25,
    "relevance": 0.15,
    "completeness": 0.15,
    "tool_accuracy": 0.15,
}


class LLMJudge:
    def __init__(self, api_key: str, model: str, client: Any | None = None) -> None:
        self.model = model
        self.client = client or AsyncOpenAI(api_key=api_key)

    async def evaluate(
        self,
        question: str,
        reference_answer: str,
        required_facts: list[str],
        actual_answer: str,
        retrieved_evidence: list[dict],
        actual_tool_trace: list[dict],
        expected_tool: str,
        expected_tool_arguments: dict,
    ) -> JudgeResult:
        instructions = (
            "You are an independent evaluation judge for an e-commerce assistant. "
            "Score from 1 to 5. Evidence and the reference are required context. "
            "Do not confuse plausible wording with factual correctness. "
            "Tool accuracy assesses the complete expected tool workflow: correct tool selection, "
            "correct arguments, successful execution, and correct use of the returned result in the final answer. "
            "Apply the same standard to materially identical tool behavior. "
            "If tool accuracy is not applicable, set it to null. Return strict JSON only."
        )
        payload = {
            "question": question,
            "reference_answer": reference_answer,
            "required_facts": required_facts,
            "actual_answer": actual_answer,
            "retrieved_evidence": retrieved_evidence,
            "actual_tool_trace": actual_tool_trace,
            "expected_tool": expected_tool,
            "expected_tool_arguments": expected_tool_arguments,
        }
        try:
            response = await self.client.responses.create(
                model=self.model,
                instructions=instructions,
                input=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                text={"format": {
                    "type": "json_schema",
                    "name": "judge_result",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["correctness", "faithfulness", "relevance", "completeness", "tool_accuracy"],
                        "properties": {
                            "correctness": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["score", "explanation", "evidence"],
                                "properties": {
                                    "score": {"type": "integer", "minimum": 1, "maximum": 5},
                                    "explanation": {"type": "string"},
                                    "evidence": {"type": "string"},
                                },
                            },
                            "faithfulness": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["score", "explanation", "evidence"],
                                "properties": {
                                    "score": {"type": "integer", "minimum": 1, "maximum": 5},
                                    "explanation": {"type": "string"},
                                    "evidence": {"type": "string"},
                                },
                            },
                            "relevance": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["score", "explanation", "evidence"],
                                "properties": {
                                    "score": {"type": "integer", "minimum": 1, "maximum": 5},
                                    "explanation": {"type": "string"},
                                    "evidence": {"type": "string"},
                                },
                            },
                            "completeness": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["score", "explanation", "evidence"],
                                "properties": {
                                    "score": {"type": "integer", "minimum": 1, "maximum": 5},
                                    "explanation": {"type": "string"},
                                    "evidence": {"type": "string"},
                                },
                            },
                            "tool_accuracy": {
                                "anyOf": [
                                    {"type": "null"},
                                    {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "required": ["score", "explanation", "evidence"],
                                        "properties": {
                                            "score": {"type": "integer", "minimum": 1, "maximum": 5},
                                            "explanation": {"type": "string"},
                                            "evidence": {"type": "string"},
                                        },
                                    },
                                ]
                            },
                        },
                    },
                }},
            )
            raw = getattr(response, "output_text", "")
            parsed = json.loads(raw)
            if parsed.get("tool_accuracy") is None:
                parsed["tool_accuracy"] = None
            result = JudgeResult.model_validate(parsed)
            result.overall_weighted_score = weighted_judge_score(result)
            return result
        except (OpenAIError, json.JSONDecodeError, ValueError) as error:
            logger.exception("LLM judge evaluation failed")
            raise RuntimeError("LLM judge evaluation failed") from error


def weighted_judge_score(result: JudgeResult) -> float:
    dimensions = {
        "correctness": result.correctness.score,
        "faithfulness": result.faithfulness.score,
        "relevance": result.relevance.score,
        "completeness": result.completeness.score,
    }
    if result.tool_accuracy is not None:
        dimensions["tool_accuracy"] = result.tool_accuracy.score

    total_weight = sum(WEIGHTS[name] for name in dimensions)
    weighted = sum(dimensions[name] * WEIGHTS[name] for name in dimensions)
    return round(weighted / total_weight, 4)
