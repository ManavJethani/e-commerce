import asyncio
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from pydantic import ValidationError

from app.evaluation.schemas import GoldenCase
from app.evaluation.fixture_order_tool_service import FixtureOrderToolService


DATASET_DIR = Path(__file__).resolve().parents[2] / "evaluation" / "datasets"
RUN_DIR = Path(__file__).resolve().parents[2] / "evaluation" / "runs"
logger = logging.getLogger(__name__)

_SENSITIVE_VALUE_PATTERNS = (
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)([^\s,;]+)"),
    re.compile(r"(?i)(api[_-]?key\s*[:=]\s*)([^\s,;]+)"),
)


def _safe_message(error: Exception) -> str:
    """Keep provider diagnostics without retaining credentials from unusual error text."""
    message = str(error)
    for pattern in _SENSITIVE_VALUE_PATTERNS:
        message = pattern.sub(r"\1[REDACTED]", message)
    return message[:2000]


def evaluation_error_details(error: Exception, model: str | None) -> dict[str, object | None]:
    """Return JSON-safe diagnostics suitable for an evaluation artifact.

    OpenAI APIStatusError subclasses expose status, code, type, and request ID
    differently across SDK versions, so each is read defensively.
    """
    body = getattr(error, "body", None)
    body = body if isinstance(body, dict) else {}
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {}) if response is not None else {}

    return {
        "type": type(error).__name__,
        "message": _safe_message(error),
        "status_code": getattr(error, "status_code", None),
        "code": getattr(error, "code", None) or body.get("code"),
        "error_type": getattr(error, "type", None) or body.get("type"),
        "request_id": getattr(error, "request_id", None) or headers.get("x-request-id"),
        "model": model,
    }


def load_golden_dataset(dataset_id: str = "ecommerce_golden_v1") -> list[GoldenCase]:
    path = DATASET_DIR / f"{dataset_id}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Unknown dataset: {dataset_id}")

    cases = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                cases.append(GoldenCase.model_validate(raw))
            except (json.JSONDecodeError, ValidationError) as error:
                raise ValueError(f"Invalid dataset line {line_number}: {error}") from error
    return cases


class EvaluationRunner:
    def __init__(
        self,
        chat_callable: Callable[..., Awaitable[str]],
        retrieval_callable: Callable[..., Awaitable[list[dict]]] | None = None,
        order_tool_service: Any | None = None,
        judge: Any | None = None,
        run_dir: Path | None = None,
        fixture_orders: dict[str, dict] | None = None,
        model: str | None = None,
    ) -> None:
        self.chat_callable = chat_callable
        self.retrieval_callable = retrieval_callable
        self.order_tool_service = order_tool_service
        self.judge = judge
        self.run_dir = run_dir or RUN_DIR
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.fixture_orders = fixture_orders or {
            "SAMPLE-1795771477485-05": {"orderNumber": "SAMPLE-1795771477485-05", "status": "CANCELLED"},
            "ORD-FIXTURE-PLACED": {"orderNumber": "ORD-FIXTURE-PLACED", "status": "PLACED"},
            "ORD-FIXTURE-SHIPPED": {"orderNumber": "ORD-FIXTURE-SHIPPED", "status": "SHIPPED"},
            "ORD-FIXTURE-DELIVERED": {"orderNumber": "ORD-FIXTURE-DELIVERED", "status": "DELIVERED"},
        }
        self.model = model

    async def execute_case(self, case: GoldenCase, judge_enabled: bool) -> dict:
        tool_trace = []
        retrieved = []
        try:
            fixture_tools = FixtureOrderToolService(self.fixture_orders)
            actual_answer = await self.chat_callable(
                [{"role": "user", "content": case.input_message}],
                case=case,
                order_tool_service=fixture_tools,
                tool_trace=tool_trace,
            )

            if self.retrieval_callable is not None:
                retrieved = await self.retrieval_callable(case.input_message, top_k=5)

            judge_result = None
            if judge_enabled and self.judge is not None:
                judge_result = await self.judge.evaluate(
                    question=case.input_message,
                    reference_answer=case.reference_answer,
                    required_facts=case.required_facts,
                    actual_answer=actual_answer,
                    retrieved_evidence=retrieved,
                    actual_tool_trace=tool_trace,
                    expected_tool=case.expected_tool,
                    expected_tool_arguments=case.expected_tool_arguments,
                )
                judge_result = judge_result.model_dump()

            return {
                "case_id": case.id,
                "category": case.category,
                "status": "completed",
                "actual_answer": actual_answer,
                "retrieved_documents": [item.get("id") for item in retrieved if item.get("id")],
                "retrieved_evidence": retrieved,
                "tool_trace": tool_trace,
                "judge": judge_result,
            }
        except Exception as error:
            logger.exception("Evaluation case failed: case_id=%s", case.id)
            return {
                "case_id": case.id,
                "category": case.category,
                "status": "failed",
                "error": type(error).__name__,
                "error_details": evaluation_error_details(error, self.model),
                "actual_answer": "",
                "retrieved_documents": [],
                "retrieved_evidence": retrieved,
                "tool_trace": tool_trace,
                "judge": None,
            }

    async def run(
        self,
        dataset_id: str = "ecommerce_golden_v1",
        category: str | None = None,
        max_cases: int | None = None,
        judge_enabled: bool = False,
        retrieval_only: bool = False,
    ) -> dict:
        cases = load_golden_dataset(dataset_id)
        if category:
            cases = [case for case in cases if case.category == category]
        if max_cases is not None:
            cases = cases[: max(1, max_cases)]

        sem = asyncio.Semaphore(1)

        async def execute(case: GoldenCase):
            async with sem:
                if retrieval_only:
                    retrieved = await self.retrieval_callable(case.input_message, top_k=5) if self.retrieval_callable else []
                    return {"case_id": case.id, "category": case.category, "status": "completed", "generation": "skipped", "actual_answer": "", "retrieved_documents": [item.get("id") for item in retrieved if item.get("id")], "retrieved_evidence": retrieved, "tool_trace": [], "judge": None}
                return await self.execute_case(case, judge_enabled)

        results = await asyncio.gather(*(execute(case) for case in cases))
        completed = sum(result["status"] == "completed" for result in results)
        run = {
            "run_id": f"eval-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}",
            "dataset_id": dataset_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "category_filter": category,
            "judge_enabled": judge_enabled,
            "retrieval_only": retrieval_only,
            "requested_limit": max_cases,
            "results": list(results),
            "summary": {
                "total_cases": len(results),
                "completed": completed,
                "failed": len(results) - completed,
                "success_rate": completed / len(results) if results else 0.0,
            },
        }
        path = self.run_dir / f"{run['run_id']}.json"
        path.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        return run


def _has_answer(row: dict) -> bool:
    """True when the run row produced a non-blank generated answer.

    Retrieval-only rows persist ``generation="skipped"`` with an empty answer,
    and failed rows also carry a blank answer. Neither should be scored as an
    answer-quality sample nor counted as an incorrect abstention.
    """
    answer = row.get("actual_answer")
    return bool(answer is not None and str(answer).strip())


def aggregate_run(run: dict, golden_cases: list[GoldenCase] | None = None) -> dict:
    results = run.get("results", [])
    generated_rows = [
        row
        for row in results
        if row.get("generation") != "skipped" and _has_answer(row)
    ]
    judge_rows = [row["judge"] for row in generated_rows if row.get("judge")]

    def average_dimension(name: str):
        values = [row[name]["score"] for row in judge_rows if row.get(name)]
        applicable = len(values)
        return {"average": sum(values) / applicable if applicable else None, "applicable": applicable}

    judge_summary = {
        name: average_dimension(name)
        for name in ("correctness", "faithfulness", "relevance", "completeness")
    }

    tool_values = []
    overall_values = []
    for row in judge_rows:
        if row.get("tool_accuracy"):
            tool_values.append(row["tool_accuracy"]["score"])
        if row.get("overall_weighted_score") is not None:
            overall_values.append(row["overall_weighted_score"])

    judge_summary["tool_accuracy"] = {
        "average": sum(tool_values) / len(tool_values) if tool_values else None,
        "applicable": len(tool_values),
    }
    judge_summary["overall_weighted_score"] = {
        "average": sum(overall_values) / len(overall_values) if overall_values else None,
        "applicable": len(overall_values),
    }

    by_id = {case.id: case for case in (golden_cases or [])}
    abstention_rows = [
        row
        for row in generated_rows
        if by_id.get(row["case_id"]) and by_id[row["case_id"]].should_abstain
    ]
    abstention_correct = sum(
        "cannot" in (row.get("actual_answer") or "").lower()
        or "not available" in (row.get("actual_answer") or "").lower()
        for row in abstention_rows
    )
    abstention_applicable = len(abstention_rows)

    return {
        "judge": judge_summary,
        "abstention": {
            "accuracy": abstention_correct / abstention_applicable if abstention_applicable else None,
            "applicable": abstention_applicable,
        },
        "sample_counts": {
            "completed": run.get("summary", {}).get("completed", 0),
            "failed": run.get("summary", {}).get("failed", 0),
            "total": run.get("summary", {}).get("total_cases", len(results)),
        },
    }


def list_runs(run_dir: Path | None = None) -> list[dict]:
    directory = run_dir or RUN_DIR
    runs = []
    for path in sorted(directory.glob("*.json"), reverse=True):
        try:
            runs.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return runs


def get_run(run_id: str, run_dir: Path | None = None) -> dict | None:
    directory = run_dir or RUN_DIR
    path = directory / f"{run_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
