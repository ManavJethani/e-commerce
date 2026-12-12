import asyncio
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import httpx
from openai import APITimeoutError, AuthenticationError, NotFoundError, RateLimitError
from pydantic import ValidationError

from app.evaluation.schemas import GoldenCase, JudgeResult, DimensionResult
from app.evaluation.retrieval_evaluator import precision_at_k, recall_at_k, reciprocal_rank, ndcg_at_k
from app.evaluation.llm_judge import weighted_judge_score
from app.evaluation.evaluation_runner import EvaluationRunner, aggregate_run, evaluation_error_details, load_golden_dataset, get_run
from app.evaluation.fixture_order_tool_service import FixtureOrderToolService
from app.schemas.chat import ChatMessage
from app.services.chat_service import ChatService


def test_golden_dataset_loads_and_validates_40_cases():
    cases = load_golden_dataset()
    assert len(cases) == 40
    assert len({case.id for case in cases}) == 40


def test_golden_case_rejects_invalid_category():
    with pytest.raises(ValidationError):
        GoldenCase.model_validate({
            "id": "bad",
            "category": "unknown",
            "input_message": "question",
            "reference_answer": "answer",
        })


def test_retrieval_metrics_rank_and_nograded_behavior():
    ranking = ["a", "b", "c", "d"]
    assert precision_at_k(ranking, {"b", "d"}, 4) == 0.5
    assert recall_at_k(ranking, {"b", "d"}, 4) == 1.0
    assert reciprocal_rank(ranking, {"b", "d"}, 4) == 0.5
    assert precision_at_k(ranking, set(), 4) is None
    assert ndcg_at_k(ranking, {"b": 3, "d": 1}, 4) > 0


def test_ndcg_prefers_graded_relevant_order():
    relevant = {"x": 3, "y": 1}
    assert ndcg_at_k(["x", "y"], relevant, 2) == 1.0
    assert ndcg_at_k(["y", "x"], relevant, 2) < 1.0


def test_judge_schema_and_weighted_score():
    def dimension(score):
        return DimensionResult(score=score, explanation="test", evidence="reference and evidence")

    result = JudgeResult(
        correctness=dimension(5),
        faithfulness=dimension(4),
        relevance=dimension(5),
        completeness=dimension(4),
        tool_accuracy=None,
        overall_weighted_score=0,
    )
    assert weighted_judge_score(result) == pytest.approx(4.5294, abs=0.001)


def test_mock_llm_judge_receives_evidence(monkeypatch):
    from app.evaluation.llm_judge import LLMJudge

    class FakeResponses:
        async def create(self, **kwargs):
            assert "complete expected tool workflow" in kwargs["instructions"]
            assert "correct use of the returned result" in kwargs["instructions"]
            payload = kwargs["input"][0]["content"]
            assert "reference_answer" in payload
            assert "retrieved_evidence" in payload
            return SimpleNamespace(output_text=json.dumps({
                "correctness": {"score": 5, "explanation": "Correct", "evidence": "Reference match"},
                "faithfulness": {"score": 5, "explanation": "Faithful", "evidence": "Evidence match"},
                "relevance": {"score": 5, "explanation": "Relevant", "evidence": "Question match"},
                "completeness": {"score": 5, "explanation": "Complete", "evidence": "All facts"},
                "tool_accuracy": None,
            }))

    judge = LLMJudge("unused", "test-model", client=SimpleNamespace(responses=FakeResponses()))
    result = asyncio.run(judge.evaluate("question", "reference", ["fact"], "answer", [{"id": "doc"}], [], "none", {}))
    assert result.correctness.score == 5
    assert result.tool_accuracy is None


def test_runner_persists_partial_failure_and_read_only_fixture():
    async def chat(messages, case=None, order_tool_service=None, tool_trace=None):
        if case.id == "fail":
            raise RuntimeError("test failure")
        result = await order_tool_service.get_order(case.expected_tool_arguments["orderNumber"])
        tool_trace.append({
            "tool": "get_order",
            "arguments": case.expected_tool_arguments,
            **result,
        })
        return "fixture answer"

    with tempfile.TemporaryDirectory() as directory:
        runner = EvaluationRunner(chat_callable=chat, run_dir=Path(directory))
        run_dir = runner.run_dir
        case = GoldenCase(
            id="fixture", category="order_lookup", input_message="What is the status?",
            reference_answer="PLACED", required_facts=["PLACED"], expected_sources=[],
            expected_tool="get_order", expected_tool_arguments={"orderNumber":"ORD-FIXTURE-PLACED"},
            fixture_reference="order:ORD-FIXTURE-PLACED",
        )

        async def execute():
            result = await runner.execute_case(case, judge_enabled=False)
            return result

        result = asyncio.run(execute())
        assert result["status"] == "completed"
        assert result["tool_trace"][0]["tool"] == "get_order"
        assert result["tool_trace"][0]["data"]["status"] == "PLACED"

        with pytest.raises(FileNotFoundError):
            load_golden_dataset("missing")


@pytest.mark.parametrize(
    ("error_factory", "expected"),
    [
        (
            lambda request: NotFoundError(
                "The model `missing-model` does not exist", response=httpx.Response(
                    404, request=request, headers={"x-request-id": "req_not_found"},
                ), body={"code": "model_not_found", "type": "invalid_request_error"},
            ),
            {"status_code": 404, "code": "model_not_found", "error_type": "invalid_request_error", "request_id": "req_not_found"},
        ),
        (
            lambda request: AuthenticationError(
                "Incorrect API key provided", response=httpx.Response(
                    401, request=request, headers={"x-request-id": "req_auth"},
                ), body={"code": "invalid_api_key", "type": "invalid_request_error"},
            ),
            {"status_code": 401, "code": "invalid_api_key", "error_type": "invalid_request_error", "request_id": "req_auth"},
        ),
        (
            lambda request: RateLimitError(
                "Rate limit reached", response=httpx.Response(
                    429, request=request, headers={"x-request-id": "req_rate"},
                ), body={"code": "rate_limit_exceeded", "type": "rate_limit_error"},
            ),
            {"status_code": 429, "code": "rate_limit_exceeded", "error_type": "rate_limit_error", "request_id": "req_rate"},
        ),
        (
            lambda request: APITimeoutError(request=request),
            {"status_code": None, "code": None, "error_type": None, "request_id": None},
        ),
    ],
    ids=["not-found", "authentication", "rate-limit", "timeout"],
)
def test_runner_persists_safe_structured_openai_error_details(error_factory, expected):
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    error = error_factory(request)

    async def chat(*args, **kwargs):
        raise error

    runner = EvaluationRunner(chat_callable=chat, model="gpt-6-luna")
    case = GoldenCase(
        id="api-failure", category="product_discovery", input_message="Question",
        reference_answer="Answer",
    )
    result = asyncio.run(runner.execute_case(case, judge_enabled=False))

    assert result["status"] == "failed"
    assert result["error"] == type(error).__name__
    assert result["error_details"] == {
        "type": type(error).__name__,
        "message": str(error),
        **expected,
        "model": "gpt-6-luna",
    }


def test_error_details_redact_credentials_from_exception_message():
    details = evaluation_error_details(
        RuntimeError("Authorization: Bearer sk-secret API_KEY=another-secret"),
        "gpt-6-luna",
    )

    assert details["message"] == "Authorization: Bearer [REDACTED] API_KEY=[REDACTED]"


def test_run_persistence_round_trip():
    with tempfile.TemporaryDirectory() as directory:
        async def chat(messages, case=None, **kwargs):
            return "answer"
        async def retrieve(query, top_k=5):
            return [{"id": "returns-chunk-0000", "document": "Returns within 10 days."}]

        runner = EvaluationRunner(chat_callable=chat, retrieval_callable=retrieve, run_dir=Path(directory))
        run = asyncio.run(runner.run(dataset_id="ecommerce_golden_v1", max_cases=2, retrieval_only=True))
        persisted = get_run(run["run_id"], Path(directory))
        assert persisted["run_id"] == run["run_id"]
        assert persisted["summary"]["total_cases"] == 2
        assert all(result["generation"] == "skipped" for result in run["results"])


def test_retrieval_only_never_calls_chat_or_judge():
    calls = {"chat": 0, "judge": 0}

    async def chat(*args, **kwargs):
        calls["chat"] += 1
        return "must not be generated"

    async def retrieve(query, top_k=5):
        return [{"id": "chunk-a"}]

    class Judge:
        async def evaluate(self, **kwargs):
            calls["judge"] += 1
            raise AssertionError("judge must not be called")

    with tempfile.TemporaryDirectory() as directory:
        runner = EvaluationRunner(chat_callable=chat, retrieval_callable=retrieve, judge=Judge(), run_dir=Path(directory))
        run = asyncio.run(runner.run(max_cases=1, retrieval_only=True, judge_enabled=True))

    assert calls == {"chat": 0, "judge": 0}
    assert run["results"][0]["actual_answer"] == ""
    assert run["results"][0]["judge"] is None
    assert run["results"][0]["generation"] == "skipped"


@pytest.mark.parametrize(
    ("order_number", "status"),
    [
        ("ORD-FIXTURE-PLACED", "PLACED"),
        ("ORD-FIXTURE-SHIPPED", "SHIPPED"),
        ("ORD-FIXTURE-DELIVERED", "DELIVERED"),
    ],
)
def test_fixture_order_service_returns_existing_runner_fixtures(order_number, status):
    async def chat(messages, case=None, **kwargs):
        return "unused"

    runner = EvaluationRunner(chat_callable=chat)
    service = FixtureOrderToolService(runner.fixture_orders)
    result = asyncio.run(service.get_order(order_number))

    assert result == {
        "ok": True,
        "data": {"orderNumber": order_number, "status": status},
        "error": None,
    }


def test_fixture_order_service_rejects_invalid_and_safely_handles_unknown():
    service = FixtureOrderToolService({})

    with pytest.raises(ValueError):
        asyncio.run(service.get_order("  "))
    assert asyncio.run(service.execute("cancel_order", {"orderNumber": "ORD-1"}))["error"] == "unknown_tool"
    assert asyncio.run(service.execute("get_order", {"wrong": "ORD-1"}))["error"] == "invalid_arguments"
    assert asyncio.run(service.get_order("ORD-UNKNOWN")) == {
        "ok": False,
        "data": None,
        "error": "No order found for ORD-UNKNOWN.",
    }


def test_fixture_result_reaches_llm_and_same_result_is_traced():
    class Responses:
        def __init__(self):
            self.calls = []

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                call = SimpleNamespace(
                    type="function_call",
                    call_id="fixture-call",
                    name="get_order",
                    arguments=json.dumps({"orderNumber": "ORD-FIXTURE-PLACED"}),
                )
                return SimpleNamespace(output=[call], output_text="")
            return SimpleNamespace(output=[], output_text="ORD-FIXTURE-PLACED is PLACED.")

    fixtures = {
        "ORD-FIXTURE-PLACED": {
            "orderNumber": "ORD-FIXTURE-PLACED",
            "status": "PLACED",
        }
    }
    responses = Responses()
    trace = []
    service = ChatService("unused", "test-model", client=SimpleNamespace(responses=responses))
    answer = asyncio.run(service.generate_response(
        [ChatMessage(role="user", content="Check ORD-FIXTURE-PLACED")],
        order_tool_service=FixtureOrderToolService(fixtures),
        tool_trace=trace,
    ))

    llm_tool_result = json.loads(responses.calls[1]["input"][-1]["output"])
    assert answer == "ORD-FIXTURE-PLACED is PLACED."
    assert llm_tool_result == {"ok": True, "data": fixtures["ORD-FIXTURE-PLACED"], "error": None}
    assert trace == [{
        "tool": "get_order",
        "call_id": "fixture-call",
        "arguments": {"orderNumber": "ORD-FIXTURE-PLACED"},
        "ok": True,
        "data": fixtures["ORD-FIXTURE-PLACED"],
    }]


def test_runner_judge_receives_actual_trace_and_final_answer():
    observed = {}

    class Judge:
        async def evaluate(self, **kwargs):
            observed.update(kwargs)
            return JudgeResult(
                correctness=DimensionResult(score=5, explanation="correct", evidence="answer"),
                faithfulness=DimensionResult(score=5, explanation="faithful", evidence="trace"),
                relevance=DimensionResult(score=5, explanation="relevant", evidence="answer"),
                completeness=DimensionResult(score=5, explanation="complete", evidence="answer"),
                tool_accuracy=DimensionResult(score=5, explanation="correct workflow", evidence="trace"),
            )

    async def chat(messages, case=None, order_tool_service=None, tool_trace=None):
        result = await order_tool_service.get_order("ORD-FIXTURE-PLACED")
        tool_trace.append({"tool": "get_order", "arguments": {"orderNumber": "ORD-FIXTURE-PLACED"}, **result})
        return "The order ORD-FIXTURE-PLACED is PLACED."

    runner = EvaluationRunner(chat_callable=chat, judge=Judge())
    case = GoldenCase(
        id="fixture-judge", category="order_lookup", input_message="Status?",
        reference_answer="The order is PLACED.", required_facts=["PLACED"],
        expected_tool="get_order", expected_tool_arguments={"orderNumber": "ORD-FIXTURE-PLACED"},
        fixture_reference="order:ORD-FIXTURE-PLACED",
    )
    result = asyncio.run(runner.execute_case(case, judge_enabled=True))

    assert observed["actual_answer"] == result["actual_answer"]
    assert observed["actual_tool_trace"] == result["tool_trace"]


def test_runner_does_not_create_synthetic_trace_without_tool_execution():
    async def chat(messages, case=None, **kwargs):
        return "No tool was called."

    runner = EvaluationRunner(chat_callable=chat)
    case = GoldenCase(
        id="no-tool", category="order_lookup", input_message="Status?",
        reference_answer="The order is PLACED.", required_facts=["PLACED"],
        expected_tool="get_order", expected_tool_arguments={"orderNumber": "ORD-FIXTURE-PLACED"},
        fixture_reference="order:ORD-FIXTURE-PLACED",
    )

    result = asyncio.run(runner.execute_case(case, judge_enabled=False))

    assert result["tool_trace"] == []


def _case(case_id: str, should_abstain: bool) -> GoldenCase:
    return GoldenCase(
        id=case_id,
        category="unanswerable" if should_abstain else "product_facts",
        input_message="Question",
        reference_answer="Answer",
        should_abstain=should_abstain,
    )


def test_aggregate_run_retrieval_only_excludes_abstention_accuracy_and_keeps_judge_na():
    run = {
        "retrieval_only": True,
        "summary": {"completed": 2, "failed": 0, "total_cases": 2},
        "results": [
            {"case_id": "a", "actual_answer": "", "judge": None},
            {"case_id": "b", "actual_answer": "", "judge": None},
        ],
    }
    aggregate = aggregate_run(run, [_case("a", True), _case("b", False)])

    assert aggregate["judge"]["correctness"]["average"] is None
    assert aggregate["judge"]["correctness"]["applicable"] == 0
    assert aggregate["abstention"] == {"accuracy": None, "applicable": 0}


def test_aggregate_run_skipped_generation_not_counted_as_incorrect_abstention():
    run = {
        "retrieval_only": True,
        "summary": {"completed": 1, "failed": 0, "total_cases": 1},
        "results": [
            {"case_id": "a", "generation": "skipped", "actual_answer": "", "judge": None},
        ],
    }
    aggregate = aggregate_run(run, [_case("a", True)])

    assert aggregate["judge"]["correctness"] == {"average": None, "applicable": 0}
    assert aggregate["abstention"] == {"accuracy": None, "applicable": 0}
    assert aggregate["sample_counts"]["completed"] == 1


def test_aggregate_run_blank_answers_are_never_scored_or_abstention_penalized():
    run = {
        "retrieval_only": False,
        "summary": {"completed": 2, "failed": 0, "total_cases": 2},
        "results": [
            {"case_id": "a", "actual_answer": "", "judge": None},
            {"case_id": "b", "actual_answer": "   ", "judge": None},
        ],
    }
    aggregate = aggregate_run(run, [_case("a", True), _case("b", False)])

    assert aggregate["judge"]["correctness"] == {"average": None, "applicable": 0}
    assert aggregate["abstention"] == {"accuracy": None, "applicable": 0}


def test_aggregate_run_judge_disabled_preserves_na_scores():
    run = {
        "retrieval_only": False,
        "summary": {"completed": 1, "failed": 0, "total_cases": 1},
        "results": [{"case_id": "a", "actual_answer": "Any text", "judge": None}],
    }
    aggregate = aggregate_run(run, [_case("a", False)])

    assert aggregate["judge"]["overall_weighted_score"] == {"average": None, "applicable": 0}
    assert aggregate["judge"]["tool_accuracy"] == {"average": None, "applicable": 0}


def test_aggregate_run_normal_answer_generation_abstention_remains_unchanged():
    run = {
        "retrieval_only": False,
        "summary": {"completed": 2, "failed": 0, "total_cases": 2},
        "results": [
            {"case_id": "a", "actual_answer": "This information is not available.", "judge": None},
            {"case_id": "b", "actual_answer": "This is a normal response.", "judge": None},
        ],
    }
    aggregate = aggregate_run(run, [_case("a", True), _case("b", False)])

    assert aggregate["abstention"] == {"accuracy": 1.0, "applicable": 1}
