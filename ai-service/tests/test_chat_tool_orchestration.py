import asyncio
import json
from types import SimpleNamespace

from app.mcp.mcp_client import MCPConnectionError
from app.schemas.chat import ChatMessage
from app.services.chat_service import ChatService, READ_ONLY_TOOLS


def function_call(call_id, name, arguments):
    return SimpleNamespace(type="function_call", call_id=call_id, name=name, arguments=json.dumps(arguments))


class SequencedResponses:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return next(self.responses)


class FakeOrderTools:
    def __init__(self, result=None, error=None):
        self.result = result or {"ok": True, "data": {"orderNumber": "ORD-1"}, "error": None}
        self.error = error
        self.calls = []

    async def get_order(self, order_number):
        self.calls.append(order_number)
        if self.error:
            raise self.error
        return self.result


def response(output=None, output_text=""):
    return SimpleNamespace(output=output or [], output_text=output_text)


def test_rag_only_question_registers_no_tool_execution():
    responses = SequencedResponses([response(output_text="Grounded answer")])
    service = ChatService("unused", "test-model", client=SimpleNamespace(responses=responses))

    answer = asyncio.run(service.generate_response(
        [ChatMessage(role="user", content="What is the return policy?")],
        retrieval_context="Returns accepted within 10 days.",
        retrieval_status="success",
    ))

    assert answer == "Grounded answer"
    assert responses.calls[0]["tools"] == []


def test_order_lookup_tool_is_selected_and_result_is_returned():
    call = function_call("call-1", "get_order", {"orderNumber": " ORD-1 "})
    responses = SequencedResponses([
        response(output=[call]),
        response(output_text="Order ORD-1 is placed."),
    ])
    tools = FakeOrderTools()
    service = ChatService("unused", "test-model", client=SimpleNamespace(responses=responses))

    answer = asyncio.run(service.generate_response(
        [ChatMessage(role="user", content="Where is order ORD-1?")],
        order_tool_service=tools,
    ))

    assert answer == "Order ORD-1 is placed."
    assert tools.calls == ["ORD-1"]
    assert responses.calls[0]["tools"] == READ_ONLY_TOOLS
    assert responses.calls[1]["input"][-1]["type"] == "function_call_output"


def test_live_executor_result_is_captured_without_substitution():
    call = function_call("live-call", "get_order", {"orderNumber": "ORD-LIVE"})
    responses = SequencedResponses([
        response(output=[call]),
        response(output_text="Order ORD-LIVE is processing."),
    ])
    live_result = {
        "ok": True,
        "data": {"orderNumber": "ORD-LIVE", "status": "PROCESSING"},
        "error": None,
    }
    tools = FakeOrderTools(result=live_result)
    trace = []
    service = ChatService("unused", "test-model", client=SimpleNamespace(responses=responses))

    asyncio.run(service.generate_response(
        [ChatMessage(role="user", content="Check ORD-LIVE")],
        order_tool_service=tools,
        tool_trace=trace,
    ))

    assert tools.calls == ["ORD-LIVE"]
    assert json.loads(responses.calls[1]["input"][-1]["output"]) == live_result
    assert trace[0]["data"] == live_result["data"]


def test_multiple_tool_calls_in_one_response_are_supported():
    calls = [
        function_call("call-1", "get_order", {"orderNumber": "ORD-1"}),
        function_call("call-2", "get_order", {"orderNumber": "ORD-2"}),
    ]
    responses = SequencedResponses([response(output=calls), response(output_text="Both results reviewed.")])
    tools = FakeOrderTools()
    service = ChatService("unused", "test-model", client=SimpleNamespace(responses=responses))

    answer = asyncio.run(service.generate_response(
        [ChatMessage(role="user", content="Check ORD-1 and ORD-2")],
        order_tool_service=tools,
    ))

    assert answer == "Both results reviewed."
    assert tools.calls == ["ORD-1", "ORD-2"]


def test_invalid_arguments_never_reach_mcp():
    call = function_call("call-1", "get_order", {"orderNumber": ""})
    responses = SequencedResponses([response(output=[call]), response(output_text="Invalid order number.")])
    tools = FakeOrderTools()
    service = ChatService("unused", "test-model", client=SimpleNamespace(responses=responses))

    asyncio.run(service.generate_response(
        [ChatMessage(role="user", content="Check my order")],
        order_tool_service=tools,
    ))

    assert tools.calls == []
    output = json.loads(responses.calls[1]["input"][-1]["output"])
    assert output["error"] == "invalid_arguments"


def test_invalid_arguments_and_execution_errors_are_traced_without_success_data():
    service = ChatService("unused", "test-model", client=SimpleNamespace(responses=object()))
    invalid_trace = []
    invalid = asyncio.run(service._execute_tool_call(
        "get_order", "bad-call", '{"wrong":"value"}', FakeOrderTools(), set(), invalid_trace,
    ))
    failure_trace = []
    failed = asyncio.run(service._execute_tool_call(
        "get_order", "failed-call", '{"orderNumber":"ORD-FAIL"}',
        FakeOrderTools(error=RuntimeError("database detail")), set(), failure_trace,
    ))

    assert invalid["error"] == "invalid_arguments"
    assert invalid_trace[0]["ok"] is False
    assert "data" not in invalid_trace[0]
    assert failed["error"] == "tool_execution_failed"
    assert failure_trace[0]["ok"] is False
    assert "data" not in failure_trace[0]


def test_unknown_and_duplicate_tools_are_blocked():
    tools = FakeOrderTools()
    executed = set()
    service = ChatService("unused", "test-model", client=SimpleNamespace(responses=object()))

    unknown_result = asyncio.run(service._execute_tool_call("cancel_order", "call-1", '{"orderNumber":"ORD-1"}', tools, executed))
    first_result = asyncio.run(service._execute_tool_call("get_order", "call-2", '{"orderNumber":"ORD-1"}', tools, executed))
    duplicate_result = asyncio.run(service._execute_tool_call("get_order", "call-3", '{"orderNumber":"ORD-1"}', tools, executed))

    assert unknown_result["error"] == "unknown_tool"
    assert first_result["ok"] is True
    assert duplicate_result["error"] == "duplicate_tool_call"


def test_sample_prefixed_order_lookup_passes_exact_number_to_mcp():
    call = function_call("call-1", "get_order", {"orderNumber": "SAMPLE-1795771477485-05"})
    responses = SequencedResponses([
        response(output=[call]),
        response(output_text="Order SAMPLE-1795771477485-05 is CANCELLED."),
    ])
    tools = FakeOrderTools(result={
        "ok": True,
        "data": {"orderNumber": "SAMPLE-1795771477485-05", "status": "CANCELLED"},
        "error": None,
    })
    service = ChatService("unused", "test-model", client=SimpleNamespace(responses=responses))

    answer = asyncio.run(service.generate_response(
        [ChatMessage(role="user", content="What is the status of order SAMPLE-1795771477485-05?")],
        order_tool_service=tools,
    ))

    assert answer == "Order SAMPLE-1795771477485-05 is CANCELLED."
    assert tools.calls == ["SAMPLE-1795771477485-05"]


def test_nonexistent_order_uses_explicit_mcp_not_found_result():
    result = asyncio.run(ChatService("unused", "test-model", client=SimpleNamespace(responses=object()))._execute_tool_call(
        "get_order",
        "call-1",
        '{"orderNumber":"ORD-NONE"}',
        FakeOrderTools(result={"ok": False, "data": None, "error": "No order found for ORD-NONE."}),
        set(),
    ))

    assert result["ok"] is False
    assert "No order found" in result["error"]


def test_mcp_unavailable_is_distinguished_from_missing_order():
    service = ChatService("unused", "test-model", client=SimpleNamespace(responses=object()))

    unavailable = asyncio.run(service._execute_tool_call(
        "get_order", "call-1", '{"orderNumber":"ORD-1"}',
        FakeOrderTools(error=MCPConnectionError("offline")), set(),
    ))
    missing = asyncio.run(service._execute_tool_call(
        "get_order", "call-2", '{"orderNumber":"ORD-X"}',
        FakeOrderTools(result={"ok": False, "data": None, "error": "No order found for ORD-X."}), set(),
    ))

    assert unavailable["error"] == "mcp_unavailable"
    assert missing["ok"] is False
    assert "No order found" in missing["error"]


def test_max_tool_rounds_returns_safe_limit_message(monkeypatch):
    monkeypatch.setenv("OPENAI_TOOL_MAX_ROUNDS", "2")
    call = function_call("call-1", "get_order", {"orderNumber": "ORD-1"})
    responses = SequencedResponses([response(output=[call]), response(output=[call])])
    tools = FakeOrderTools()
    service = ChatService("unused", "test-model", client=SimpleNamespace(responses=responses))

    answer = asyncio.run(service.generate_response(
        [ChatMessage(role="user", content="Check ORD-1")],
        order_tool_service=tools,
    ))

    assert "limit" in answer
    assert len(responses.calls) == 2
    assert tools.calls == ["ORD-1"]
