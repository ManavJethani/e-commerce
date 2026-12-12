import asyncio

import pytest

from app.mcp.mcp_client import MCPConnectionError, MCPToolError
from app.services.order_tool_service import MissingOrderToolsError, OrderToolService


class FakeClient:
    def __init__(self, tools, result=None, error=None):
        self.tools = tools
        self.result = result or {"structuredContent": {"orderNumber": "ORD-1"}}
        self.error = error
        self.calls = []

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if self.error:
            raise self.error
        return self.result


def tools():
    return {
        "get_order": {"inputSchema": {"required": ["orderNumber"]}},
        "get_customer_orders": {"inputSchema": {"required": ["customerId"]}},
    }


def test_order_service_invokes_discovered_argument_schemas():
    client = FakeClient(tools())
    service = OrderToolService(client)
    assert asyncio.run(service.get_order(" ORD-1 ")) == {"ok": True, "data": {"orderNumber": "ORD-1"}, "error": None}
    assert asyncio.run(service.get_customer_orders(" customer-1 "))["ok"] is True
    assert client.calls == [("get_order", {"orderNumber": "ORD-1"}), ("get_customer_orders", {"customerId": "customer-1"})]


def test_order_service_rejects_missing_tools_and_invalid_arguments():
    with pytest.raises(MissingOrderToolsError):
        OrderToolService(FakeClient({"get_order": {"inputSchema": {"required": ["orderNumber"]}}}))
    service = OrderToolService(FakeClient(tools()))
    with pytest.raises(ValueError):
        asyncio.run(service.get_order(""))
    assert asyncio.run(service.execute("cancel_order", {"orderNumber": "ORD-1"}))["error"] == "unknown_tool"
    assert asyncio.run(service.execute("get_order", {"wrong": "ORD-1"}))["error"] == "invalid_arguments"
    with pytest.raises(ValueError):
        asyncio.run(service.get_customer_orders(""))


def test_order_service_separates_tool_and_connection_errors():
    tool_service = OrderToolService(FakeClient(tools(), error=MCPToolError("No order")))
    assert asyncio.run(tool_service.get_order("ORD-1")) == {"ok": False, "data": None, "error": "No order"}
    connection_service = OrderToolService(FakeClient(tools(), error=MCPConnectionError("offline")))
    with pytest.raises(MCPConnectionError):
        asyncio.run(connection_service.get_order("ORD-1"))
