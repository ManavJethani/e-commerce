import asyncio
from types import SimpleNamespace

import pytest

from app.mcp.mcp_client import MCPClient, MCPConnectionError, MCPToolError


class AsyncContext:
    def __init__(self, value):
        self.value = value
        self.closed = False

    async def __aenter__(self):
        return self.value

    async def __aexit__(self, *args):
        self.closed = True


class FakeSession:
    def __init__(self, tools, result=None):
        self.tools = tools
        self.result = result or {"content": [{"type": "text", "text": "{}"}]}
        self.initialized = False
        self.calls = []

    async def initialize(self):
        self.initialized = True

    async def list_tools(self):
        return SimpleNamespace(tools=self.tools)

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return self.result


def make_client(session):
    stdio_context = AsyncContext((object(), object()))
    session_context = AsyncContext(session)
    return MCPClient(
        "node",
        ["order-server.js"],
        server_parameters_factory=lambda **kwargs: kwargs,
        stdio_client_factory=lambda parameters: stdio_context,
        session_factory=lambda read, write: session_context,
    ), stdio_context, session_context


def test_client_initializes_and_discovers_tools():
    session = FakeSession([
        {"name": "get_order", "inputSchema": {"required": ["orderNumber"]}},
        {"name": "get_customer_orders", "inputSchema": {"required": ["customerId"]}},
    ])
    client, _, _ = make_client(session)
    tools = asyncio.run(client.connect())
    assert session.initialized is True
    assert set(tools) == {"get_order", "get_customer_orders"}


def test_client_calls_tool_and_normalizes_protocol_payload():
    session = FakeSession([{"name": "get_order", "inputSchema": {}}], {"structuredContent": {"orderNumber": "A1"}})
    client, _, _ = make_client(session)
    asyncio.run(client.connect())
    assert asyncio.run(client.call_tool("get_order", {"orderNumber": "A1"})) == {"structuredContent": {"orderNumber": "A1"}}
    assert session.calls == [("get_order", {"orderNumber": "A1"})]


def test_client_surfaces_tool_errors_separately():
    session = FakeSession([{"name": "get_order", "inputSchema": {}}], {"isError": True, "content": [{"type": "text", "text": "No order"}]})
    client, _, _ = make_client(session)
    asyncio.run(client.connect())
    with pytest.raises(MCPToolError, match="No order"):
        asyncio.run(client.call_tool("get_order", {}))


def test_client_handles_connection_failure_and_closes_resources():
    client = MCPClient("node", ["order-server.js"], server_parameters_factory=lambda **kwargs: kwargs, stdio_client_factory=lambda parameters: (_ for _ in ()).throw(RuntimeError("boom")), session_factory=lambda read, write: None)
    with pytest.raises(MCPConnectionError):
        asyncio.run(client.connect())

    session = FakeSession([])
    client, stdio_context, session_context = make_client(session)
    asyncio.run(client.connect())
    asyncio.run(client.close())
    assert stdio_context.closed is True
    assert session_context.closed is True
