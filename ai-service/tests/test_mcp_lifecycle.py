import asyncio

from fastapi import FastAPI

import app.main as main_module


def test_mcp_missing_required_tools_leaves_service_unavailable(monkeypatch):
    class FakeMCPClient:
        def __init__(self, *args):
            self.tools = {"get_order": {"inputSchema": {"required": ["orderNumber"]}}}
            self.closed = False

        async def connect(self):
            return self.tools

        async def close(self):
            self.closed = True

    monkeypatch.setattr(main_module, "MCPClient", FakeMCPClient)
    app = FastAPI()
    assert asyncio.run(main_module.initialize_mcp(app)) is None
    assert app.state.order_tool_service is None
    assert app.state.mcp_tools == []
