import json
from typing import Any

from app.mcp.mcp_client import MCPConnectionError, MCPToolError


class MissingOrderToolsError(RuntimeError):
    """The MCP server does not expose the required read-only order tools."""


class OrderToolService:
    REQUIRED_TOOLS = {"get_order", "get_customer_orders"}

    def __init__(self, client: Any) -> None:
        self.client = client
        missing = self.REQUIRED_TOOLS - set(client.tools)
        if missing:
            raise MissingOrderToolsError(f"Missing required MCP tools: {', '.join(sorted(missing))}")

    def _required_argument_name(self, tool_name: str) -> str:
        schema = self.client.tools[tool_name].get("inputSchema", {})
        required = schema.get("required", [])
        if len(required) != 1:
            raise MissingOrderToolsError(f"Cannot determine required argument for {tool_name}")
        return required[0]

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool_name != "get_order":
            return {"ok": False, "data": None, "error": "unknown_tool"}
        if not isinstance(arguments, dict) or set(arguments) != {"orderNumber"}:
            return {"ok": False, "data": None, "error": "invalid_arguments"}
        try:
            return await self.get_order(arguments["orderNumber"])
        except ValueError as error:
            return {"ok": False, "data": None, "error": str(error)}

    async def get_order(self, order_number: str) -> dict[str, Any]:
        if not isinstance(order_number, str) or not order_number.strip():
            raise ValueError("order_number is required")
        argument_name = self._required_argument_name("get_order")
        return await self._invoke("get_order", {argument_name: order_number.strip()})

    async def get_customer_orders(self, customer_id: str) -> dict[str, Any]:
        if not isinstance(customer_id, str) or not customer_id.strip():
            raise ValueError("customer_id is required")
        argument_name = self._required_argument_name("get_customer_orders")
        return await self._invoke("get_customer_orders", {argument_name: customer_id.strip()})

    async def _invoke(self, tool_name: str, arguments: dict[str, str]) -> dict[str, Any]:
        try:
            result = await self.client.call_tool(tool_name, arguments)
        except MCPConnectionError:
            raise
        except MCPToolError as error:
            return {"ok": False, "data": None, "error": str(error)}
        return {"ok": True, "data": self._normalize_result(result), "error": None}

    @staticmethod
    def _normalize_result(result: dict[str, Any]) -> Any:
        if result.get("structuredContent") is not None:
            return result["structuredContent"]
        text = "\n".join(
            item.get("text", "") for item in result.get("content", []) if isinstance(item, dict)
        ).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"message": text}
