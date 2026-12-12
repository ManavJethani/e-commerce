from collections.abc import Callable
from typing import Any


class MCPConnectionError(RuntimeError):
    """The MCP process or session could not be established or used."""


class MCPToolError(RuntimeError):
    """The MCP server returned an error result for a tool call."""


class MCPClient:
    """Persistent stdio client for the existing local Node MCP server."""

    def __init__(
        self,
        command: str,
        args: list[str],
        env: dict[str, str] | None = None,
        server_parameters_factory: Callable[..., Any] | None = None,
        stdio_client_factory: Callable[..., Any] | None = None,
        session_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.command = command
        self.args = args
        self.env = env
        self._server_parameters_factory = server_parameters_factory
        self._stdio_client_factory = stdio_client_factory
        self._session_factory = session_factory
        self._stdio_context: Any = None
        self._session_context: Any = None
        self.session: Any = None
        self.tools: dict[str, dict[str, Any]] = {}

    def _load_sdk(self) -> None:
        if all((self._server_parameters_factory, self._stdio_client_factory, self._session_factory)):
            return
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError as error:
            raise MCPConnectionError("Official Python MCP SDK is not installed") from error
        self._server_parameters_factory = StdioServerParameters
        self._stdio_client_factory = stdio_client
        self._session_factory = ClientSession

    async def connect(self) -> dict[str, dict[str, Any]]:
        if self.session is not None:
            return self.tools
        self._load_sdk()
        try:
            parameters = self._server_parameters_factory(
                command=self.command,
                args=self.args,
                env=self.env,
            )
            self._stdio_context = self._stdio_client_factory(parameters)
            read_stream, write_stream = await self._stdio_context.__aenter__()
            self._session_context = self._session_factory(read_stream, write_stream)
            self.session = await self._session_context.__aenter__()
            await self.session.initialize()
            discovered = await self.session.list_tools()
            tool_list = getattr(discovered, "tools", None)
            if tool_list is None and isinstance(discovered, dict):
                tool_list = discovered.get("tools", [])
            self.tools = {
                tool.name if hasattr(tool, "name") else tool["name"]: self._tool_definition(tool)
                for tool in (tool_list or [])
            }
            return self.tools
        except Exception as error:
            await self.close()
            raise MCPConnectionError("Unable to connect to MCP server") from error

    @staticmethod
    def _tool_definition(tool: Any) -> dict[str, Any]:
        if hasattr(tool, "model_dump"):
            return tool.model_dump(mode="json")
        return dict(tool)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.session is None:
            raise MCPConnectionError("MCP client is not connected")
        if name not in self.tools:
            raise MCPToolError(f"MCP tool is unavailable: {name}")
        try:
            result = await self.session.call_tool(name, arguments)
        except Exception as error:
            raise MCPConnectionError("MCP tool call failed") from error
        payload = result.model_dump(mode="json") if hasattr(result, "model_dump") else dict(result)
        if payload.get("isError"):
            raise MCPToolError(self._result_text(payload) or f"MCP tool failed: {name}")
        return payload

    @staticmethod
    def _result_text(payload: dict[str, Any]) -> str:
        content = payload.get("content", [])
        return "\n".join(item.get("text", "") for item in content if isinstance(item, dict)).strip()

    async def close(self) -> None:
        try:
            if self._session_context is not None:
                await self._session_context.__aexit__(None, None, None)
        finally:
            self._session_context = None
            self.session = None
            self.tools = {}
            if self._stdio_context is not None:
                await self._stdio_context.__aexit__(None, None, None)
            self._stdio_context = None
