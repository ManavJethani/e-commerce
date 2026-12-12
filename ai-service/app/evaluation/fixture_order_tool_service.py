from typing import Any


class FixtureOrderToolService:
    """Evaluation-only order executor backed by an injected fixture mapping."""

    def __init__(self, fixtures: dict[str, dict[str, Any]]) -> None:
        self._fixtures = fixtures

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

        normalized = order_number.strip()
        result = self._fixtures.get(normalized)
        if result is None:
            return {
                "ok": False,
                "data": None,
                "error": f"No order found for {normalized}.",
            }
        return {"ok": True, "data": dict(result), "error": None}
