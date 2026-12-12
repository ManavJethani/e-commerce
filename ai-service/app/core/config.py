import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")


class Settings:
    mongodb_uri: str = os.getenv("MONGODB_URI", "mongodb://127.0.0.1:27017")
    mongodb_database: str = os.getenv("MONGODB_DATABASE", "mcp-practice")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-6-luna")
    mcp_order_command: str = os.getenv("MCP_ORDER_COMMAND", "node")
    mcp_order_server_path: str = os.getenv(
        "MCP_ORDER_SERVER_PATH",
        str(PROJECT_ROOT / "server" / "mcp-server" / "order-server" / "index.js"),
    )


settings = Settings()
