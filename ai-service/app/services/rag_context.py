from dataclasses import dataclass
from html import escape
import re
from typing import Literal

from app.schemas.chat import ChatMessage

RetrievalStatus = Literal["success", "empty", "unavailable", "failed", "not_requested"]


@dataclass(frozen=True)
class RetrievalContext:
    query: str
    content: str
    status: RetrievalStatus


def build_retrieval_query(
    messages: list[ChatMessage],
    max_history_messages: int = 4,
    max_history_characters: int = 1200,
    max_latest_characters: int = 4000,
) -> str:
    """Use the latest user turn plus compact, recent conversational context."""
    latest_user_index = next(
        (index for index in range(len(messages) - 1, -1, -1) if messages[index].role == "user"),
        None,
    )
    if latest_user_index is None:
        return ""

    latest_user = messages[latest_user_index].content.strip()[:max_latest_characters]
    history = messages[max(0, latest_user_index - max_history_messages):latest_user_index]
    if not history:
        return latest_user

    history_text = "\n".join(
        f"{message.role.title()}: {message.content.strip()}" for message in history
    )[-max_history_characters:]
    return f"Recent conversation:\n{history_text}\n\nCurrent user question: {latest_user}"


def _sanitize_label(value: object, fallback: str) -> str:
    if not isinstance(value, str) or not value.strip():
        return fallback
    return re.sub(r"[\x00-\x1f\x7f]+", " ", value).strip()[:200]


def build_retrieval_context(results: list[dict], max_documents: int = 5, max_characters: int = 6000) -> str:
    """Build compact prompt context without leaking retrieval scores or internals."""
    sections: list[str] = []
    characters_used = 0
    for result in results[:max_documents]:
        document = result.get("document")
        if not isinstance(document, str) or not document.strip():
            continue
        metadata = result.get("metadata") or {}
        source_type = _sanitize_label(
            metadata.get("source_type") if isinstance(metadata, dict) else None,
            "knowledge",
        )
        document_id = _sanitize_label(result.get("id"), "document")
        header = f'<retrieved_document source="{escape(source_type, quote=True)}" id="{escape(document_id, quote=True)}">\n'
        footer = "\n</retrieved_document>"
        separator = "\n\n" if sections else ""
        available = max_characters - characters_used - len(separator) - len(header) - len(footer)
        if available <= 0:
            break
        content = escape(document.strip())[:available]
        section = header + content + footer
        sections.append(section)
        characters_used += len(separator) + len(section)
    return "\n\n".join(sections)
