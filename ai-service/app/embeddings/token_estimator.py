import json
from pathlib import Path
from typing import Any

import tiktoken

DEFAULT_MODEL = "text-embedding-3-small"
MAX_INPUT_TOKENS = 8192


def get_encoder(model: str = DEFAULT_MODEL):
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str, model: str = DEFAULT_MODEL) -> int:
    return len(get_encoder(model).encode(text, disallowed_special=()))


def estimate_jsonl(
    file_path: Path,
    model: str = DEFAULT_MODEL,
    price_per_million_tokens: float = 0.02,
    batch_size: int = 100,
    max_batch_tokens: int = 80_000,
) -> dict[str, Any]:
    """Estimate embedding work from JSONL chunks without making API calls."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {file_path}")
    if price_per_million_tokens < 0:
        raise ValueError("price_per_million_tokens must be non-negative")
    if batch_size <= 0 or max_batch_tokens <= 0:
        raise ValueError("batch_size and max_batch_tokens must be positive")

    total_documents = 0
    total_tokens = 0
    max_tokens = 0
    oversized_chunks: list[dict[str, Any]] = []
    planned_batches = 0
    current_batch_count = 0
    current_batch_tokens = 0

    for line_number, line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON on line {line_number}") from error
        content = record.get("content") if isinstance(record, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"JSONL record on line {line_number} requires non-empty content")

        token_count = count_tokens(content, model)
        total_documents += 1
        total_tokens += token_count
        max_tokens = max(max_tokens, token_count)

        if token_count > MAX_INPUT_TOKENS:
            oversized_chunks.append({
                "chunk_id": record.get("chunk_id", f"line-{line_number}"),
                "tokens": token_count,
            })
            continue

        if current_batch_count and (
            current_batch_count >= batch_size
            or current_batch_tokens + token_count > max_batch_tokens
        ):
            planned_batches += 1
            current_batch_count = 0
            current_batch_tokens = 0

        current_batch_count += 1
        current_batch_tokens += token_count

    if current_batch_count:
        planned_batches += 1

    return {
        "model": model,
        "total_documents": total_documents,
        "total_tokens": total_tokens,
        "average_tokens": total_tokens / total_documents if total_documents else 0,
        "max_tokens": max_tokens,
        "estimated_cost_usd": total_tokens / 1_000_000 * price_per_million_tokens,
        "planned_batches": planned_batches,
        "oversized_chunks": oversized_chunks,
    }
