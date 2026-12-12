import json

from app.embeddings.token_estimator import count_tokens, estimate_jsonl


def test_count_tokens():
    assert count_tokens("Wireless Bluetooth headphones") > 0


def test_estimates_documents_and_batches(tmp_path):
    dataset = tmp_path / "chunks.jsonl"
    records = [
        {"chunk_id": "chunk-1", "content": "Return policy information."},
        {"chunk_id": "chunk-2", "content": "Shipping policy information."},
        {"chunk_id": "chunk-3", "content": "Product warranty information."},
    ]
    dataset.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")

    result = estimate_jsonl(file_path=dataset, batch_size=2, max_batch_tokens=80_000)

    assert result["total_documents"] == 3
    assert result["total_tokens"] > 0
    assert result["planned_batches"] == 2
