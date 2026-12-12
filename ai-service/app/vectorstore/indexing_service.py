import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from app.embeddings.embedding_service import EmbeddingService
from app.vectorstore.chroma_client import ChromaClient


class IndexingService:
    def __init__(self, chroma: ChromaClient, embedder: EmbeddingService, batch_size: int = 100):
        if batch_size <= 0 or batch_size > 100:
            raise ValueError("batch_size must be between 1 and 100")
        self.chroma = chroma
        self.embedder = embedder
        self.batch_size = batch_size

    @staticmethod
    def normalize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
        normalized = {}
        for key, value in metadata.items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                normalized[str(key)] = value
            else:
                normalized[str(key)] = json.dumps(
                    value, ensure_ascii=False, sort_keys=True, default=str
                )
        return normalized

    def read_batches(self, file_path: Path, limit: int | None = None) -> Iterator[list[dict[str, Any]]]:
        if not file_path.is_file():
            raise FileNotFoundError(f"Dataset not found: {file_path}")
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")

        batch: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        processed = 0
        with file_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON on line {line_number}") from error
                if not isinstance(record, dict):
                    raise ValueError(f"JSONL record on line {line_number} must be an object")

                chunk_id = record.get("chunk_id")
                content = record.get("content")
                if not isinstance(chunk_id, str) or not chunk_id:
                    raise ValueError(f"JSONL record on line {line_number} requires chunk_id")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(f"JSONL record on line {line_number} requires non-empty content")
                if chunk_id in seen_ids:
                    raise ValueError(f"Duplicate chunk_id in input: {chunk_id}")
                seen_ids.add(chunk_id)

                if limit is not None and processed >= limit:
                    break
                batch.append(record)
                processed += 1
                if len(batch) == self.batch_size:
                    yield batch
                    batch = []
        if batch:
            yield batch

    def _metadata_for(self, record: dict[str, Any], content_hash: str) -> dict[str, str | int | float | bool]:
        metadata = record.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError(f"Chunk {record['chunk_id']} metadata must be an object")
        base_metadata = {
            "document_id": record.get("document_id"),
            "source": record.get("source"),
            "source_type": record.get("source_type"),
            "chunk_index": record.get("chunk_index"),
            "version": record.get("version", 1),
            **metadata,
            "content_hash": content_hash,
        }
        return self.normalize_metadata(base_metadata)

    async def index_file(self, file_path: Path, limit: int | None = None, dry_run: bool = False) -> dict[str, int]:
        collection = self.chroma.get_collection()
        report = {
            "processed": 0,
            "inserted": 0,
            "updated": 0,
            "skipped": 0,
            "planned_inserts": 0,
            "planned_updates": 0,
        }

        for batch in self.read_batches(file_path, limit=limit):
            ids = [record["chunk_id"] for record in batch]
            existing = collection.get(ids=ids, include=["metadatas"])
            existing_hashes = {
                chunk_id: metadata.get("content_hash")
                for chunk_id, metadata in zip(existing.get("ids", []), existing.get("metadatas", []))
                if metadata
            }

            to_index: list[dict[str, Any]] = []
            changed_ids: set[str] = set()
            for record in batch:
                content_hash = self.embedder.content_hash(record["content"])
                record["_content_hash"] = content_hash
                report["processed"] += 1
                previous_hash = existing_hashes.get(record["chunk_id"])
                if previous_hash == content_hash:
                    report["skipped"] += 1
                    continue
                if previous_hash is None:
                    report["planned_inserts"] += 1
                else:
                    report["planned_updates"] += 1
                    changed_ids.add(record["chunk_id"])
                to_index.append(record)

            if dry_run or not to_index:
                continue

            vectors = await self.embedder.embed_texts([record["content"] for record in to_index])
            collection.upsert(
                ids=[record["chunk_id"] for record in to_index],
                embeddings=vectors,
                documents=[record["content"] for record in to_index],
                metadatas=[self._metadata_for(record, record["_content_hash"]) for record in to_index],
            )
            report["updated"] += sum(record["chunk_id"] in changed_ids for record in to_index)
            report["inserted"] += sum(record["chunk_id"] not in changed_ids for record in to_index)

        return report
