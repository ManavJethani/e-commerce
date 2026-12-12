import json
from pathlib import Path

from app.ingestion.schemas.document import SourceDocument


class JSONLoader:
    def load(self, file_path: str | Path) -> list[SourceDocument]:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(path)

        data = json.loads(path.read_text(encoding="utf-8"))
        records = data if isinstance(data, list) else [data]
        documents = []
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(f"Invalid JSON record at index {index}")

            content = record.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"JSON record at index {index} requires non-empty content")

            metadata = record.get("metadata", {})
            if not isinstance(metadata, dict):
                raise ValueError(f"JSON record metadata at index {index} must be an object")

            documents.append(
                SourceDocument(
                    document_id=str(record.get("document_id", record.get("productId", f"{path.stem}-{index}"))),
                    content=content,
                    source=str(path),
                    source_type=record.get("source_type", "faq"),
                    metadata={
                        **metadata,
                        "file_name": path.name,
                        "file_extension": path.suffix,
                    },
                    version=record.get("version", 1),
                )
            )
        return documents
