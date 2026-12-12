from pathlib import Path

from app.ingestion.schemas.document import SourceDocument


class MarkdownLoader:
    def load(self, file_path: str | Path) -> SourceDocument:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(path)

        content = path.read_text(encoding="utf-8").strip()
        if not content:
            raise ValueError(f"Empty Markdown document: {path}")

        return SourceDocument(
            document_id=path.stem,
            content=content,
            source=str(path),
            source_type="policy",
            metadata={"file_name": path.name, "file_extension": path.suffix},
        )

    def load_directory(self, directory: str | Path) -> list[SourceDocument]:
        path = Path(directory)
        if not path.is_dir():
            raise FileNotFoundError(path)
        return [self.load(file_path) for file_path in sorted(path.glob("*.md"))]
