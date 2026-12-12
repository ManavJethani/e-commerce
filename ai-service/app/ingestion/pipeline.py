import json
from pathlib import Path

from pymongo.database import Database

from app.ingestion.chunkers.recursive_chunker import RecursiveChunker
from app.ingestion.loaders.json_loader import JSONLoader
from app.ingestion.loaders.markdown_loader import MarkdownLoader
from app.ingestion.product_ingestion import ProductIngestion
from app.ingestion.schemas.document import SourceDocument

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "datasets"
OUTPUT_DIR = DATASET_DIR / "processed"


class IngestionPipeline:
    def __init__(self, chunk_size: int = 2000, chunk_overlap: int = 200) -> None:
        self.markdown_loader = MarkdownLoader()
        self.json_loader = JSONLoader()
        self.chunker = RecursiveChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def load_knowledge_documents(self) -> list[SourceDocument]:
        documents = self.markdown_loader.load_directory(DATASET_DIR / "policies")
        for file_path in sorted((DATASET_DIR / "faqs").glob("*.json")):
            documents.extend(self.json_loader.load(file_path))
        return documents

    def run(self, database: Database) -> dict[str, int | str]:
        documents = self.load_knowledge_documents()
        documents.extend(ProductIngestion(database).load_products())
        chunks = [chunk for document in documents for chunk in self.chunker.chunk(document)]

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_file = OUTPUT_DIR / "chunks.jsonl"
        output_file.write_text(
            "".join(json.dumps(chunk.model_dump(mode="json"), ensure_ascii=False) + "\n" for chunk in chunks),
            encoding="utf-8",
        )
        return {
            "documents_processed": len(documents),
            "chunks_created": len(chunks),
            "output_file": str(output_file.relative_to(PROJECT_ROOT)),
        }
