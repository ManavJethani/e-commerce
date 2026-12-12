import argparse
import asyncio
from pathlib import Path

from dotenv import load_dotenv

from app.embeddings.embedding_service import EmbeddingService
from app.vectorstore.chroma_client import ChromaClient
from app.vectorstore.indexing_service import IndexingService

AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(AI_SERVICE_ROOT.parent / ".env")
load_dotenv(AI_SERVICE_ROOT / ".env", override=False)


async def run_indexing(args: argparse.Namespace) -> dict[str, int]:
    chroma = ChromaClient()
    try:
        chroma.connect()
        service = IndexingService(
            chroma=chroma,
            embedder=EmbeddingService(batch_size=args.batch_size),
            batch_size=args.batch_size,
        )
        dataset = args.input or AI_SERVICE_ROOT / "datasets" / "processed" / "chunks.jsonl"
        return await service.index_file(dataset, limit=None if args.all else args.limit, dry_run=args.dry_run)
    finally:
        chroma.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Index knowledge chunks in ChromaDB.")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--all", action="store_true", help="Index all chunks instead of the default limited run.")
    parser.add_argument("--dry-run", action="store_true", help="Plan changes without embedding or writing records.")
    args = parser.parse_args()
    print(asyncio.run(run_indexing(args)))


if __name__ == "__main__":
    main()
