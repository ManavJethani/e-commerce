import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from app.embeddings.token_estimator import DEFAULT_MODEL, estimate_jsonl

AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(AI_SERVICE_ROOT.parent / ".env")
load_dotenv(AI_SERVICE_ROOT / ".env", override=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate embedding token usage and cost.")
    parser.add_argument(
        "--input",
        type=Path,
        default=AI_SERVICE_ROOT / "datasets" / "processed" / "chunks.jsonl",
    )
    parser.add_argument("--model", default=os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_MODEL))
    parser.add_argument(
        "--price-per-million-tokens",
        type=float,
        default=float(os.getenv("EMBEDDING_PRICE_PER_1M_TOKENS", "0.02")),
    )
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--max-batch-tokens", type=int, default=80_000)
    args = parser.parse_args()

    report = estimate_jsonl(
        file_path=args.input,
        model=args.model,
        price_per_million_tokens=args.price_per_million_tokens,
        batch_size=args.batch_size,
        max_batch_tokens=args.max_batch_tokens,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
