
import asyncio
import hashlib
import os
import random
from typing import AsyncIterator, Sequence

import tiktoken
from openai import (
    AsyncOpenAI,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)


class EmbeddingService:
    def __init__(
        self,
        model: str | None = None,
        batch_size: int = 100,
        max_batch_tokens: int = 80_000,
        max_retries: int = 5,
        client: AsyncOpenAI | None = None,
    ):
        self.model = model or os.getenv(
            "OPENAI_EMBEDDING_MODEL",
            "text-embedding-3-small",
        )

        self.batch_size = batch_size
        self.max_batch_tokens = max_batch_tokens
        self.max_retries = max_retries

        self.client = client or AsyncOpenAI(
            max_retries=0,
            timeout=60.0,
        )

        try:
            self.encoder = tiktoken.encoding_for_model(self.model)
        except KeyError:
            self.encoder = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        return len(
            self.encoder.encode(text, disallowed_special=())
        )

    @staticmethod
    def content_hash(text: str) -> str:
        return hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

    def build_batches(
        self,
        texts: Sequence[str],
    ):
        batch = []
        batch_tokens = 0
        batch_start = 0

        for index, text in enumerate(texts):
            if not text or not text.strip():
                raise ValueError(
                    f"Empty embedding input at index {index}"
                )

            tokens = self.count_tokens(text)

            if tokens > 8192:
                raise ValueError(
                    f"Input {index} exceeds 8192 tokens: {tokens}"
                )

            should_flush = batch and (
                len(batch) >= self.batch_size
                or batch_tokens + tokens > self.max_batch_tokens
            )

            if should_flush:
                yield batch_start, batch
                batch = []
                batch_tokens = 0
                batch_start = index

            if not batch:
                batch_start = index

            batch.append(text)
            batch_tokens += tokens

        if batch:
            yield batch_start, batch

    async def _request_embeddings(
        self,
        batch: list[str],
    ) -> list[list[float]]:

        for attempt in range(self.max_retries + 1):
            try:
                response = await self.client.embeddings.create(
                    model=self.model,
                    input=batch,
                )

                if len(response.data) != len(batch):
                    raise RuntimeError(
                        f"Expected {len(batch)} embeddings, "
                        f"received {len(response.data)}"
                    )

                ordered = [None] * len(batch)

                for item in response.data:
                    if not 0 <= item.index < len(batch):
                        raise RuntimeError(
                            f"Invalid embedding index: {item.index}"
                        )

                    if ordered[item.index] is not None:
                        raise RuntimeError(
                            f"Duplicate embedding index: {item.index}"
                        )

                    ordered[item.index] = item.embedding

                if any(vector is None for vector in ordered):
                    raise RuntimeError(
                        "Embedding response contains missing indexes"
                    )

                return ordered

            except (
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
                InternalServerError,
            ):
                if attempt >= self.max_retries:
                    raise

                delay = min(
                    (2 ** attempt) + random.random(),
                    30,
                )
                await asyncio.sleep(delay)

            except APIStatusError as error:
                if error.status_code != 429 and error.status_code < 500:
                    raise

                if attempt >= self.max_retries:
                    raise

                delay = min(
                    (2 ** attempt) + random.random(),
                    30,
                )
                await asyncio.sleep(delay)

        raise RuntimeError("Embedding retries exhausted")

    async def embed_batches(
        self,
        texts: Sequence[str],
    ) -> AsyncIterator[tuple[int, list[list[float]]]]:

        for start_index, batch in self.build_batches(texts):
            vectors = await self._request_embeddings(batch)
            yield start_index, vectors

    async def embed_texts(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:

        results = [None] * len(texts)

        async for start_index, vectors in self.embed_batches(texts):
            for offset, vector in enumerate(vectors):
                results[start_index + offset] = vector

        return results
