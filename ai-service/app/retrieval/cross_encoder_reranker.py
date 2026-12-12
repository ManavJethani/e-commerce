from typing import Any

import numpy as np


class CrossEncoderReranker:
    """Rerank retrieved documents using cross-encoder relevance logits."""

    MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L12-v2"

    def __init__(
        self,
        model: Any = None,
        model_name: str = MODEL_NAME,
        batch_size: int = 8,
        max_length: int = 384,
    ) -> None:
        if batch_size <= 0 or max_length <= 0:
            raise ValueError("batch_size and max_length must be positive")
        self.batch_size = batch_size
        self.max_length = max_length
        if model is not None:
            self.model = model
        else:
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder(model_name, device="cpu", max_length=max_length)

    def rerank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        """Return candidates ordered by cross-encoder relevance logits."""
        if not query or not query.strip() or top_k <= 0:
            return []

        usable_candidates = [
            candidate
            for candidate in candidates
            if isinstance(candidate.get("document"), str) and candidate["document"].strip()
        ]
        if not usable_candidates:
            return []

        pairs = [(query, candidate["document"]) for candidate in usable_candidates]
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        scores = np.asarray(scores).reshape(-1)
        if len(scores) != len(usable_candidates):
            raise ValueError("Cross-encoder returned an unexpected number of scores")
        if not np.isfinite(scores).all():
            raise ValueError("Cross-encoder produced non-finite relevance scores")

        scored = []
        for index, (candidate, score) in enumerate(zip(usable_candidates, scores)):
            scored.append({
                **candidate,
                "reranker_score": float(score),
                "reranker_rank": index + 1,
            })

        scored.sort(key=lambda item: item["reranker_score"], reverse=True)
        for rank, item in enumerate(scored, start=1):
            item["reranker_rank"] = rank
        return scored[:top_k]
