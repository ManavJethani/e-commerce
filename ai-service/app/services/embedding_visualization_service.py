import asyncio
import hashlib
import random
from collections import OrderedDict
from typing import Any

import numpy as np
import plotly.graph_objects as go
from sklearn.manifold import TSNE


SUPPORTED_COLOR_FIELDS = {"source_type", "category", "brand"}
MAX_SAMPLE_SIZE = 5000
MAX_CACHE_ENTRIES = 8


class EmbeddingVisualizationService:
    def __init__(self, collection: Any) -> None:
        self.collection = collection
        self._cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()

    def _cache_get(self, key: tuple[Any, ...]) -> dict[str, Any] | None:
        value = self._cache.pop(key, None)
        if value is not None:
            self._cache[key] = value
        return value

    def _cache_put(self, key: tuple[Any, ...], value: dict[str, Any]) -> None:
        self._cache[key] = value
        while len(self._cache) > MAX_CACHE_ENTRIES:
            self._cache.popitem(last=False)

    def _collection_version(self) -> str:
        count = int(self.collection.count())
        probe = self.collection.get(limit=1, include=["metadatas"])
        ids = probe.get("ids") or []
        first_id = ids[0] if ids else ""
        raw = f"{count}:{first_id}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def validate_parameters(self, sample_size: int, perplexity: int, random_state: int, color_by: str) -> None:
        if color_by not in SUPPORTED_COLOR_FIELDS:
            raise ValueError("Unsupported color_by field.")
        if not 100 <= sample_size <= MAX_SAMPLE_SIZE:
            raise ValueError(f"sample_size must be between 100 and {MAX_SAMPLE_SIZE}.")
        if not 5 <= perplexity <= 500:
            raise ValueError("perplexity must be between 5 and 500.")
        if not 0 <= random_state <= 1000000:
            raise ValueError("random_state must be between 0 and 1000000.")

    @staticmethod
    def _safe_preview(document: str | None) -> str:
        text = " ".join((document or "").split())
        return text[:180] + ("..." if len(text) > 180 else "")

    @staticmethod
    def _wrap_hover_text(text: str, width: int = 42) -> str:
        import textwrap
        return "<br>".join(textwrap.wrap(text, width=width, break_long_words=True, break_on_hyphens=False))

    @staticmethod
    def _title(metadata: dict[str, Any], document: str | None) -> str:
        for key in ("title", "name"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        if isinstance(document, str):
            first_line = document.strip().splitlines()[0][:120] if document.strip() else ""
            if first_line:
                return first_line
        return "Untitled document"

    def _retrieve_and_sample(self, sample_size: int, random_state: int) -> tuple[list[str], list[str], list[dict[str, Any]], np.ndarray]:
        total = int(self.collection.count())
        if total < 2:
            raise ValueError("At least two indexed documents are required.")

        ids = self.collection.get(include=[]).get("ids") or []
        if not ids:
            raise ValueError("No document IDs are available in the collection.")

        actual_sample_size = min(sample_size, total, len(ids))
        rng = random.Random(random_state)
        sampled_ids = sorted(rng.sample(list(ids), actual_sample_size))

        data = self.collection.get(ids=sampled_ids, include=["documents", "metadatas", "embeddings"])
        result_ids = data.get("ids") or []
        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []
        embeddings = data.get("embeddings")

        if embeddings is None:
            raise ValueError("Chroma returned no embeddings.")
        embeddings_array = np.asarray(embeddings, dtype=np.float64)
        if embeddings_array.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional array.")
        if embeddings_array.shape[0] != len(result_ids):
            raise ValueError("Embedding count does not match document ID count.")
        if embeddings_array.shape[0] < 2:
            raise ValueError("At least two embeddings are required.")
        if embeddings_array.shape[1] < 2:
            raise ValueError("Embeddings must contain at least two dimensions.")
        if not np.isfinite(embeddings_array).all():
            raise ValueError("Embeddings contain missing or non-finite values.")

        clean_documents = list(documents) if len(documents) == len(result_ids) else [""] * len(result_ids)
        clean_metadata = list(metadatas) if len(metadatas) == len(result_ids) else [{}] * len(result_ids)
        clean_metadata = [metadata if isinstance(metadata, dict) else {} for metadata in clean_metadata]
        return result_ids, clean_documents, clean_metadata, embeddings_array

    def _project(self, embeddings: np.ndarray, perplexity: int, random_state: int) -> np.ndarray:
        effective_perplexity = min(perplexity, max(5, embeddings.shape[0] - 1))
        effective_perplexity = min(effective_perplexity, embeddings.shape[0] - 1)
        if effective_perplexity >= embeddings.shape[0]:
            raise ValueError("perplexity must be smaller than the number of sampled documents.")

        tsne = TSNE(
            n_components=2,
            perplexity=effective_perplexity,
            init="pca",
            learning_rate="auto",
            max_iter=1000,
            metric="cosine",
            random_state=random_state,
        )
        return tsne.fit_transform(embeddings)

    def _build_figure(self, ids: list[str], documents: list[str], metadata: list[dict[str, Any]], projected: np.ndarray, color_by: str) -> dict[str, Any]:
        fig = go.Figure()
        grouped: dict[str, list[int]] = {}
        for index, md in enumerate(metadata):
            value = md.get(color_by)
            category = str(value).strip() if value not in (None, "") else "Uncategorized"
            grouped.setdefault(category, []).append(index)

        source_type_colors = {
            "product": "#60a5fa",
            "policy": "#34d399",
            "faq": "#f59e0b",
            "employee": "#a78bfa",
            "contract": "#ef4444",
            "company": "#fb7185",
        }
        fallback_palette = ["#60a5fa", "#34d399", "#f59e0b", "#f472b6", "#a78bfa", "#22d3ee", "#fb7185", "#84cc16"]
        for category_index, (category, indexes) in enumerate(sorted(grouped.items(), key=lambda item: item[0].lower())):
            normalized_category = category.lower()
            if color_by == "source_type":
                trace_color = source_type_colors.get(normalized_category, "#94a3b8")
            else:
                trace_color = fallback_palette[category_index % len(fallback_palette)]
            hover_text = []
            for index in indexes:
                md = metadata[index]
                title = self._title(md, documents[index])
                type_value = str(md.get("source_type") or "unknown")
                brand = str(md.get("brand") or "—")
                preview = self._safe_preview(documents[index])
                hover_text.append(
                    f"<b>{self._wrap_hover_text(title)}</b><br>"
                    f"ID: {self._wrap_hover_text(ids[index])}<br>"
                    f"Category/type: {self._wrap_hover_text(type_value)}<br>"
                    f"Brand: {self._wrap_hover_text(brand)}<br>"
                    f"{self._wrap_hover_text(preview)}"
                )

            fig.add_trace(go.Scattergl(
                x=[float(projected[index, 0]) for index in indexes],
                y=[float(projected[index, 1]) for index in indexes],
                mode="markers",
                name=category,
                text=hover_text,
                hovertemplate="%{text}<extra></extra>",
                marker={"size": 7, "opacity": 0.82, "color": trace_color},
            ))

        fig.update_layout(
            template="plotly_dark",
            title="E-commerce Embedding Map",
            xaxis={"title": "t-SNE dimension 1", "zeroline": False},
            yaxis={"title": "t-SNE dimension 2", "zeroline": False},
            legend={"title": {"text": color_by.replace("_", " ").title()}, "orientation": "h", "x": 0, "y": 1.02},
            margin={"l": 55, "r": 20, "t": 70, "b": 55},
            hovermode="closest",
            hoverlabel={
                "bgcolor": "#111827",
                "bordercolor": "#475569",
                "font": {"color": "#f8fafc", "size": 12, "family": "Inter, ui-sans-serif, system-ui, sans-serif"},
                "align": "left",
                "namelength": 0,
            },
        )
        return fig.to_dict()

    async def generate_projection(
        self,
        sample_size: int = 2000,
        perplexity: int = 30,
        random_state: int = 42,
        color_by: str = "source_type",
    ) -> dict[str, Any]:
        self.validate_parameters(sample_size, perplexity, random_state, color_by)
        total = int(self.collection.count())
        if total < 2:
            raise ValueError("At least two indexed documents are required.")

        effective_sample = min(sample_size, total)
        effective_perplexity = min(perplexity, effective_sample - 1)
        if effective_perplexity < 5:
            raise ValueError("The collection is too small for t-SNE projection.")

        version = self._collection_version()
        key = (version, effective_sample, effective_perplexity, random_state, color_by)
        cached = self._cache_get(key)
        if cached is not None:
            cached = dict(cached)
            cached["configuration"] = dict(cached["configuration"])
            cached["configuration"]["cache_hit"] = True
            return cached

        ids, documents, metadata, embeddings = await asyncio.to_thread(
            self._retrieve_and_sample,
            effective_sample,
            random_state,
        )
        if embeddings.shape[0] <= effective_perplexity:
            raise ValueError("perplexity must be smaller than the number of sampled documents.")

        projected = await asyncio.to_thread(self._project, embeddings, effective_perplexity, random_state)
        figure = await asyncio.to_thread(self._build_figure, ids, documents, metadata, projected, color_by)

        original_dimensions = int(embeddings.shape[1])
        result = {
            "figure": figure,
            "total_indexed_documents": total,
            "projected_points": len(ids),
            "original_embedding_dimensions": original_dimensions,
            "projection_dimensions": 2,
            "sampling": {
                "requested_sample_size": sample_size,
                "effective_sample_size": len(ids),
                "deterministic": True,
                "method": "random sample with a fixed random state",
            },
            "configuration": {
                "perplexity": effective_perplexity,
                "random_state": random_state,
                "color_by": color_by,
                "cache_hit": False,
                "collection_version": version,
            },
        }
        self._cache_put(key, result)
        return result
