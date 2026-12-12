import re
from typing import Any

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """Lowercase lexical tokens, retaining product IDs such as P1001."""
    return re.findall(r"[\w]+", text.lower(), flags=re.UNICODE)


class BM25Retriever:
    def __init__(self, collection: Any) -> None:
        self.collection = collection
        self.bm25: BM25Okapi | None = None
        self.document_ids: list[str] = []
        self.documents: list[str] = []
        self.metadatas: list[dict] = []
        self._is_built = False

    def build_index(self) -> int:
        records = self.collection.get(include=["documents", "metadatas"])
        ids = records.get("ids") or []
        documents = records.get("documents") or []
        metadatas = records.get("metadatas") or []

        if not (len(ids) == len(documents) == len(metadatas)):
            raise ValueError("Chroma collection returned mismatched record fields")

        self.document_ids = []
        self.documents = []
        self.metadatas = []
        tokenized_corpus = []
        for document_id, document, metadata in zip(ids, documents, metadatas):
            if not isinstance(document, str) or not document.strip():
                continue
            tokens = tokenize(document)
            if not tokens:
                continue
            self.document_ids.append(str(document_id))
            self.documents.append(document)
            self.metadatas.append(metadata or {})
            tokenized_corpus.append(tokens)

        self.bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        self._is_built = True
        return len(self.documents)

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """Retrieve documents using BM25 lexical relevance."""
        if not query or not query.strip() or top_k <= 0:
            return []
        if not self._is_built:
            raise RuntimeError("BM25 index is not initialized. Call build_index() first.")
        if self.bm25 is None:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = self.bm25.get_scores(query_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)

        results = []
        for index in ranked_indices:
            score = float(scores[index])
            if score <= 0:
                continue
            results.append({
                "id": self.document_ids[index],
                "document": self.documents[index],
                "metadata": self.metadatas[index],
                "score": score,
                "rank": len(results) + 1,
            })
            if len(results) >= top_k:
                break
        return results
