import re

from app.ingestion.cleaners.text_cleaner import TextCleaner
from app.ingestion.schemas.document import DocumentChunk, SourceDocument


class RecursiveChunker:
    def __init__(self, chunk_size: int = 2000, chunk_overlap: int = 200) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n\n", "\n", ". ", " ", ""]

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []
        if not separators:
            return [text[index:index + self.chunk_size] for index in range(0, len(text), self.chunk_size)]

        separator = separators[0]
        if not separator:
            return self._split_recursive(text, [])
        if separator not in text:
            return self._split_recursive(text, separators[1:])

        pieces = []
        for part in text.split(separator):
            candidate = part + separator
            if len(candidate) <= self.chunk_size:
                pieces.append(candidate)
            else:
                pieces.extend(self._split_recursive(part, separators[1:]))
        return pieces

    def _merge_with_overlap(self, pieces: list[str]) -> list[str]:
        chunks: list[str] = []
        current = ""
        for piece in pieces:
            if not piece.strip():
                continue
            if not current:
                current = piece
                continue
            if len(current) + len(piece) <= self.chunk_size:
                current += piece
                continue

            chunks.append(current.strip())
            available_overlap = self.chunk_size - len(piece)
            overlap = current[-self.chunk_overlap:] if self.chunk_overlap else ""
            overlap = overlap[-available_overlap:] if available_overlap > 0 else ""
            current = overlap + piece

        if current.strip():
            chunks.append(current.strip())
        return chunks

    def chunk(self, document: SourceDocument) -> list[DocumentChunk]:
        content = TextCleaner.clean(document.content)
        pieces = self._split_recursive(content, self.separators)
        chunks = self._merge_with_overlap(pieces)
        return [
            DocumentChunk(
                document_id=document.document_id,
                chunk_id=f"{document.document_id}-chunk-{index:04d}",
                content=chunk_content,
                source=document.source,
                source_type=document.source_type,
                chunk_index=index,
                metadata=document.metadata.copy(),
                version=document.version,
            )
            for index, chunk_content in enumerate(chunks)
        ]
