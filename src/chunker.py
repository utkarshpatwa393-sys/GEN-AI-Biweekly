"""Text chunking with configurable overlap and deterministic chunk IDs."""

from __future__ import annotations

from dataclasses import dataclass

from src.pdf_loader import PageDocument


@dataclass(frozen=True)
class TextChunk:
    """A single overlapping text chunk with traceable source metadata."""

    chunk_id: str
    page_number: int
    chunk_index: int
    text: str
    source_file: str
    module_header: str

    def to_metadata(self) -> dict[str, str | int]:
        """Serialize chunk metadata into ChromaDB-compatible primitive types."""
        return {
            "chunk_id": self.chunk_id,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "source_file": self.source_file,
            "module_header": self.module_header,
        }


def _find_split_point(text: str, start: int, target_end: int) -> int:
    """Prefer splitting on paragraph, newline, sentence, or space boundaries."""
    if target_end >= len(text):
        return len(text)

    window_start = max(start + (target_end - start) // 2, start)
    for separator in ("\n\n", "\n", ". ", " "):
        idx = text.rfind(separator, window_start, target_end)
        if idx != -1:
            return idx + len(separator)
    return target_end


def chunk_pages(
    pages: list[PageDocument],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Split extracted PDF pages into overlapping chunks with deterministic IDs."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    chunks: list[TextChunk] = []
    for page in pages:
        text = page.text
        if len(text) <= chunk_size:
            chunks.append(
                TextChunk(
                    chunk_id=f"page_{page.page_number}_chunk_0",
                    page_number=page.page_number,
                    chunk_index=0,
                    text=text,
                    source_file=page.source_file,
                    module_header=page.module_header,
                )
            )
            continue

        start = 0
        chunk_idx = 0
        while start < len(text):
            raw_end = min(start + chunk_size, len(text))
            end = _find_split_point(text, start, raw_end)
            piece = text[start:end].strip()
            if piece:
                chunks.append(
                    TextChunk(
                        chunk_id=f"page_{page.page_number}_chunk_{chunk_idx}",
                        page_number=page.page_number,
                        chunk_index=chunk_idx,
                        text=piece,
                        source_file=page.source_file,
                        module_header=page.module_header,
                    )
                )
                chunk_idx += 1

            if end >= len(text):
                break
            next_start = max(end - chunk_overlap, start + 1)
            start = next_start

    return chunks
