"""Hybrid ChromaDB dense retrieval with lexical re-ranking and relevance gating."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.config import Settings
from src.embeddings import GeminiEmbedder
from src.vector_store import ChromaVectorStore

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "before", "by", "does", "for",
    "from", "how", "if", "in", "into", "is", "it", "many", "of", "on", "or",
    "owed", "that", "the", "to", "what", "when", "where", "which", "who",
}


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved document chunk with semantic, lexical, and combined scores."""

    chunk_id: str
    page_number: int
    text: str
    module_header: str
    semantic_similarity: float
    lexical_score: float
    combined_score: float

    @property
    def source_label(self) -> str:
        """Canonical source citation combining page number and chunk ID."""
        return f"Page {self.page_number} ({self.chunk_id})"


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9_]+(?:\.[0-9]+)?%?", text.lower())
    return {tok for tok in tokens if len(tok) > 1 and tok not in _STOPWORDS}


def _compute_lexical_overlap(query: str, document: str) -> float:
    query_tokens = _tokenize(query)
    if not query_tokens:
        return 0.0
    doc_lower = document.lower()
    doc_tokens = _tokenize(document)
    matched = 0.0
    for token in query_tokens:
        if token in doc_tokens or token in doc_lower:
            # Give extra weight to error codes, numbers, and percentages
            weight = 1.8 if ("_" in token or any(ch.isdigit() for ch in token)) else 1.0
            matched += weight
    max_possible = sum(
        1.8 if ("_" in tok or any(ch.isdigit() for ch in tok)) else 1.0
        for tok in query_tokens
    )
    return min(matched / max_possible, 1.0) if max_possible > 0 else 0.0


class RunbookRetriever:
    """Retrieves relevant runbook chunks from persisted ChromaDB."""

    def __init__(self, settings: Settings, vector_store: ChromaVectorStore) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.embedder = GeminiEmbedder(
            api_key=settings.google_api_key,
            model=settings.embedding_model,
        )

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        """Retrieve top-k relevant chunks above the similarity threshold."""
        collection = self.vector_store.get_collection()
        total_chunks = collection.count()
        if total_chunks == 0:
            return []

        candidate_k = min(max(self.settings.top_k * 3, 12), total_chunks)
        query_vector = self.embedder.embed_query(question)
        raw = collection.query(
            query_embeddings=[query_vector],
            n_results=candidate_k,
            include=["documents", "metadatas", "distances"],
        )

        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]
        ids = raw.get("ids", [[]])[0]

        scored: list[RetrievedChunk] = []
        for chunk_id, doc_text, meta, distance in zip(ids, docs, metas, distances):
            semantic_sim = max(0.0, 1.0 - float(distance))
            if semantic_sim < self.settings.similarity_threshold:
                continue
            lexical = _compute_lexical_overlap(question, doc_text)
            combined = 0.70 * semantic_sim + 0.30 * lexical
            scored.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    page_number=int(meta["page_number"]),
                    text=doc_text,
                    module_header=str(meta.get("module_header", "General")),
                    semantic_similarity=round(semantic_sim, 4),
                    lexical_score=round(lexical, 4),
                    combined_score=round(combined, 4),
                )
            )

        scored.sort(key=lambda item: item.combined_score, reverse=True)
        return scored[: self.settings.top_k]
