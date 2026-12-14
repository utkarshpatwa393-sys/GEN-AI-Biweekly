"""Google Gemini embedding client built on the official google-genai SDK."""

from __future__ import annotations

import re
import time

from google import genai
from google.genai.errors import APIError


def _extract_retry_seconds(error: Exception, default_seconds: float = 15.0) -> float:
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(error), re.IGNORECASE)
    if match:
        return min(float(match.group(1)) + 1.5, 65.0)
    return default_seconds


class GeminiEmbedder:
    """Generates dense vector embeddings via Gemini's embedding models."""

    def __init__(self, api_key: str, model: str = "gemini-embedding-001") -> None:
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def _embed_with_retry(self, contents: str | list[str], max_retries: int = 4):
        for attempt in range(max_retries + 1):
            try:
                return self.client.models.embed_content(
                    model=self.model,
                    contents=contents,
                )
            except APIError as exc:
                if exc.code == 429 and attempt < max_retries:
                    time.sleep(_extract_retry_seconds(exc))
                    continue
                raise

    def embed_documents(self, texts: list[str], batch_size: int = 25) -> list[list[float]]:
        """Generate embeddings for document chunks in batches with rate-limit retry."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset : offset + batch_size]
            response = self._embed_with_retry(batch)
            for embedding in response.embeddings:
                vectors.append(list(embedding.values))
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding vector for a single user query."""
        response = self._embed_with_retry(query)
        return list(response.embeddings[0].values)
