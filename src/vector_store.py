"""Persistent ChromaDB vector store with SHA-256 fingerprint caching."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import chromadb

from src.chunker import TextChunk, chunk_pages
from src.config import Settings
from src.embeddings import GeminiEmbedder
from src.pdf_loader import compute_file_sha256, load_pdf_pages

MANIFEST_FILENAME = "ingest_manifest.json"


@dataclass(frozen=True)
class IngestionStats:
    """Summary of an ingestion or persisted-cache reload operation."""

    rebuilt: bool
    page_count: int
    chunk_count: int
    collection_name: str
    persist_dir: Path


class ChromaVectorStore:
    """Manages local ChromaDB persistence and idempotent PDF indexing."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.settings.chroma_persist_dir))
        self.manifest_path = self.settings.chroma_persist_dir / MANIFEST_FILENAME

    def _expected_fingerprint(self) -> dict[str, object]:
        return {
            "pdf_sha256": compute_file_sha256(self.settings.pdf_path),
            "pdf_name": self.settings.pdf_path.name,
            "embedding_model": self.settings.embedding_model,
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
            "collection_name": self.settings.collection_name,
        }

    def _load_manifest(self) -> dict[str, object] | None:
        if not self.manifest_path.exists():
            return None
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def _save_manifest(self, payload: dict[str, object]) -> None:
        self.manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def get_collection(self) -> chromadb.Collection:
        """Return or create the cosine-indexed ChromaDB collection."""
        return self.client.get_or_create_collection(
            name=self.settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def is_persisted_and_fresh(self) -> bool:
        """Check whether persisted ChromaDB matches the current PDF and config."""
        manifest = self._load_manifest()
        if manifest is None:
            return False

        expected = self._expected_fingerprint()
        for key, value in expected.items():
            if manifest.get(key) != value:
                return False

        collection = self.get_collection()
        return collection.count() > 0

    def ensure_indexed(self, force_rebuild: bool = False) -> IngestionStats:
        """Load persisted ChromaDB if fresh, otherwise ingest PDF and persist."""
        if not force_rebuild and self.is_persisted_and_fresh():
            manifest = self._load_manifest() or {}
            collection = self.get_collection()
            return IngestionStats(
                rebuilt=False,
                page_count=int(manifest.get("page_count", 0)),
                chunk_count=collection.count(),
                collection_name=self.settings.collection_name,
                persist_dir=self.settings.chroma_persist_dir,
            )

        self.settings.validate_api_key()
        pages = load_pdf_pages(self.settings.pdf_path)
        chunks: list[TextChunk] = chunk_pages(
            pages,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

        try:
            self.client.delete_collection(name=self.settings.collection_name)
        except Exception:
            pass

        collection = self.get_collection()
        embedder = GeminiEmbedder(
            api_key=self.settings.google_api_key,
            model=self.settings.embedding_model,
        )
        embeddings = embedder.embed_documents([chunk.text for chunk in chunks])

        collection.add(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[chunk.to_metadata() for chunk in chunks],
            embeddings=embeddings,
        )

        manifest_payload = {
            **self._expected_fingerprint(),
            "page_count": len(pages),
            "chunk_count": len(chunks),
        }
        self._save_manifest(manifest_payload)

        return IngestionStats(
            rebuilt=True,
            page_count=len(pages),
            chunk_count=len(chunks),
            collection_name=self.settings.collection_name,
            persist_dir=self.settings.chroma_persist_dir,
        )
