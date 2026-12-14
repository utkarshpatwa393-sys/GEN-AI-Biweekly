"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the TitanCloud SRE RAG Assistant."""

    google_api_key: str
    gemini_model: str
    embedding_model: str
    pdf_path: Path
    chroma_persist_dir: Path
    collection_name: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    similarity_threshold: float

    @classmethod
    def from_env(cls) -> "Settings":
        """Load settings from environment variables with validated defaults."""
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        return cls(
            google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
            embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip(),
            pdf_path=_resolve_path(
                os.getenv("PDF_PATH", "./data/titancloud_sre_incident_runbook_50p.pdf")
            ),
            chroma_persist_dir=_resolve_path(os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")),
            collection_name=os.getenv("CHROMA_COLLECTION_NAME", "titancloud_sre_runbook").strip(),
            chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
            top_k=int(os.getenv("TOP_K", "4")),
            similarity_threshold=float(os.getenv("SIMILARITY_THRESHOLD", "0.35")),
        )

    def validate_api_key(self) -> None:
        """Raise a clear error if GOOGLE_API_KEY is missing or left as placeholder."""
        if not self.google_api_key or self.google_api_key == "your_google_api_key_here":
            raise ValueError(
                "GOOGLE_API_KEY is not configured. Copy .env.example to .env and set your key."
            )
