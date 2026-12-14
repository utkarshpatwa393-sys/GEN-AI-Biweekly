"""Standalone PDF ingestion script to build and persist ChromaDB locally."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console
from rich.table import Table

from src.config import Settings
from src.vector_store import ChromaVectorStore


def run_ingest(force: bool = False) -> int:
    console = Console()
    settings = Settings.from_env()
    settings.validate_api_key()

    store = ChromaVectorStore(settings)
    stats = store.ensure_indexed(force_rebuild=force)

    table = Table(title="TitanCloud SRE Runbook Ingestion Summary", border_style="cyan")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", style="white")
    table.add_row("PDF Corpus", settings.pdf_path.name)
    table.add_row("Index Action", "Rebuilt & Persisted" if stats.rebuilt else "Loaded from Persisted Cache")
    table.add_row("Pages Processed", str(stats.page_count))
    table.add_row("Overlapping Chunks", str(stats.chunk_count))
    table.add_row("Chunk Size / Overlap", f"{settings.chunk_size} / {settings.chunk_overlap} chars")
    table.add_row("Embedding Model", settings.embedding_model)
    table.add_row("Chroma Collection", stats.collection_name)
    table.add_row("Persist Directory", str(stats.persist_dir))
    console.print(table)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest TitanCloud SRE Runbook PDF into ChromaDB.")
    parser.add_argument("--force", action="store_true", help="Force rebuild of ChromaDB embeddings.")
    args = parser.parse_args()
    return run_ingest(force=args.force)


if __name__ == "__main__":
    sys.exit(main())
