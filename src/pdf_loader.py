"""PDF ingestion utilities powered by PyMuPDF."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass(frozen=True)
class PageDocument:
    """Extracted text and metadata for a single PDF page."""

    page_number: int
    text: str
    source_file: str
    module_header: str


def compute_file_sha256(file_path: Path) -> str:
    """Return the SHA-256 hex digest for a file to detect corpus changes."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _extract_module_header(page_text: str) -> str:
    for line in page_text.splitlines():
        cleaned = line.strip()
        if cleaned.upper().startswith("CHAPTER "):
            return cleaned
    return "General"


def _normalize_text(raw_text: str) -> str:
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf_pages(pdf_path: Path) -> list[PageDocument]:
    """Load a PDF file page-by-page with 1-based page numbers and metadata."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF corpus not found at: {pdf_path}")

    pages: list[PageDocument] = []
    with pymupdf.open(pdf_path) as document:
        for index, page in enumerate(document, start=1):
            cleaned = _normalize_text(page.get_text("text"))
            if not cleaned:
                continue
            pages.append(
                PageDocument(
                    page_number=index,
                    text=cleaned,
                    source_file=pdf_path.name,
                    module_header=_extract_module_header(cleaned),
                )
            )
    return pages
