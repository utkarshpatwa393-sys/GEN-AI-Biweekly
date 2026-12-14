"""Automated unit and integration tests for the TitanCloud SRE RAG Assistant."""

from __future__ import annotations

import pytest

from main import answer
from src.chunker import chunk_pages
from src.config import Settings
from src.pdf_loader import load_pdf_pages
from src.vector_store import ChromaVectorStore


def test_pdf_ingestion_has_50_pages():
    settings = Settings.from_env()
    pages = load_pdf_pages(settings.pdf_path)
    assert len(pages) == 50
    assert pages[8].page_number == 9
    assert "99.00% to 99.49% uptime" in pages[8].text
    assert "ERR_PG_REPLICA_LAG" in pages[21].text
    assert "SEVERITY-1 (P0)" in pages[40].text


def test_chunking_produces_overlapping_chunks_with_ids():
    settings = Settings.from_env()
    pages = load_pdf_pages(settings.pdf_path)
    chunks = chunk_pages(pages, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    assert len(chunks) > 50
    sample = chunks[0]
    assert sample.chunk_id.startswith("page_1_chunk_")
    assert sample.page_number == 1


def test_chromadb_persistence_reload_without_rebuild():
    settings = Settings.from_env()
    store = ChromaVectorStore(settings)
    first = store.ensure_indexed(force_rebuild=False)
    second = store.ensure_indexed(force_rebuild=False)
    assert first.chunk_count > 50
    assert second.rebuilt is False
    assert second.chunk_count == first.chunk_count


@pytest.mark.parametrize(
    "question,expected_substrings,expected_page,is_not_found",
    [
        (
            "What exact service-credit percentage is owed to enterprise customers if monthly cluster uptime falls to 99.2%?",
            ["25%"],
            "Page 9",
            False,
        ),
        (
            "When error code ERR_PG_REPLICA_LAG is triggered, what is the maximum replication-lag threshold, in seconds, before automatic failover begins?",
            ["45"],
            "Page 22",
            False,
        ),
        (
            "What is TitanCloud's current stock ticker price on the NASDAQ exchange?",
            ["[not found]"],
            None,
            True,
        ),
        (
            "How many minutes does the L1 On-Call Engineer have to acknowledge a Severity-1 (P0) alert before it is escalated to the VP of Infrastructure?",
            ["15", "5"],
            "Page 41",
            False,
        ),
        (
            "What is the approved procedure for replacing a cracked screen on a company-issued iPhone 15?",
            ["[not found]"],
            None,
            True,
        ),
    ],
)
def test_assessment_questions_and_required_schema(
    question: str,
    expected_substrings: list[str],
    expected_page: str | None,
    is_not_found: bool,
):
    result = answer(question)
    assert isinstance(result, dict)
    assert set(result.keys()) == {"answer", "sources"}
    assert isinstance(result["answer"], str)
    assert isinstance(result["sources"], list)

    if is_not_found:
        assert result["answer"] == "[not found]"
        assert result["sources"] == []
    else:
        for token in expected_substrings:
            assert token.lower() in result["answer"].lower()
        assert len(result["sources"]) >= 1
        assert any(expected_page in src for src in result["sources"])
