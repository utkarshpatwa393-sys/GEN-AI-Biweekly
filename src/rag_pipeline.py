"""Strict-grounded RAG pipeline built with ChromaDB and Gemini 4 Hydrogen."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
import re
import time

from google import genai
from google.genai.errors import APIError
from pydantic import BaseModel, Field

from src.config import Settings
from src.retriever import RetrievedChunk, RunbookRetriever
from src.vector_store import ChromaVectorStore, IngestionStats

NOT_FOUND_TEXT = "[not found]"

STRICT_SYSTEM_INSTRUCTION = """You are the TitanCloud Enterprise SRE & Incident Runbook Assistant.
You must answer questions using ONLY the provided runbook context excerpts.

CRITICAL GROUNDING RULES:
1. Never use outside knowledge, assumptions, or general facts not stated in the excerpts.
2. If the provided excerpts do not explicitly contain the answer to the question, set answerable=false, answer="[not found]", and cited_chunk_ids=[].
3. If the excerpts explicitly answer the question, set answerable=true, write a concise and exact answer preserving all numerical thresholds, percentages, error codes, and timelines verbatim, and list ONLY the chunk_id values from the excerpts that directly support the answer.
4. For multi-step timelines or schedules (such as escalation timelines or SLA tiers), state all relevant thresholds clearly and accurately as written in the excerpt.
5. Never invent or modify chunk_id values."""


class _GroundedModelOutput(BaseModel):
    answerable: bool = Field(
        description="True only if the provided excerpts explicitly answer the question."
    )
    answer: str = Field(
        description="Grounded answer from the excerpts, or '[not found]' when answerable is false."
    )
    cited_chunk_ids: list[str] = Field(
        description="Exact chunk_id strings from the excerpts that directly support the answer."
    )


@dataclass(frozen=True)
class DetailedRagResult:
    """Rich diagnostic result used by CLI, UI, and evaluation reports."""

    question: str
    answer: str
    sources: list[str]
    retrieved_chunks: list[RetrievedChunk]
    ingestion_stats: IngestionStats


class TitanCloudRAGPipeline:
    """End-to-end persistent RAG pipeline for TitanCloud's 50-page SRE Runbook."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.settings.validate_api_key()
        self.vector_store = ChromaVectorStore(self.settings)
        self.ingestion_stats = self.vector_store.ensure_indexed(force_rebuild=False)
        self.retriever = RunbookRetriever(self.settings, self.vector_store)
        self.genai_client = genai.Client(api_key=self.settings.google_api_key)

    def _build_context_prompt(self, question: str, chunks: list[RetrievedChunk]) -> str:
        blocks = []
        for chunk in chunks:
            blocks.append(
                f"--- EXCERPT [chunk_id={chunk.chunk_id} | page={chunk.page_number} | "
                f"similarity={chunk.semantic_similarity:.4f}] ---\n{chunk.text}"
            )
        joined = "\n\n".join(blocks)
        return (
            f"RUNBOOK CONTEXT EXCERPTS:\n{joined}\n\n"
            f"QUESTION: {question}\n\n"
            "Respond strictly based on the excerpts above."
        )

    def query(self, question: str) -> DetailedRagResult:
        """Run retrieval + strict grounded generation and return detailed diagnostics."""
        cleaned_question = (question or "").strip()
        if not cleaned_question:
            return DetailedRagResult(
                question=question,
                answer=NOT_FOUND_TEXT,
                sources=[],
                retrieved_chunks=[],
                ingestion_stats=self.ingestion_stats,
            )

        retrieved = self.retriever.retrieve(cleaned_question)
        if not retrieved:
            return DetailedRagResult(
                question=cleaned_question,
                answer=NOT_FOUND_TEXT,
                sources=[],
                retrieved_chunks=[],
                ingestion_stats=self.ingestion_stats,
            )

        gen_config: dict[str, object] = {"max_output_tokens": 2048}
        if self.settings.gemini_model.startswith("gemini-4"):
            gen_config["thinking_level"] = "low"

        interaction = None
        for attempt in range(4):
            try:
                interaction = self.genai_client.interactions.create(
                    model=self.settings.gemini_model,
                    system_instruction=STRICT_SYSTEM_INSTRUCTION,
                    input=self._build_context_prompt(cleaned_question, retrieved),
                    generation_config=gen_config,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": _GroundedModelOutput.model_json_schema(),
                    },
                )
                break
            except APIError as exc:
                if exc.code == 429 and attempt < 3:
                    match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
                    wait_s = min(float(match.group(1)) + 1.5, 65.0) if match else 15.0
                    time.sleep(wait_s)
                    continue
                raise

        parsed = _GroundedModelOutput.model_validate_json(interaction.output_text)
        chunk_lookup = {chunk.chunk_id: chunk for chunk in retrieved}
        verified_chunks: list[RetrievedChunk] = []
        seen_ids: set[str] = set()
        for cid in parsed.cited_chunk_ids:
            if cid in chunk_lookup and cid not in seen_ids:
                verified_chunks.append(chunk_lookup[cid])
                seen_ids.add(cid)

        cleaned_answer = parsed.answer.strip()
        is_not_found = (
            not parsed.answerable
            or not cleaned_answer
            or NOT_FOUND_TEXT in cleaned_answer.lower()
            or cleaned_answer.lower().strip(".") == "not found"
        )

        if is_not_found:
            return DetailedRagResult(
                question=cleaned_question,
                answer=NOT_FOUND_TEXT,
                sources=[],
                retrieved_chunks=retrieved,
                ingestion_stats=self.ingestion_stats,
            )

        if not verified_chunks:
            verified_chunks = [retrieved[0]]

        sources = [chunk.source_label for chunk in verified_chunks]
        return DetailedRagResult(
            question=cleaned_question,
            answer=cleaned_answer,
            sources=sources,
            retrieved_chunks=retrieved,
            ingestion_stats=self.ingestion_stats,
        )


_PIPELINE_LOCK = Lock()
_DEFAULT_PIPELINE: TitanCloudRAGPipeline | None = None


def get_pipeline() -> TitanCloudRAGPipeline:
    """Return a lazily initialized singleton pipeline using persisted ChromaDB."""
    global _DEFAULT_PIPELINE
    with _PIPELINE_LOCK:
        if _DEFAULT_PIPELINE is None:
            _DEFAULT_PIPELINE = TitanCloudRAGPipeline()
        return _DEFAULT_PIPELINE


def reset_pipeline_cache() -> None:
    """Clear the cached singleton pipeline (useful in tests or after re-ingestion)."""
    global _DEFAULT_PIPELINE
    with _PIPELINE_LOCK:
        _DEFAULT_PIPELINE = None


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    result = get_pipeline().query(question)
    return {
        "answer": result.answer,
        "sources": result.sources,
    }
