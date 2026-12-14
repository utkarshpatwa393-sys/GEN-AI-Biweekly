"""Primary entrypoint for the Enterprise Cloud SRE & Incident Runbook Assistant.

Exposes the required function:
    def answer(question: str) -> dict
        Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}
"""

from __future__ import annotations

import argparse
import json
import sys

from rich.console import Console
from rich.panel import Panel

from src.rag_pipeline import answer as _pipeline_answer
from src.rag_pipeline import get_pipeline


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    return _pipeline_answer(question)


def _interactive_loop(console: Console) -> None:
    pipeline = get_pipeline()
    stats = pipeline.ingestion_stats
    console.print(
        Panel.fit(
            f"[bold cyan]TitanCloud Enterprise SRE & Incident Runbook Assistant[/bold cyan]\n"
            f"Corpus: [green]{pipeline.settings.pdf_path.name}[/green] "
            f"({stats.page_count} pages, {stats.chunk_count} chunks) | "
            f"ChromaDB: [yellow]{'Rebuilt' if stats.rebuilt else 'Loaded from disk'}[/yellow]\n"
            f"Type a question or 'exit' to quit.",
            border_style="cyan",
        )
    )
    while True:
        try:
            question = console.input("\n[bold green]Ask SRE Runbook>[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nExiting.")
            break
        if not question or question.lower() in {"exit", "quit", "q"}:
            break
        output = answer(question)
        console.print(
            Panel(
                f"[bold]Answer:[/bold] {output['answer']}\n"
                f"[bold]Sources:[/bold] {output['sources']}",
                border_style="blue",
            )
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="TitanCloud Enterprise SRE & Incident Runbook RAG Assistant"
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to answer using the 50-page TitanCloud SRE Runbook PDF.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print raw JSON dict output for programmatic verification.",
    )
    args = parser.parse_args(argv)

    console = Console()
    if args.question:
        result = answer(args.question)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            console.print(
                Panel(
                    f"[bold cyan]Question:[/bold cyan] {args.question}\n"
                    f"[bold green]Answer:[/bold green] {result['answer']}\n"
                    f"[bold yellow]Sources:[/bold yellow] {result['sources']}",
                    title="TitanCloud SRE RAG Output",
                    border_style="cyan",
                )
            )
        return 0

    _interactive_loop(console)
    return 0


if __name__ == "__main__":
    sys.exit(main())
