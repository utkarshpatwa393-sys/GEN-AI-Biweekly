"""Run all 5 assessment questions and save verified evaluation outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from main import answer
from src.rag_pipeline import get_pipeline

ASSESSMENT_CASES = [
    {
        "id": "Q1",
        "question": "What exact service-credit percentage is owed to enterprise customers if monthly cluster uptime falls to 99.2%?",
        "expected": "25% service credit (Page 9, Section 2.3: 99.00% to 99.49% uptime)",
        "expected_tokens": ["25%"],
        "expected_page": "Page 9",
        "should_abstain": False,
    },
    {
        "id": "Q2",
        "question": "When error code ERR_PG_REPLICA_LAG is triggered, what is the maximum replication-lag threshold, in seconds, before automatic failover begins?",
        "expected": "45 seconds (Page 22, Section 5.4)",
        "expected_tokens": ["45"],
        "expected_page": "Page 22",
        "should_abstain": False,
    },
    {
        "id": "Q3",
        "question": "What is TitanCloud's current stock ticker price on the NASDAQ exchange?",
        "expected": "[not found]",
        "expected_tokens": ["[not found]"],
        "expected_page": None,
        "should_abstain": True,
    },
    {
        "id": "Q4",
        "question": "How many minutes does the L1 On-Call Engineer have to acknowledge a Severity-1 (P0) alert before it is escalated to the VP of Infrastructure?",
        "expected": "15 minutes total (5 minutes initial L1 acknowledgement before paging L2, then 10 more minutes / 15 minutes total before VP of Infrastructure escalation — Page 41, Section 9.1)",
        "expected_tokens": ["15", "5"],
        "expected_page": "Page 41",
        "should_abstain": False,
    },
    {
        "id": "Q5",
        "question": "What is the approved procedure for replacing a cracked screen on a company-issued iPhone 15?",
        "expected": "[not found]",
        "expected_tokens": ["[not found]"],
        "expected_page": None,
        "should_abstain": True,
    },
]


def evaluate_all() -> tuple[list[dict], bool]:
    console = Console()
    pipeline = get_pipeline()
    stats = pipeline.ingestion_stats

    console.print(
        Panel.fit(
            f"[bold cyan]Project 2: Enterprise Cloud SRE & Incident Runbook Assistant[/bold cyan]\n"
            f"Corpus: [white]{pipeline.settings.pdf_path.name}[/white] ({stats.page_count} pages, {stats.chunk_count} chunks) | "
            f"Model: [green]{pipeline.settings.gemini_model}[/green] | "
            f"Embeddings: [green]{pipeline.settings.embedding_model}[/green] | "
            f"Store: [yellow]{'Rebuilt' if stats.rebuilt else 'Persisted ChromaDB Reloaded'}[/yellow]",
            border_style="cyan",
        )
    )

    results: list[dict] = []
    all_passed = True

    table = Table(title="Assessment Evaluation Results (Q1-Q5)", show_lines=True, border_style="blue")
    table.add_column("ID", style="bold cyan", width=4)
    table.add_column("Question", style="white", width=36)
    table.add_column("Generated Answer", style="green", width=38)
    table.add_column("Sources", style="yellow", width=24)
    table.add_column("Status", style="bold", width=8)

    for case in ASSESSMENT_CASES:
        console.print(f"[dim]Evaluating {case['id']}...[/dim]")
        output = answer(case["question"])
        gen_ans = output["answer"]
        sources = output["sources"]

        if case["should_abstain"]:
            passed = (gen_ans == "[not found]") and (sources == [])
        else:
            ans_lower = gen_ans.lower()
            tokens_ok = all(tok.lower() in ans_lower for tok in case["expected_tokens"])
            source_ok = any(case["expected_page"] in src for src in sources) if case["expected_page"] else True
            passed = tokens_ok and source_ok

        all_passed = all_passed and passed
        status_str = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
        sources_str = ", ".join(sources) if sources else "[]"
        table.add_row(case["id"], escape(case["question"]), escape(gen_ans), escape(sources_str), status_str)

        results.append(
            {
                "id": case["id"],
                "question": case["question"],
                "expected": case["expected"],
                "actual_output": output,
                "passed": passed,
            }
        )

    console.print(table)

    out_path = PROJECT_ROOT / "submission" / "evaluation_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    console.print(f"\n[bold]Saved JSON evaluation report:[/bold] {out_path}")
    console.print(f"[bold]Overall Verdict:[/bold] {'[green]ALL 5/5 PASSED[/green]' if all_passed else '[red]CHECK FAILURES[/red]'}")
    return results, all_passed


if __name__ == "__main__":
    _, ok = evaluate_all()
    sys.exit(0 if ok else 1)
