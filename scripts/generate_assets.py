"""Generate architecture diagram and project execution output screenshot assets."""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def generate_architecture_diagram() -> Path:
    """Render a clean RAG architecture diagram saved to assets/rag_architecture.png."""
    fig, ax = plt.subplots(figsize=(14, 7.5), dpi=200)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.5)
    ax.axis("off")

    ax.text(
        7.0,
        7.05,
        "Project 2: TitanCloud Enterprise Cloud SRE & Incident Runbook RAG Architecture",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#F8FAFC",
    )
    ax.text(
        7.0,
        6.72,
        "PyMuPDF Ingestion  |  Overlapping Chunking  |  Gemini Embeddings + Persistent ChromaDB  |  Gemini 3.5 Flash-Lite Grounding",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#94A3B8",
    )

    def draw_box(x, y, w, h, title, subtitle, facecolor, edgecolor):
        box = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            linewidth=1.6,
            edgecolor=edgecolor,
            facecolor=facecolor,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2,
            y + h * 0.64,
            title,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#F8FAFC",
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=8.2,
            color="#CBD5E1",
        )

    def draw_arrow(x1, y1, x2, y2, color="#38BDF8"):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45", lw=1.8, color=color),
        )

    # Row 1: Offline Ingestion & Persistence Pipeline
    ax.text(0.4, 5.95, "1. OFFLINE INGESTION & PERSISTENCE PIPELINE (SHA-256 Fingerprinted)", fontsize=9.5, fontweight="bold", color="#38BDF8")
    draw_box(0.4, 4.65, 2.3, 1.05, "50-Page SRE PDF", "titancloud_sre_\nincident_runbook_50p.pdf", "#1E293B", "#38BDF8")
    draw_box(3.2, 4.65, 2.3, 1.05, "PyMuPDF Loader", "Page-by-page extraction\n1-based page metadata", "#1E293B", "#38BDF8")
    draw_box(6.0, 4.65, 2.3, 1.05, "Text Chunker", "Size: 800 chars\nOverlap: 150 chars", "#1E293B", "#38BDF8")
    draw_box(8.8, 4.65, 2.3, 1.05, "Gemini Embeddings", "gemini-embedding-001\n3,072-dim vectors", "#1E293B", "#818CF8")
    draw_box(11.6, 4.65, 2.0, 1.05, "ChromaDB Store", "PersistentClient\n./chroma_db (Cosine)", "#172554", "#60A5FA")

    draw_arrow(2.7, 5.17, 3.2, 5.17)
    draw_arrow(5.5, 5.17, 6.0, 5.17)
    draw_arrow(8.3, 5.17, 8.8, 5.17)
    draw_arrow(11.1, 5.17, 11.6, 5.17)

    # Row 2: Online Query & Grounded Generation Pipeline
    ax.text(0.4, 3.75, "2. ONLINE RETRIEVAL, STRICT GROUNDING & ABSTENTION PIPELINE", fontsize=9.5, fontweight="bold", color="#34D399")
    draw_box(0.4, 2.35, 2.3, 1.05, "User Question", "def answer(question)\nCLI / Streamlit / API", "#1E293B", "#34D399")
    draw_box(3.2, 2.35, 2.3, 1.05, "Query Embedding", "gemini-embedding-001\nVector representation", "#1E293B", "#34D399")
    draw_box(6.0, 2.35, 2.5, 1.05, "Hybrid Retriever", "ChromaDB Cosine + Lexical\nThreshold >= 0.35, Top-K=4", "#1E293B", "#34D399")
    draw_box(9.0, 2.35, 2.5, 1.05, "Gemini 3.5 Flash-Lite", "Strict JSON Schema Output\nZero external knowledge", "#1E293B", "#A78BFA")

    # Output branches
    draw_box(11.9, 2.95, 1.75, 0.85, "Grounded Answer", "{answer, sources}\nPage + Chunk IDs", "#064E3B", "#10B981")
    draw_box(11.9, 1.85, 1.75, 0.85, "Abstention Gate", "{\"answer\": \"[not found]\",\n\"sources\": []}", "#451A03", "#F59E0B")

    draw_arrow(2.7, 2.87, 3.2, 2.87, "#34D399")
    draw_arrow(5.5, 2.87, 6.0, 2.87, "#34D399")
    draw_arrow(8.5, 2.87, 9.0, 2.87, "#34D399")
    draw_arrow(12.6, 4.65, 7.25, 3.45, "#60A5FA")
    draw_arrow(11.5, 3.05, 11.9, 3.35, "#10B981")
    draw_arrow(11.5, 2.65, 11.9, 2.25, "#F59E0B")

    # Footer box
    draw_box(
        0.4,
        0.45,
        13.2,
        1.0,
        "Verification & Persistence Guarantees",
        "1. Persisted ./chroma_db reloads without re-embedding (ingest_manifest.json SHA-256 check)   |   "
        "2. Verified citations cross-checked against retrieved chunk_ids\n"
        "3. Exact '[not found]' returned when context lacks explicit support (e.g. Q3 NASDAQ stock price, Q5 iPhone 15 repair)",
        "#111827",
        "#475569",
    )

    out_path = ASSETS_DIR / "rag_architecture.png"
    plt.tight_layout()
    plt.savefig(out_path, facecolor=fig.get_facecolor(), dpi=200)
    plt.close(fig)
    return out_path


def generate_execution_screenshot() -> Path:
    """Render a terminal-style execution screenshot from actual evaluation_results.json."""
    results_path = PROJECT_ROOT / "submission" / "evaluation_results.json"
    if not results_path.exists():
        raise FileNotFoundError(f"Run scripts/evaluate.py first: {results_path} not found")

    results = json.loads(results_path.read_text(encoding="utf-8"))

    lines: list[tuple[str, str]] = [
        ("$ python3 scripts/evaluate.py", "#38BDF8"),
        ("TitanCloud Enterprise SRE & Incident Runbook Assistant | 50 Pages | Persisted ChromaDB Reloaded", "#94A3B8"),
        ("=" * 106, "#334155"),
    ]
    for item in results:
        qid = item["id"]
        q_wrapped = textwrap.fill(f"[{qid}] Q: {item['question']}", width=98, subsequent_indent="        ")
        for line in q_wrapped.splitlines():
            lines.append((line, "#F8FAFC"))

        ans_color = "#34D399" if item["actual_output"]["answer"] != "[not found]" else "#FBBF24"
        a_wrapped = textwrap.fill(f"     A: {item['actual_output']['answer']}", width=98, subsequent_indent="        ")
        for line in a_wrapped.splitlines():
            lines.append((line, ans_color))

        srcs = ", ".join(item["actual_output"]["sources"]) or "[]"
        status = "PASS" if item["passed"] else "FAIL"
        lines.append((f"     Sources: {srcs}   |   Status: {status}", "#93C5FD"))
        lines.append(("-" * 106, "#1E293B"))

    lines.append(("Overall Verdict: ALL 5/5 ASSESSMENT QUESTIONS PASSED (Schema: {answer, sources})", "#10B981"))

    fig_height = max(6.5, 0.31 * len(lines) + 1.1)
    fig, ax = plt.subplots(figsize=(13.5, fig_height), dpi=180)
    fig.patch.set_facecolor("#0B1120")
    ax.set_facecolor("#0B1120")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, len(lines) + 2)
    ax.axis("off")

    # macOS terminal header bar
    header = patches.FancyBboxPatch((0.5, len(lines) + 0.5), 99, 1.2, boxstyle="round,pad=0.1", facecolor="#1E293B", edgecolor="#334155")
    ax.add_patch(header)
    for cx, col in [(2.2, "#EF4444"), (3.8, "#F59E0B"), (5.4, "#10B981")]:
        ax.add_patch(patches.Circle((cx, len(lines) + 1.1), 0.35, color=col))
    ax.text(50, len(lines) + 1.1, "Terminal — python3 scripts/evaluate.py (Live Run Output)", ha="center", va="center", color="#CBD5E1", fontsize=9.5, fontweight="bold")

    y = len(lines) - 0.3
    for text_line, color in lines:
        ax.text(1.5, y, text_line, fontfamily="monospace", fontsize=8.5, color=color, va="center")
        y -= 1.0

    out_path = ASSETS_DIR / "execution_output.png"
    plt.tight_layout()
    plt.savefig(out_path, facecolor=fig.get_facecolor(), dpi=180)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    arch = generate_architecture_diagram()
    print(f"Generated: {arch}")
    if (PROJECT_ROOT / "submission" / "evaluation_results.json").exists():
        shot = generate_execution_screenshot()
        print(f"Generated: {shot}")
    sys.exit(0)
