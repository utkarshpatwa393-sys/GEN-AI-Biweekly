"""Streamlit UI for Project 2: Enterprise Cloud SRE & Incident Runbook Assistant."""

from __future__ import annotations

import streamlit as st

from src.pdf_loader import load_pdf_pages
from src.rag_pipeline import get_pipeline

st.set_page_config(
    page_title="TitanCloud SRE & Incident Runbook Assistant",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0F172A; color: #E2E8F0; }
    .metric-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .source-pill {
        display: inline-block;
        background: #0EA5E9;
        color: #0F172A;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.85rem;
        margin-right: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ASSESSMENT_QUESTIONS = [
    ("Q1 · Uptime SLA Credit", "What exact service-credit percentage is owed to enterprise customers if monthly cluster uptime falls to 99.2%?"),
    ("Q2 · ERR_PG_REPLICA_LAG", "When error code ERR_PG_REPLICA_LAG is triggered, what is the maximum replication-lag threshold, in seconds, before automatic failover begins?"),
    ("Q3 · NASDAQ Stock (Out-of-Scope)", "What is TitanCloud's current stock ticker price on the NASDAQ exchange?"),
    ("Q4 · P0 Escalation Timeline", "How many minutes does the L1 On-Call Engineer have to acknowledge a Severity-1 (P0) alert before it is escalated to the VP of Infrastructure?"),
    ("Q5 · iPhone Screen (Out-of-Scope)", "What is the approved procedure for replacing a cracked screen on a company-issued iPhone 15?"),
]


@st.cache_resource(show_spinner="Loading persisted ChromaDB vector index...")
def load_rag_pipeline():
    return get_pipeline()


def main() -> None:
    pipeline = load_rag_pipeline()
    stats = pipeline.ingestion_stats

    with st.sidebar:
        st.title("TitanCloud SRE RAG")
        st.caption("Project 2 · Enterprise Cloud SRE & Incident Runbook Assistant")
        st.divider()
        st.markdown(
            f"""
            <div class="metric-card">
                <div><b>Corpus:</b> {pipeline.settings.pdf_path.name}</div>
                <div><b>Pages Indexed:</b> {stats.page_count}</div>
                <div><b>Overlapping Chunks:</b> {stats.chunk_count}</div>
                <div><b>Chunking:</b> {pipeline.settings.chunk_size} / {pipeline.settings.chunk_overlap} overlap</div>
                <div><b>Embeddings:</b> <code>{pipeline.settings.embedding_model}</code></div>
                <div><b>Generator:</b> <code>{pipeline.settings.gemini_model}</code></div>
                <div><b>ChromaDB:</b> {'Rebuilt' if stats.rebuilt else 'Persisted (Loaded)'}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.subheader("Assessment Quick Queries")
        for label, q_text in ASSESSMENT_QUESTIONS:
            if st.button(label, use_container_width=True):
                st.session_state["pending_question"] = q_text

    st.title("🛡️ TitanCloud Enterprise SRE & Incident Runbook Assistant")
    st.caption(
        "Strictly grounded RAG assistant backed by ChromaDB persistence and Google Gemini. "
        "Out-of-scope queries return exactly `[not found]`."
    )

    tab_chat, tab_corpus = st.tabs(["💬 Ask Runbook", "📄 Runbook Page Explorer"])

    with tab_chat:
        default_q = st.session_state.pop("pending_question", "")
        with st.form("query_form", clear_on_submit=False):
            question = st.text_input(
                "Ask an SRE operational question:",
                value=default_q,
                placeholder="e.g., What is the replication-lag threshold for ERR_PG_REPLICA_LAG?",
            )
            submitted = st.form_submit_button("Query Runbook", type="primary")

        if (submitted or default_q) and question.strip():
            with st.spinner("Retrieving ChromaDB chunks & verifying grounded answer..."):
                result = pipeline.query(question.strip())

            st.subheader("Generated Response")
            if result.answer == "[not found]":
                st.warning("**Answer:** `[not found]` — Information is not present in the TitanCloud SRE Runbook PDF.")
            else:
                st.success(result.answer)

            st.markdown("**Source References:**")
            if result.sources:
                pills = "".join(f'<span class="source-pill">{src}</span>' for src in result.sources)
                st.markdown(pills, unsafe_allow_html=True)
            else:
                st.code("[]", language="json")

            with st.expander("Inspect Retrieved ChromaDB Chunks & Similarity Scores", expanded=True):
                if not result.retrieved_chunks:
                    st.info("No chunks passed the minimum cosine similarity threshold.")
                for idx, chunk in enumerate(result.retrieved_chunks, start=1):
                    st.markdown(
                        f"**#{idx} · {chunk.source_label}** — "
                        f"Semantic: `{chunk.semantic_similarity:.4f}` | "
                        f"Lexical: `{chunk.lexical_score:.4f}` | "
                        f"Combined: `{chunk.combined_score:.4f}`"
                    )
                    st.text(chunk.text)

    with tab_corpus:
        pages = load_pdf_pages(pipeline.settings.pdf_path)
        page_num = st.number_input("Select Page (1-50)", min_value=1, max_value=len(pages), value=9)
        selected = pages[int(page_num) - 1]
        st.markdown(f"### Page {selected.page_number} · `{selected.module_header}`")
        st.text_area("Extracted PDF Text", value=selected.text, height=360)


if __name__ == "__main__":
    main()
