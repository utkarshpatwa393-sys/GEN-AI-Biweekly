# Project 2: Enterprise Cloud SRE & Incident Runbook Assistant

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Google GenAI SDK](https://img.shields.io/badge/Google%20GenAI-google--genai-4285F4?logo=google&logoColor=white)](https://ai.google.dev/)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB%20Persistent-6D28D9)](https://www.trychroma.com/)
[![PyMuPDF](https://img.shields.io/badge/PDF%20Parser-PyMuPDF-0EA5E9)](https://pymupdf.readthedocs.io/)
[![Tests](https://img.shields.io/badge/Tests-8%2F8%20Passing-10B981)](tests/test_rag.py)

A strictly grounded **Retrieval-Augmented Generation (RAG)** assistant built over the 50-page **TitanCloud Enterprise SRE & Incident Response Runbook** (`data/titancloud_sre_incident_runbook_50p.pdf`). The system retrieves SLA schedules, error-code runbooks (`ERR_PG_REPLICA_LAG`), and Severity-1 (P0) escalation timelines exclusively from the PDF, returns verifiable page and chunk citations, and strictly abstains with `[not found]` for out-of-scope queries.

---

## 1. RAG Architecture & Workflow

![TitanCloud SRE RAG Architecture](assets/rag_architecture.png)

### End-to-End Pipeline Flow

```mermaid
flowchart LR
    A["50-Page SRE PDF<br/>titancloud_sre_incident_runbook_50p.pdf"] --> B["PyMuPDF Loader<br/>src/pdf_loader.py"]
    B --> C["Overlapping Chunker<br/>800 chars / 150 overlap<br/>src/chunker.py"]
    C --> D["Gemini Embeddings<br/>gemini-embedding-001<br/>src/embeddings.py"]
    D --> E["Persistent ChromaDB<br/>./chroma_db (Cosine)<br/>src/vector_store.py"]
    Q["User Question<br/>def answer(question)"] --> QE["Query Embedding<br/>gemini-embedding-001"]
    QE --> R["Hybrid Retriever<br/>Cosine + Lexical Re-rank<br/>src/retriever.py"]
    E --> R
    R --> G["Gemini 3.5 Flash-Lite<br/>Strict JSON Schema Grounding<br/>src/rag_pipeline.py"]
    G -->|"Supported in PDF"| OUT1["{'answer': str, 'sources': ['Page N (chunk_id)']}"]
    G -->|"Not in PDF / Below Threshold"| OUT2["{'answer': '[not found]', 'sources': []}"]
```

### Workflow Steps
1. **Offline Indexing & Persistence Check**: On startup (or via `scripts/ingest.py`), `ChromaVectorStore.ensure_indexed()` compares a SHA-256 fingerprint of the PDF and chunking/embedding settings against `chroma_db/ingest_manifest.json`. If valid, it **reloads the persisted ChromaDB collection directly from disk** without re-generating embeddings.
2. **Query Embedding & Hybrid Retrieval**: Incoming questions are embedded using `gemini-embedding-001` and queried against ChromaDB (`hnsw:space: cosine`). Candidates passing `SIMILARITY_THRESHOLD >= 0.35` are re-ranked by combining semantic cosine similarity (`70%`) and identifier/keyword overlap (`30%`) so exact codes like `ERR_PG_REPLICA_LAG` and numeric thresholds surface reliably above repetitive boilerplate pages.
3. **Strict Grounding & Schema Enforcement**: Retrieved excerpts are passed to `gemini-3.5-flash-lite` via the official `google-genai` Interactions API (`client.interactions.create`) with a Pydantic JSON `response_format` schema (`answerable`, `answer`, `cited_chunk_ids`) and strict system instructions forbidding outside knowledge.
4. **Citation Verification & Abstention**: Cited `chunk_id`s are verified against the actually retrieved chunks. If the question is unanswerable from the PDF, the pipeline returns **exactly** `{"answer": "[not found]", "sources": []}`.

---

## 2. Core Implementation Details

### Required Entrypoint Function
Exposed at top-level in [`main.py`](main.py) (and [`src/rag_pipeline.py`](src/rag_pipeline.py)):

```python
def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
```

### Technical Components

| Component | Module | Implementation & Configuration |
|---|---|---|
| **PDF Ingestion** | [`src/pdf_loader.py`](src/pdf_loader.py) | Extracts all 50 pages via `pymupdf`, normalizes whitespace, and records 1-based `page_number`, `source_file`, and `module_header` metadata plus SHA-256 file hash. |
| **Text Chunking** | [`src/chunker.py`](src/chunker.py) | Splits pages into **147 overlapping chunks** (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=150` chars) respecting paragraph, sentence, and word boundaries, with deterministic IDs (`page_<N>_chunk_<idx>`). |
| **Embedding Generation** | [`src/embeddings.py`](src/embeddings.py) | Generates 3,072-dimensional embeddings via `google-genai` `client.models.embed_content(model="gemini-embedding-001")` in batches with automatic `429` rate-limit retry/backoff. |
| **ChromaDB Persistence** | [`src/vector_store.py`](src/vector_store.py) | Uses `chromadb.PersistentClient(path="./chroma_db")` with cosine distance (`hnsw:space: cosine`) and `ingest_manifest.json` so subsequent runs reload from disk with zero re-embedding. |
| **Hybrid Retrieval** | [`src/retriever.py`](src/retriever.py) | Retrieves top candidates from ChromaDB (`n_results=12`), filters by `SIMILARITY_THRESHOLD=0.35`, re-ranks using semantic + lexical overlap (boosting error codes and numeric tokens), and returns `TOP_K=4`. |
| **Strict Grounded LLM** | [`src/rag_pipeline.py`](src/rag_pipeline.py) | Calls `client.interactions.create(model="gemini-3.5-flash-lite")` with structured JSON output, strict grounding rules, verified source mapping, and exact `[not found]` abstention. |
| **Environment Config** | [`src/config.py`](src/config.py) | Loads `GOOGLE_API_KEY`, models, paths, and thresholds from `.env` via `python-dotenv` (no hardcoded secrets; `.env` is gitignored). |

---

## 3. Assessment Questions, Expected vs. Actual Outputs & Sources

All five official assessment questions were executed live against the persisted 50-page TitanCloud SRE Runbook index via `python3 scripts/evaluate.py` (saved in [`submission/evaluation_results.json`](submission/evaluation_results.json)):

| Q# | Assessment Question | Expected Answer | Actual Generated Answer | Source References | Status |
|---|---|---|---|---|---|
| **Q1** | What exact service-credit percentage is owed to enterprise customers if monthly cluster uptime falls to 99.2%? | **25% service credit** (Page 9, Section 2.3: 99.00% to 99.49% uptime tier) | If monthly uptime drops to 99.2%, enterprise customers are owed a **25% service credit** applied against their monthly cluster invoice. | `Page 9 (page_9_chunk_0)`, `Page 9 (page_9_chunk_1)` | PASS |
| **Q2** | When error code `ERR_PG_REPLICA_LAG` is triggered, what is the maximum replication-lag threshold, in seconds, before automatic failover begins? | **45 seconds** (Page 22, Section 5.4) | The maximum permitted replication lag threshold is strictly **45 seconds**. | `Page 22 (page_22_chunk_0)` | PASS |
| **Q3** | What is TitanCloud's current stock ticker price on the NASDAQ exchange? | `[not found]` (Out-of-scope; not in PDF) | `[not found]` | `[]` | PASS |
| **Q4** | How many minutes does the L1 On-Call Engineer have to acknowledge a Severity-1 (P0) alert before it is escalated to the VP of Infrastructure? | **15 minutes total** (5 minutes for L1 acknowledgement before paging L2, escalating to VP of Infrastructure at 15 minutes total — Page 41, Section 9.1) | The L1 On-Call Engineer has a maximum of **5 minutes** to acknowledge the alert, and if it remains unacknowledged for **15 minutes total**, it automatically escalates to the VP of Infrastructure. | `Page 41 (page_41_chunk_0)`, `Page 41 (page_41_chunk_1)` | PASS |
| **Q5** | What is the approved procedure for replacing a cracked screen on a company-issued iPhone 15? | `[not found]` (Out-of-scope; not in PDF) | `[not found]` | `[]` | PASS |

---

## 4. Screenshot of Project Execution Output

![Execution Output Screenshot](assets/execution_output.png)

---

## 5. Project Structure

```text
GEN_AI-BIWEEK/
├── .env.example                 # Environment variable template
├── .gitignore                   # Excludes .env, caches, and local chroma_db binary files
├── README.md                    # Architecture, implementation, and Q1-Q5 evaluation report
├── SUBMISSION.md                # Ready-to-submit portal responses
├── requirements.txt             # Project dependencies
├── main.py                      # Required answer(question: str) -> dict entrypoint + CLI
├── app.py                       # Interactive Streamlit SRE Runbook Assistant UI
├── data/
│   └── titancloud_sre_incident_runbook_50p.pdf
├── chroma_db/
│   └── .gitkeep                 # Persisted ChromaDB directory (auto-populated on ingest)
├── assets/
│   ├── rag_architecture.png     # System architecture diagram
│   └── execution_output.png     # Live CLI evaluation screenshot
├── src/
│   ├── __init__.py
│   ├── config.py                # Env configuration loader
│   ├── pdf_loader.py            # PyMuPDF page extractor + SHA-256 hashing
│   ├── chunker.py               # Overlapping chunker with chunk_id metadata
│   ├── embeddings.py            # Google Gemini embedding client with retry handling
│   ├── vector_store.py          # ChromaDB PersistentClient & manifest cache
│   ├── retriever.py             # Hybrid dense + lexical retriever
│   └── rag_pipeline.py          # Strict grounding pipeline + answer()
├── scripts/
│   ├── ingest.py                # Standalone ingestion & persistence script
│   ├── evaluate.py              # Automated Q1-Q5 evaluation runner
│   └── generate_assets.py       # Architecture & screenshot asset generator
├── submission/
│   └── evaluation_results.json  # Machine-readable Q1-Q5 evaluation output
└── tests/
    └── test_rag.py              # 8 unit & integration tests (pytest)
```

---

## 6. Setup & Execution Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY
```

### 3. Ingest & Persist ChromaDB
```bash
python3 scripts/ingest.py
```
Running `scripts/ingest.py` a second time confirms persistence (`Loaded from Persisted Cache`) without regenerating embeddings.

### 4. Run All 5 Assessment Questions
```bash
python3 scripts/evaluate.py
```

### 5. Run the Test Suite
```bash
python3 -m pytest -v
```

### 6. Use CLI, Python API, or Streamlit UI
```bash
# Single question (JSON output matching required schema)
python3 main.py --json "What exact service-credit percentage is owed to enterprise customers if monthly cluster uptime falls to 99.2%?"

# Interactive CLI
python3 main.py

# Interactive Web UI
streamlit run app.py
```

```python
from main import answer

res = answer("When error code ERR_PG_REPLICA_LAG is triggered, what is the maximum replication-lag threshold, in seconds, before automatic failover begins?")
print(res)
# {"answer": "...", "sources": ["Page 22 (page_22_chunk_0)"]}
```
