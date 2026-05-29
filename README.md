# Azure RAG Indexer — PDF Smart Indexer

An end-to-end Python ETL pipeline that ingests engineering PDF documents from **Azure Blob Storage**, extracts their content (including complex geological tables) using **Azure Document Intelligence**, chunks the output intelligently with a Markdown-aware splitter, and indexes the resulting vectors into **Azure AI Search** for hybrid RAG (Retrieval-Augmented Generation) queries.

---

## Why this pipeline exists

Standard PDF text extraction destroys tabular data. A typical character-based splitter will cut across table rows, mixing column values from different rows in the same chunk — making the data useless for an LLM to reason over.

This pipeline solves that with a two-stage transform:

1. **Azure Document Intelligence `prebuilt-layout`** reads the PDF's visual structure and outputs the entire document — prose, headings, *and* tables — as clean **GitHub-Flavoured Markdown**.
2. **LangChain `MarkdownHeaderTextSplitter`** splits only at heading boundaries (`#`, `##`, `###`), so a table block is always kept whole inside a single chunk alongside its parent section heading.

---

## Architecture

```
┌─────────────────────────────┐
│   Azure Blob Storage        │  ← your PDF documents live here
│   (container of PDFs)       │
└────────────┬────────────────┘
             │ read-only SAS URL (2 h expiry)
             ▼
┌─────────────────────────────┐
│  Azure Document Intelligence│  ← prebuilt-layout model
│  output_content_format=     │    understands table geometry
│  MARKDOWN                   │
└────────────┬────────────────┘
             │ full document as Markdown string
             ▼
┌─────────────────────────────┐
│  MarkdownHeaderTextSplitter │  ← splits on #  ##  ###
│  (LangChain)                │    tables are NEVER split
│  strip_headers=False        │    headings kept for context
└────────────┬────────────────┘
             │ list of Markdown chunks
             ▼
┌─────────────────────────────┐
│  Azure OpenAI Embeddings    │  ← text-embedding-ada-002
│                             │    (or any deployment you set)
└────────────┬────────────────┘
             │ 1536-dim float vectors
             ▼
┌─────────────────────────────┐
│  Azure AI Search            │  ← HNSW vector index
│  (hybrid keyword + vector)  │    auto-created on first run
└─────────────────────────────┘
```

---

## Project structure

```
azure-rag-indexer/
├── .env.example          ← credential template (never commit .env)
├── requirements.txt      ← all Python dependencies with minimum versions
├── config.py             ← loads and validates all environment variables
└── pdf_smart_indexer.py  ← the main ETL script
```

### File responsibilities

| File | Role |
|---|---|
| `.env.example` | Template listing every required environment variable with placeholder values. Copy to `.env` and fill in your credentials. |
| `requirements.txt` | Pins the Azure SDK, OpenAI, LangChain, and dotenv packages. |
| `config.py` | Reads variables from `.env` via `python-dotenv`. Raises a clear `ValueError` at startup if any required variable is missing — failures surface immediately, not deep in the pipeline. Also exposes optional tuning constants (`CHUNK_SIZE`, `UPLOAD_BATCH_SIZE`). |
| `pdf_smart_indexer.py` | Contains five focused functions (`ensure_search_index`, `iter_blob_sas_urls`, `extract_markdown`, `chunk_markdown`, `upload_chunks_to_search`) wired together by the `run_pipeline()` orchestrator. |

---

## Prerequisites

| Service | What it's used for |
|---|---|
| Azure Storage Account | Stores the source PDF files in a Blob container |
| Azure Document Intelligence (Form Recognizer) | Converts PDFs to structured Markdown |
| Azure AI Search | Stores and serves the vector + keyword index |
| Azure OpenAI | Generates embeddings for each chunk |

You need **Contributor** (or equivalent) access to all four services.

---

## Setup

### 1. Clone / copy the project

```bash
cd azure-rag-indexer
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure credentials

Copy the example file and fill in your real values:

```bash
copy .env.example .env   # Windows
# cp .env.example .env   # macOS / Linux
```

Open `.env` and populate every variable:

```dotenv
# Azure Blob Storage
AZURE_BLOB_CONN_STR="DefaultEndpointsProtocol=https;AccountName=...;AccountKey=...;EndpointSuffix=core.windows.net"
BLOB_CONTAINER_NAME="your-pdf-container"

# Azure Document Intelligence
AZURE_DOC_INTEL_ENDPOINT="https://<resource>.cognitiveservices.azure.com/"
AZURE_DOC_INTEL_KEY="<key>"

# Azure AI Search
AZURE_SEARCH_ENDPOINT="https://<service>.search.windows.net"
AZURE_SEARCH_KEY="<admin-key>"
AZURE_SEARCH_INDEX_NAME="oilgas-docs-index"

# Azure OpenAI
AZURE_OPENAI_ENDPOINT="https://<resource>.openai.azure.com/"
AZURE_OPENAI_KEY="<key>"
EMBEDDING_DEPLOYMENT="text-embedding-ada-002"
```

> **Security note:** `.env` contains secrets. It is already listed in `.gitignore` conventions — never commit it to source control.

### 5. Upload your PDFs to Blob Storage

Place all engineering PDF documents into the container specified by `BLOB_CONTAINER_NAME`. Nested folders (virtual directories) are supported — blob names are base64-encoded in the search index key, so any path is safe.

---

## Running the pipeline

```bash
python pdf_smart_indexer.py
```

Sample console output:

```
2026-05-28 19:45:01 [INFO] ============================================================
2026-05-28 19:45:01 [INFO] PDF Smart Indexer  –  starting pipeline
2026-05-28 19:45:01 [INFO] ============================================================
2026-05-28 19:45:02 [INFO] Search index 'oilgas-docs-index' already exists – skipping creation.
2026-05-28 19:45:02 [INFO] Scanning container 'engineering-docs' for blobs…
2026-05-28 19:45:03 [INFO] Found 12 blob(s).
2026-05-28 19:45:03 [INFO] ------------------------------------------------------------
2026-05-28 19:45:03 [INFO] Processing blob: well-reports/XY-07_pressure_analysis.pdf
2026-05-28 19:45:04 [INFO]   [Doc Intel] Analysing 'well-reports/XY-07_pressure_analysis.pdf'…
2026-05-28 19:45:18 [INFO]   [Doc Intel] Done. Extracted 48,302 characters of Markdown.
2026-05-28 19:45:18 [INFO]   [Chunker] 'well-reports/XY-07_pressure_analysis.pdf' → 34 chunk(s) after Markdown splitting.
2026-05-28 19:45:18 [INFO]   [Embed] Vectorising chunk 0 of 'well-reports/XY-07_pressure_analysis.pdf'…
...
2026-05-28 19:46:55 [INFO]   [Search] Uploaded 34 document(s) for 'well-reports/XY-07_pressure_analysis.pdf'.
...
2026-05-28 19:58:10 [INFO] ============================================================
2026-05-28 19:58:10 [INFO] Pipeline complete.  Processed: 12 blob(s)  |  Failed: 0 blob(s).
2026-05-28 19:58:10 [INFO] ============================================================
```

The pipeline is **idempotent** — re-running it will overwrite existing documents in the index with refreshed content (Azure Search `upload_documents` uses upsert semantics).

---

## Optional tuning

These variables can be added to your `.env` to override defaults:

| Variable | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | `2000` | Maximum characters per chunk (soft limit via a secondary splitter if needed) |
| `CHUNK_OVERLAP` | `200` | Overlap in characters between adjacent chunks |
| `UPLOAD_BATCH_SIZE` | `100` | Documents per Azure Search upload call (max 1 000) |

To switch to `text-embedding-3-large` (3 072 dimensions), update `EMBEDDING_DEPLOYMENT` in `.env` **and** change `EMBEDDING_DIMENSIONS = 1536` to `3072` in `pdf_smart_indexer.py` before creating the index for the first time.

---

## Azure AI Search index schema

The index is created automatically on first run with this schema:

| Field | Type | Notes |
|---|---|---|
| `id` | `String` (key) | `base64url(filename)_chunkIndex` — URL-safe, unique |
| `filename` | `String` | Original blob name, filterable / facetable |
| `content` | `String` | Markdown chunk text, full-text searchable (en.microsoft analyser) |
| `content_vector` | `Collection(Single)` | 1 536-dim HNSW vector for semantic / hybrid search |

---

## Error handling

- A missing or misconfigured environment variable raises a `ValueError` before any network call is made.
- If a single PDF fails (corrupt file, network timeout, Document Intelligence quota), the error is logged with a full traceback and the pipeline continues with the remaining blobs.
- Embedding calls include one automatic retry with a 5-second back-off to handle transient throttling.
- The final log line reports how many blobs succeeded and how many failed.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ValueError: Required environment variable '...' is missing` | `.env` not found or variable typo | Confirm `.env` exists in the same folder and all keys match `.env.example` exactly |
| `ResourceNotFoundError` on Blob | Wrong container name or blob path | Check `BLOB_CONTAINER_NAME` and that PDFs are actually uploaded |
| `AuthenticationError` on Doc Intel | Invalid key or endpoint | Re-copy the key from Azure Portal → Document Intelligence → Keys and Endpoint |
| Empty Markdown extracted | Scanned / image-only PDF with no OCR | Document Intelligence handles OCR automatically with `prebuilt-layout`; ensure the resource tier is S0 or higher |
| Index dimension mismatch | Switched embedding model after index was created | Delete the index in Azure Portal and re-run to recreate it with the correct dimension |
