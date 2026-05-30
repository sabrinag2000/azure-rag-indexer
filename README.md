# Azure RAG Indexer

Reads **PDF** and **CSV** files from Azure Blob Storage, processes them, and indexes them into Azure AI Search for RAG queries.

## How to run

```bash
python main.py
```

## Pipeline files

| Step | File | What it does |
|------|------|--------------|
| 1 | `01_read_blob.py` | Lists blobs, downloads files, orchestrates steps 2–4 |
| 2 | `02_pre_process.py` | Prepares PDF/CSV data (tables, figure hints) |
| 3 | `03_doc_intelligence_process.py` | Extracts content (Doc Intel for PDF) and chunks it |
| 4 | `04_ai_search.py` | Embeds chunks and uploads to Azure AI Search |
| — | **`main.py`** | **Entry point — run this** |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file with your Azure credentials (see `config.py` for required variables).

Upload PDF/CSV files to your blob container. Optionally set blob metadata: `year`, `well_id`, `doc_type`, `rig_location`.

## Notes

- `.env` contains secrets — do not commit it.
- Re-running updates existing index documents (upsert).
- If you change the embedding model, recreate the search index.
