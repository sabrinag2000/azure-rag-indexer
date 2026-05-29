"""
config.py
---------
Centralised configuration loader.  All values are read from environment
variables (populated from a .env file by python-dotenv).

Raises a clear ValueError at startup if any required variable is missing,
so failures surface immediately rather than deep inside the ETL pipeline.
"""

import os
from dotenv import load_dotenv

# Load .env from the same directory as this file (or any parent that contains one)
load_dotenv()


def _require(name: str) -> str:
    """Return the value of an env var, raising a descriptive error if absent."""
    value = os.getenv(name)
    if not value:
        raise ValueError(
            f"Required environment variable '{name}' is missing. "
            "Check your .env file against .env.example."
        )
    return value


# ── Azure Blob Storage ─────────────────────────────────────────────────────────
AZURE_BLOB_CONN_STR: str = _require("AZURE_BLOB_CONN_STR")
BLOB_CONTAINER_NAME: str = _require("BLOB_CONTAINER_NAME")

# ── Azure Document Intelligence ────────────────────────────────────────────────
AZURE_DOC_INTEL_ENDPOINT: str = _require("AZURE_DOC_INTEL_ENDPOINT")
AZURE_DOC_INTEL_KEY: str = _require("AZURE_DOC_INTEL_KEY")

# ── Azure AI Search ────────────────────────────────────────────────────────────
AZURE_SEARCH_ENDPOINT: str = _require("AZURE_SEARCH_ENDPOINT")
AZURE_SEARCH_KEY: str = _require("AZURE_SEARCH_KEY")
AZURE_SEARCH_INDEX_NAME: str = _require("AZURE_SEARCH_INDEX_NAME")

# ── Azure OpenAI ───────────────────────────────────────────────────────────────
AZURE_OPENAI_ENDPOINT: str = _require("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_KEY: str = _require("AZURE_OPENAI_KEY")
EMBEDDING_DEPLOYMENT: str = _require("EMBEDDING_DEPLOYMENT")

# ── Chunking tunables (safe defaults, override via .env if needed) ─────────────
# Maximum characters per chunk *after* Markdown header splitting.
# A second-pass size guard prevents runaway chunks from dense tables.
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "2000"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))

# How many chunks to upload to Azure Search in one batch (max 1 000 per API call)
UPLOAD_BATCH_SIZE: int = int(os.getenv("UPLOAD_BATCH_SIZE", "100"))

# Texts per Azure OpenAI embeddings API call
EMBED_BATCH_SIZE: int = int(os.getenv("EMBED_BATCH_SIZE", "16"))
