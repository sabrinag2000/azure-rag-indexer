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
            "Check your .env file."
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
# Embedding token-limit safety guard applied after Markdown header splitting.
# Sections exceeding this are sub-split on paragraph boundaries; tables are never split.
# 8 000 chars sits safely below text-embedding-ada-002's 8 191-token hard cap.
MAX_CHUNK_CHARS: int = int(os.getenv("MAX_CHUNK_CHARS", "8000"))

# How many chunks to upload to Azure Search in one batch (max 1 000 per API call)
UPLOAD_BATCH_SIZE: int = int(os.getenv("UPLOAD_BATCH_SIZE", "100"))

# Texts per Azure OpenAI embeddings API call
EMBED_BATCH_SIZE: int = int(os.getenv("EMBED_BATCH_SIZE", "16"))
