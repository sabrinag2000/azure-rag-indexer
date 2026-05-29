"""
pdf_smart_indexer.py
--------------------
End-to-end ETL pipeline:

  Azure Blob Storage (PDF)
      │
      ▼  SAS URL
  Azure Document Intelligence  ──prebuilt-layout──▶  Markdown text
      │
      ▼  MarkdownHeaderTextSplitter  (LangChain)
  Semantic chunks  (tables always kept whole, anchored to parent heading)
      │
      ▼  Azure OpenAI Embeddings
  Vectorised chunks
      │
      ▼  azure-search-documents  upload_documents()
  Azure AI Search index

Run:
    python pdf_smart_indexer.py
"""

import base64
import logging
import sys
import time
from datetime import datetime, timezone, timedelta
from typing import Generator

# ── Azure Blob Storage ─────────────────────────────────────────────────────────
from azure.storage.blob import (
    BlobServiceClient,
    BlobSasPermissions,
    generate_blob_sas,
)

# ── Azure Document Intelligence ────────────────────────────────────────────────
from azure.core.credentials import AzureKeyCredential
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest, ContentFormat

# ── Azure AI Search ────────────────────────────────────────────────────────────
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex,
    SearchField,
    SearchFieldDataType,
    SimpleField,
    SearchableField,
    VectorSearch,
    HnswAlgorithmConfiguration,
    VectorSearchProfile,
    SearchField as VectorField,
)

# ── OpenAI ─────────────────────────────────────────────────────────────────────
from openai import AzureOpenAI

# ── LangChain text splitters ───────────────────────────────────────────────────
from langchain_text_splitters import MarkdownHeaderTextSplitter

# ── Project config ─────────────────────────────────────────────────────────────
import config

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# Dimension produced by text-embedding-ada-002 (and most Azure OAI embedding models).
# Change to 3072 if you switch to text-embedding-3-large.
EMBEDDING_DIMENSIONS = 1536


# ══════════════════════════════════════════════════════════════════════════════
# Helper utilities
# ══════════════════════════════════════════════════════════════════════════════

def _safe_id(filename: str, chunk_index: int) -> str:
    """
    Build an Azure Search-safe document ID.

    Azure Search IDs must be URL-safe strings with no whitespace or special
    characters.  We base64-url-encode the filename so any path separators,
    spaces, or Unicode chars are safely encoded, then append the chunk index.
    """
    encoded = base64.urlsafe_b64encode(filename.encode()).decode().rstrip("=")
    return f"{encoded}_{chunk_index}"


def _batched(items: list, size: int) -> Generator[list, None, None]:
    """Yield successive fixed-size batches from *items*."""
    for i in range(0, len(items), size):
        yield items[i : i + size]


# ══════════════════════════════════════════════════════════════════════════════
# Step 0 – Ensure the Azure AI Search index exists
# ══════════════════════════════════════════════════════════════════════════════

def ensure_search_index() -> None:
    """
    Create the Azure AI Search index if it does not already exist.

    The schema defines:
      • id             – unique key (base64 filename + chunk index)
      • filename       – original PDF blob name
      • content        – Markdown chunk text (full-text searchable)
      • content_vector – 1536-dim embedding for vector/hybrid search
    """
    index_client = SearchIndexClient(
        endpoint=config.AZURE_SEARCH_ENDPOINT,
        credential=AzureKeyCredential(config.AZURE_SEARCH_KEY),
    )

    # Skip creation if already present
    existing = [idx.name for idx in index_client.list_indexes()]
    if config.AZURE_SEARCH_INDEX_NAME in existing:
        log.info("Search index '%s' already exists – skipping creation.", config.AZURE_SEARCH_INDEX_NAME)
        return

    log.info("Creating search index '%s'…", config.AZURE_SEARCH_INDEX_NAME)

    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name="hnsw-config")],
        profiles=[VectorSearchProfile(name="vector-profile", algorithm_configuration_name="hnsw-config")],
    )

    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True, filterable=True),
        SimpleField(name="filename", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SearchableField(name="content", type=SearchFieldDataType.String, analyzer_name="en.microsoft"),
        VectorField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=EMBEDDING_DIMENSIONS,
            vector_search_profile_name="vector-profile",
        ),
        # ── Blob metadata fields (filterable / facetable for query-time filtering) ──
        SimpleField(name="year",         type=SearchFieldDataType.Int32,  filterable=True, sortable=True),
        SimpleField(name="well_id",      type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="doc_type",     type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="rig_location", type=SearchFieldDataType.String, filterable=True, facetable=True),
    ]

    index = SearchIndex(
        name=config.AZURE_SEARCH_INDEX_NAME,
        fields=fields,
        vector_search=vector_search,
    )
    index_client.create_index(index)
    log.info("Index created successfully.")


# ══════════════════════════════════════════════════════════════════════════════
# Step 1 – Extract: enumerate blobs and generate SAS URLs
# ══════════════════════════════════════════════════════════════════════════════

def iter_blob_sas_urls() -> Generator[tuple[str, str, dict], None, None]:
    """
    Connect to the configured Blob container and yield
    (blob_name, sas_url, blob_meta) triples for every blob found.

    blob_meta is a plain dict[str, str] of the blob's user-defined metadata
    (year, well_id, doc_type, rig_location).  Missing keys return None later.

    The SAS token is valid for 2 hours – long enough for Document Intelligence
    to fetch the document asynchronously.
    """
    blob_service = BlobServiceClient.from_connection_string(config.AZURE_BLOB_CONN_STR)
    container_client = blob_service.get_container_client(config.BLOB_CONTAINER_NAME)

    # Parse the account name and key out of the connection string so we can
    # call generate_blob_sas() which needs them separately.
    conn_parts = dict(
        part.split("=", 1)
        for part in config.AZURE_BLOB_CONN_STR.split(";")
        if "=" in part
    )
    account_name = conn_parts.get("AccountName", "")
    account_key = conn_parts.get("AccountKey", "")

    log.info("Scanning container '%s' for blobs…", config.BLOB_CONTAINER_NAME)
    # include=["metadata"] populates blob.metadata with user-defined key/value pairs
    blobs = list(container_client.list_blobs(include=["metadata"]))
    log.info("Found %d blob(s).", len(blobs))

    expiry = datetime.now(timezone.utc) + timedelta(hours=2)

    for blob in blobs:
        blob_name: str = blob.name
        sas_token = generate_blob_sas(
            account_name=account_name,
            container_name=config.BLOB_CONTAINER_NAME,
            blob_name=blob_name,
            account_key=account_key,
            permission=BlobSasPermissions(read=True),
            expiry=expiry,
        )
        sas_url = (
            f"https://{account_name}.blob.core.windows.net"
            f"/{config.BLOB_CONTAINER_NAME}/{blob_name}?{sas_token}"
        )
        blob_meta: dict = blob.metadata or {}
        yield blob_name, sas_url, blob_meta


# ══════════════════════════════════════════════════════════════════════════════
# Step 2 – Transform: Document Intelligence → Markdown → Semantic chunks
# ══════════════════════════════════════════════════════════════════════════════

def extract_markdown(sas_url: str, blob_name: str) -> str:
    """
    Send the PDF (via SAS URL) to Azure Document Intelligence using the
    prebuilt-layout model with Markdown output enabled.

    The SDK performs a long-running operation (polling); this call blocks
    until the result is ready.

    Returns the full document as a Markdown string.
    """
    doc_intel_client = DocumentIntelligenceClient(
        endpoint=config.AZURE_DOC_INTEL_ENDPOINT,
        credential=AzureKeyCredential(config.AZURE_DOC_INTEL_KEY),
    )

    log.info("  [Doc Intel] Analysing '%s'…", blob_name)

    # CRITICAL: output_content_format=ContentFormat.MARKDOWN instructs the API
    # to render tables, headings, and paragraphs as proper Markdown rather than
    # as a flat text string – this is the key to table-safe chunking.
    poller = doc_intel_client.begin_analyze_document(
        model_id="prebuilt-layout",
        analyze_request=AnalyzeDocumentRequest(url_source=sas_url),
        output_content_format=ContentFormat.MARKDOWN,
    )

    result = poller.result()
    markdown_text: str = result.content or ""

    log.info(
        "  [Doc Intel] Done. Extracted %d characters of Markdown.",
        len(markdown_text),
    )
    return markdown_text


def chunk_markdown(markdown_text: str, blob_name: str, blob_meta: dict) -> list[dict]:
    """
    Split the Markdown document into semantic chunks using LangChain's
    MarkdownHeaderTextSplitter.

    Strategy
    --------
    • Split on H1 (#), H2 (##), H3 (###) boundaries so that each chunk
      belongs to exactly one logical section.
    • Because the splitter honours Markdown structure, a table row that
      spans multiple lines will never be cut in the middle – the entire
      table travels with its parent heading.
    • The header metadata returned by the splitter is prepended back to the
      chunk content so the chunk is self-contained for embedding quality.
    • Blob metadata (year, well_id, doc_type, rig_location) is stamped onto
      every chunk so it flows through to the Search index as filter fields.

    Returns a list of dicts with content, chunk_index, and all metadata fields.
    """
    headers_to_split_on = [
        ("#", "H1"),
        ("##", "H2"),
        ("###", "H3"),
    ]

    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        # Keep the header lines inside the chunk content so embeddings
        # capture topical context (e.g. "Formation Pressures > Well XY-07").
        strip_headers=False,
    )

    raw_chunks = splitter.split_text(markdown_text)

    # Cast year to int; blob metadata values are always strings.
    # If the field is absent or non-numeric, store None (Search accepts null).
    raw_year = blob_meta.get("year")
    try:
        year_value: int | None = int(raw_year) if raw_year else None
    except (ValueError, TypeError):
        year_value = None

    chunks: list[dict] = []
    for idx, doc in enumerate(raw_chunks):
        # doc.page_content is the Markdown text of this chunk (including its header).
        # doc.metadata contains {"H1": "...", "H2": "...", ...} for breadcrumb context.
        chunk_text = doc.page_content.strip()
        if not chunk_text:
            continue

        chunks.append(
            {
                "filename":     blob_name,
                "content":      chunk_text,
                "chunk_index":  idx,
                "year":         year_value,
                "well_id":      blob_meta.get("well_id"),
                "doc_type":     blob_meta.get("doc_type"),
                "rig_location": blob_meta.get("rig_location"),
            }
        )

    log.info(
        "  [Chunker] '%s' → %d chunk(s) after Markdown splitting.",
        blob_name,
        len(chunks),
    )
    return chunks


# ══════════════════════════════════════════════════════════════════════════════
# Step 3 – Vectorise & Load
# ══════════════════════════════════════════════════════════════════════════════

def get_embedding(text: str, openai_client: AzureOpenAI) -> list[float]:
    """
    Generate a vector embedding for *text* using Azure OpenAI.

    Retries once on transient failures with a short back-off to handle
    intermittent throttling gracefully.
    """
    for attempt in range(1, 3):
        try:
            response = openai_client.embeddings.create(
                input=text,
                model=config.EMBEDDING_DEPLOYMENT,
            )
            return response.data[0].embedding
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                raise
            log.warning("  [Embed] Attempt %d failed (%s). Retrying in 5 s…", attempt, exc)
            time.sleep(5)
    # Unreachable, but satisfies type checkers
    raise RuntimeError("Embedding failed after retries.")


def upload_chunks_to_search(
    chunks: list[dict],
    openai_client: AzureOpenAI,
    search_client: SearchClient,
) -> None:
    """
    Embed each chunk and upload it to Azure AI Search in batches.

    Each document uploaded has:
      id             – URL-safe unique key  (base64(filename) + "_" + chunk_index)
      filename       – original PDF blob name
      content        – the raw Markdown chunk text
      content_vector – 1536-dim float array
    """
    documents: list[dict] = []

    for chunk in chunks:
        log.info(
            "  [Embed] Vectorising chunk %d of '%s'…",
            chunk["chunk_index"],
            chunk["filename"],
        )
        vector = get_embedding(chunk["content"], openai_client)

        documents.append(
            {
                "id":             _safe_id(chunk["filename"], chunk["chunk_index"]),
                "filename":       chunk["filename"],
                "content":        chunk["content"],
                "content_vector": vector,
                "year":           chunk.get("year"),
                "well_id":        chunk.get("well_id"),
                "doc_type":       chunk.get("doc_type"),
                "rig_location":   chunk.get("rig_location"),
            }
        )

    # Upload in batches to stay well within the 1 000-document API limit.
    total_uploaded = 0
    for batch in _batched(documents, config.UPLOAD_BATCH_SIZE):
        result = search_client.upload_documents(documents=batch)
        succeeded = sum(1 for r in result if r.succeeded)
        failed = len(result) - succeeded
        total_uploaded += succeeded
        if failed:
            log.warning("  [Search] %d document(s) failed to upload in this batch.", failed)

    log.info(
        "  [Search] Uploaded %d document(s) for '%s'.",
        total_uploaded,
        chunks[0]["filename"] if chunks else "unknown",
    )


# ══════════════════════════════════════════════════════════════════════════════
# Orchestrator
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline() -> None:
    """
    Orchestrate the full ETL pipeline across all blobs in the container.

    Order of operations
    -------------------
    1. Ensure the Azure AI Search index exists (create if needed).
    2. Iterate over every blob, generating a short-lived SAS URL.
    3. Send each PDF to Document Intelligence → receive Markdown.
    4. Split the Markdown into semantic, table-safe chunks.
    5. Embed each chunk with Azure OpenAI.
    6. Batch-upload to Azure AI Search.
    """
    log.info("=" * 60)
    log.info("PDF Smart Indexer  –  starting pipeline")
    log.info("=" * 60)

    # ── Initialise shared clients (created once, reused for all blobs) ─────────
    openai_client = AzureOpenAI(
        azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
        api_key=config.AZURE_OPENAI_KEY,
        api_version="2024-02-01",
    )

    search_client = SearchClient(
        endpoint=config.AZURE_SEARCH_ENDPOINT,
        index_name=config.AZURE_SEARCH_INDEX_NAME,
        credential=AzureKeyCredential(config.AZURE_SEARCH_KEY),
    )

    # ── Step 0: guarantee the index schema is in place ─────────────────────────
    ensure_search_index()

    # ── Steps 1-3: process each blob ───────────────────────────────────────────
    processed = 0
    failed = 0

    for blob_name, sas_url, blob_meta in iter_blob_sas_urls():
        log.info("-" * 60)
        log.info("Processing blob: %s", blob_name)
        log.info(
            "  Metadata: year=%s  well_id=%s  doc_type=%s  rig_location=%s",
            blob_meta.get("year"), blob_meta.get("well_id"),
            blob_meta.get("doc_type"), blob_meta.get("rig_location"),
        )

        try:
            # Step 1: Extract – already done by iter_blob_sas_urls (SAS URL ready)

            # Step 2a: Document Intelligence → Markdown
            markdown_text = extract_markdown(sas_url, blob_name)

            if not markdown_text.strip():
                log.warning("  No content extracted from '%s'. Skipping.", blob_name)
                continue

            # Step 2b: Markdown → semantic chunks (metadata propagated to every chunk)
            chunks = chunk_markdown(markdown_text, blob_name, blob_meta)

            if not chunks:
                log.warning("  No chunks produced for '%s'. Skipping.", blob_name)
                continue

            # Step 3: Embed + upload
            upload_chunks_to_search(chunks, openai_client, search_client)

            processed += 1

        except Exception as exc:  # noqa: BLE001
            log.error("  ERROR processing '%s': %s", blob_name, exc, exc_info=True)
            failed += 1
            # Continue with the next blob rather than aborting the whole run.

    log.info("=" * 60)
    log.info(
        "Pipeline complete.  Processed: %d blob(s)  |  Failed: %d blob(s).",
        processed,
        failed,
    )
    log.info("=" * 60)


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    run_pipeline()
