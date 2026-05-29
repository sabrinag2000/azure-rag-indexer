"""
ETL pipeline: Azure Blob PDFs -> Document Intelligence -> Azure AI Search.

Flow per PDF:
  1. Extract   – list blobs, read metadata, download PDF bytes (connection string)
  2. Transform – Doc Intelligence (Markdown) -> MarkdownHeaderTextSplitter
  3. Load      – batch embeddings (OpenAI) -> upload to Search index

Run:  python pdf_smart_indexer.py
"""

import base64
import logging
import sys
import time
from typing import Generator

from azure.storage.blob import BlobServiceClient
from azure.core.credentials import AzureKeyCredential
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import DocumentContentFormat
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
)
from openai import AzureOpenAI
from langchain_text_splitters import MarkdownHeaderTextSplitter

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

EMBEDDING_DIMENSIONS = 1536
METADATA_KEYS = ("year", "well_id", "doc_type", "rig_location")
HEADERS_TO_SPLIT_ON = [("#", "H1"), ("##", "H2"), ("###", "H3")]


def _safe_id(filename: str, chunk_index: int) -> str:
    return base64.urlsafe_b64encode(filename.encode()).decode().rstrip("=") + f"_{chunk_index}"


def _batched(items: list, size: int) -> Generator[list, None, None]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def parse_metadata(blob_meta: dict) -> dict:
    """Pass blob metadata through as strings (year stays a string)."""
    return {k: blob_meta.get(k) for k in METADATA_KEYS}


def build_search_fields() -> list:
    return [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True, filterable=True),
        SimpleField(name="filename", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SearchableField(name="content", type=SearchFieldDataType.String, analyzer_name="en.microsoft"),
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=EMBEDDING_DIMENSIONS,
            vector_search_profile_name="vector-profile",
        ),
        SimpleField(name="year", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="well_id", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="doc_type", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="rig_location", type=SearchFieldDataType.String, filterable=True, facetable=True),
    ]


def ensure_search_index(index_client: SearchIndexClient) -> None:
    """Create the index on first run; skip if it already exists."""
    if config.AZURE_SEARCH_INDEX_NAME in [i.name for i in index_client.list_indexes()]:
        log.info("Search index '%s' already exists – skipping creation.", config.AZURE_SEARCH_INDEX_NAME)
        return
    log.info("Creating search index '%s'…", config.AZURE_SEARCH_INDEX_NAME)
    index_client.create_index(
        SearchIndex(
            name=config.AZURE_SEARCH_INDEX_NAME,
            fields=build_search_fields(),
            vector_search=VectorSearch(
                algorithms=[HnswAlgorithmConfiguration(name="hnsw-config")],
                profiles=[VectorSearchProfile(name="vector-profile", algorithm_configuration_name="hnsw-config")],
            ),
        )
    )
    log.info("Index created successfully.")


def iter_blobs(blob_service: BlobServiceClient) -> Generator[tuple[str, dict], None, None]:
    container = blob_service.get_container_client(config.BLOB_CONTAINER_NAME)
    log.info("Scanning container '%s' for blobs…", config.BLOB_CONTAINER_NAME)
    blobs = list(container.list_blobs(include=["metadata"]))
    log.info("Found %d blob(s).", len(blobs))
    for blob in blobs:
        yield blob.name, blob.metadata or {}


def download_blob_bytes(blob_service: BlobServiceClient, blob_name: str) -> bytes:
    container = blob_service.get_container_client(config.BLOB_CONTAINER_NAME)
    return container.download_blob(blob_name).readall()


def extract_markdown(
    doc_client: DocumentIntelligenceClient,
    pdf_bytes: bytes,
    blob_name: str,
) -> str:
    log.info("  [Doc Intel] Analysing '%s'…", blob_name)
    poller = doc_client.begin_analyze_document(
        model_id="prebuilt-layout",
        body=pdf_bytes,
        content_type="application/pdf",
        output_content_format=DocumentContentFormat.MARKDOWN,
    )
    text = poller.result().content or ""
    log.info("  [Doc Intel] Done. Extracted %d characters of Markdown.", len(text))
    return text


def _split_oversize_section(text: str, max_chars: int) -> list[str]:
    """Split a single oversized Markdown section on blank-line boundaries.

    A paragraph or table block (contiguous non-empty lines) is never broken
    mid-block.  If a single block alone exceeds max_chars it is kept whole
    and a warning is emitted by the caller.
    """
    paragraphs: list[str] = []
    current_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        if line.strip() == "":
            if current_lines:
                paragraphs.append("".join(current_lines))
                current_lines = []
        else:
            current_lines.append(line)
    if current_lines:
        paragraphs.append("".join(current_lines))

    sub_chunks: list[str] = []
    current_chunk: list[str] = []
    current_len = 0
    for para in paragraphs:
        para_len = len(para)
        if current_chunk and current_len + para_len + 1 > max_chars:
            sub_chunks.append("\n\n".join(current_chunk))
            current_chunk = []
            current_len = 0
        current_chunk.append(para)
        current_len += para_len + 1
    if current_chunk:
        sub_chunks.append("\n\n".join(current_chunk))
    return sub_chunks


def chunk_markdown(markdown_text: str, blob_name: str, blob_meta: dict) -> list[dict]:
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )
    meta = parse_metadata(blob_meta)
    raw_sections = [
        doc.page_content.strip()
        for doc in splitter.split_text(markdown_text)
        if doc.page_content.strip()
    ]

    final_texts: list[str] = []
    for section in raw_sections:
        if len(section) <= config.MAX_CHUNK_CHARS:
            final_texts.append(section)
        else:
            sub = _split_oversize_section(section, config.MAX_CHUNK_CHARS)
            for piece in sub:
                if len(piece) > config.MAX_CHUNK_CHARS:
                    log.warning(
                        "  [Chunker] '%s': single block (%d chars) exceeds MAX_CHUNK_CHARS=%d"
                        " — keeping whole to preserve table integrity.",
                        blob_name, len(piece), config.MAX_CHUNK_CHARS,
                    )
                final_texts.append(piece)

    chunks = [
        {"filename": blob_name, "content": text, "chunk_index": i, **meta}
        for i, text in enumerate(final_texts)
    ]
    log.info("  [Chunker] '%s' -> %d chunk(s) after Markdown splitting.", blob_name, len(chunks))
    return chunks


def embed_texts(openai_client: AzureOpenAI, texts: list[str]) -> list[list[float]]:
    for attempt in range(1, 3):
        try:
            resp = openai_client.embeddings.create(input=texts, model=config.EMBEDDING_DEPLOYMENT)
            return [d.embedding for d in resp.data]
        except Exception as exc:
            if attempt == 2:
                raise
            log.warning("  [Embed] Attempt %d failed (%s). Retrying in 5 s…", attempt, exc)
            time.sleep(5)
    raise RuntimeError("Embedding failed after retries.")


def _chunk_to_document(chunk: dict, vector: list[float]) -> dict:
    return {
        "id": _safe_id(chunk["filename"], chunk["chunk_index"]),
        "filename": chunk["filename"],
        "content": chunk["content"],
        "content_vector": vector,
        **{k: chunk.get(k) for k in METADATA_KEYS},
    }


def upload_chunks_to_search(
    chunks: list[dict],
    openai_client: AzureOpenAI,
    search_client: SearchClient,
) -> None:
    documents: list[dict] = []
    for batch_chunks in _batched(chunks, config.EMBED_BATCH_SIZE):
        vectors = embed_texts(openai_client, [c["content"] for c in batch_chunks])
        documents.extend(_chunk_to_document(c, v) for c, v in zip(batch_chunks, vectors))
    log.info(
        "  [Embed] Vectorised %d chunk(s) for '%s'.",
        len(chunks),
        chunks[0]["filename"] if chunks else "unknown",
    )

    total_uploaded = 0
    for batch in _batched(documents, config.UPLOAD_BATCH_SIZE):
        result = search_client.upload_documents(documents=batch)
        succeeded = sum(1 for r in result if r.succeeded)
        total_uploaded += succeeded
        failed = len(result) - succeeded
        if failed:
            log.warning("  [Search] %d document(s) failed to upload in this batch.", failed)

    log.info(
        "  [Search] Uploaded %d document(s) for '%s'.",
        total_uploaded,
        chunks[0]["filename"] if chunks else "unknown",
    )


def run_pipeline() -> None:
    log.info("=" * 60)
    log.info("PDF Smart Indexer  –  starting pipeline")
    log.info("=" * 60)

    search_cred = AzureKeyCredential(config.AZURE_SEARCH_KEY)
    blob_service = BlobServiceClient.from_connection_string(config.AZURE_BLOB_CONN_STR)
    doc_client = DocumentIntelligenceClient(
        endpoint=config.AZURE_DOC_INTEL_ENDPOINT,
        credential=AzureKeyCredential(config.AZURE_DOC_INTEL_KEY),
    )
    openai_client = AzureOpenAI(
        azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
        api_key=config.AZURE_OPENAI_KEY,
        api_version="2024-02-01",
    )
    search_client = SearchClient(
        endpoint=config.AZURE_SEARCH_ENDPOINT,
        index_name=config.AZURE_SEARCH_INDEX_NAME,
        credential=search_cred,
    )
    ensure_search_index(
        SearchIndexClient(endpoint=config.AZURE_SEARCH_ENDPOINT, credential=search_cred)
    )

    processed = failed = 0
    for blob_name, blob_meta in iter_blobs(blob_service):
        log.info("-" * 60)
        log.info("Processing blob: %s", blob_name)
        log.info(
            "  Metadata: year=%s  well_id=%s  doc_type=%s  rig_location=%s",
            *(blob_meta.get(k) for k in METADATA_KEYS),
        )
        try:
            pdf_bytes = download_blob_bytes(blob_service, blob_name)
            markdown = extract_markdown(doc_client, pdf_bytes, blob_name)
            if not markdown.strip():
                log.warning("  No content extracted from '%s'. Skipping.", blob_name)
                continue
            chunks = chunk_markdown(markdown, blob_name, blob_meta)
            if not chunks:
                log.warning("  No chunks produced for '%s'. Skipping.", blob_name)
                continue
            upload_chunks_to_search(chunks, openai_client, search_client)
            processed += 1
        except Exception as exc:
            log.error("  ERROR processing '%s': %s", blob_name, exc, exc_info=True)
            failed += 1

    log.info("=" * 60)
    log.info("Pipeline complete.  Processed: %d blob(s)  |  Failed: %d blob(s).", processed, failed)
    log.info("=" * 60)


if __name__ == "__main__":
    run_pipeline()
