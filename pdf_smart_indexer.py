"""ETL: Blob PDFs -> Doc Intelligence (Markdown) -> chunk -> embed -> Azure AI Search."""

import base64
import logging
import sys
import time
from datetime import datetime, timezone, timedelta
from typing import Generator

from azure.storage.blob import BlobServiceClient, BlobSasPermissions, generate_blob_sas
from azure.core.credentials import AzureKeyCredential
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest, ContentFormat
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
SAS_EXPIRY_HOURS = 2


def _safe_id(filename: str, chunk_index: int) -> str:
    return base64.urlsafe_b64encode(filename.encode()).decode().rstrip("=") + f"_{chunk_index}"


def _batched(items: list, size: int) -> Generator[list, None, None]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _conn_parts() -> dict[str, str]:
    return dict(part.split("=", 1) for part in config.AZURE_BLOB_CONN_STR.split(";") if "=" in part)


def parse_metadata(blob_meta: dict) -> dict:
    raw_year = blob_meta.get("year")
    try:
        year = int(raw_year) if raw_year else None
    except (ValueError, TypeError):
        year = None
    return {"year": year, **{k: blob_meta.get(k) for k in METADATA_KEYS if k != "year"}}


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
        SimpleField(name="year", type=SearchFieldDataType.Int32, filterable=True, sortable=True),
        SimpleField(name="well_id", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="doc_type", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="rig_location", type=SearchFieldDataType.String, filterable=True, facetable=True),
    ]


def ensure_search_index(index_client: SearchIndexClient) -> None:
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


def iter_blob_sas_urls(blob_service: BlobServiceClient) -> Generator[tuple[str, str, dict], None, None]:
    container = blob_service.get_container_client(config.BLOB_CONTAINER_NAME)
    parts = _conn_parts()
    account_name, account_key = parts.get("AccountName", ""), parts.get("AccountKey", "")
    log.info("Scanning container '%s' for blobs…", config.BLOB_CONTAINER_NAME)
    blobs = list(container.list_blobs(include=["metadata"]))
    log.info("Found %d blob(s).", len(blobs))
    expiry = datetime.now(timezone.utc) + timedelta(hours=SAS_EXPIRY_HOURS)
    for blob in blobs:
        token = generate_blob_sas(
            account_name=account_name,
            container_name=config.BLOB_CONTAINER_NAME,
            blob_name=blob.name,
            account_key=account_key,
            permission=BlobSasPermissions(read=True),
            expiry=expiry,
        )
        sas_url = (
            f"https://{account_name}.blob.core.windows.net"
            f"/{config.BLOB_CONTAINER_NAME}/{blob.name}?{token}"
        )
        yield blob.name, sas_url, blob.metadata or {}


def extract_markdown(doc_client: DocumentIntelligenceClient, sas_url: str, blob_name: str) -> str:
    log.info("  [Doc Intel] Analysing '%s'…", blob_name)
    poller = doc_client.begin_analyze_document(
        model_id="prebuilt-layout",
        analyze_request=AnalyzeDocumentRequest(url_source=sas_url),
        output_content_format=ContentFormat.MARKDOWN,
    )
    text = poller.result().content or ""
    log.info("  [Doc Intel] Done. Extracted %d characters of Markdown.", len(text))
    return text


def chunk_markdown(markdown_text: str, blob_name: str, blob_meta: dict) -> list[dict]:
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )
    meta = parse_metadata(blob_meta)
    chunks = [
        {"filename": blob_name, "content": doc.page_content.strip(), "chunk_index": i, **meta}
        for i, doc in enumerate(splitter.split_text(markdown_text))
        if doc.page_content.strip()
    ]
    log.info("  [Chunker] '%s' → %d chunk(s) after Markdown splitting.", blob_name, len(chunks))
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
    for blob_name, sas_url, blob_meta in iter_blob_sas_urls(blob_service):
        log.info("-" * 60)
        log.info("Processing blob: %s", blob_name)
        log.info(
            "  Metadata: year=%s  well_id=%s  doc_type=%s  rig_location=%s",
            *(blob_meta.get(k) for k in METADATA_KEYS),
        )
        try:
            markdown = extract_markdown(doc_client, sas_url, blob_name)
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
