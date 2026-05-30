"""
Azure OpenAI embedding + Azure AI Search indexing step.
"""

import base64
import logging
import time
from typing import Generator

from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SearchableField,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)
from openai import AzureOpenAI

import config


log = logging.getLogger(__name__)

EMBEDDING_DIMENSIONS = 1536
METADATA_KEYS = ("year", "well_id", "doc_type", "rig_location")


class AISearchIndexer:
    """Create index (if needed), embed text, and upload chunk documents."""

    def __init__(
        self,
        openai_client: AzureOpenAI,
        search_client: SearchClient,
        search_index_client: SearchIndexClient,
    ):
        self.openai_client = openai_client
        self.search_client = search_client
        self.search_index_client = search_index_client

    def ensure_search_index(self) -> None:
        # Idempotent create: safe to run every execution.
        if config.AZURE_SEARCH_INDEX_NAME in [index.name for index in self.search_index_client.list_indexes()]:
            log.info("Search index '%s' already exists – skipping creation.", config.AZURE_SEARCH_INDEX_NAME)
            return
        log.info("Creating search index '%s'…", config.AZURE_SEARCH_INDEX_NAME)
        self.search_index_client.create_index(
            SearchIndex(
                name=config.AZURE_SEARCH_INDEX_NAME,
                fields=self._build_search_fields(),
                vector_search=VectorSearch(
                    algorithms=[HnswAlgorithmConfiguration(name="hnsw-config")],
                    profiles=[
                        VectorSearchProfile(
                            name="vector-profile",
                            algorithm_configuration_name="hnsw-config",
                        )
                    ],
                ),
            )
        )
        log.info("Index created successfully.")

    def upload_chunks(self, chunks: list[dict]) -> None:
        if not chunks:
            return

        # Embed in batches to stay under request size/rate limits.
        documents: list[dict] = []
        for batch_chunks in self._batched(chunks, config.EMBED_BATCH_SIZE):
            vectors = self._embed_texts([chunk["content"] for chunk in batch_chunks])
            documents.extend(self._chunk_to_document(chunk, vector) for chunk, vector in zip(batch_chunks, vectors))

        log.info(
            "  [Embed] Vectorised %d chunk(s) for '%s'.",
            len(chunks),
            chunks[0]["filename"],
        )

        # Upload in bounded batches for stable Search API behavior.
        total_uploaded = 0
        for batch in self._batched(documents, config.UPLOAD_BATCH_SIZE):
            result = self.search_client.upload_documents(documents=batch)
            succeeded = sum(1 for item in result if item.succeeded)
            total_uploaded += succeeded
            failed = len(result) - succeeded
            if failed:
                log.warning("  [Search] %d document(s) failed to upload in this batch.", failed)

        log.info("  [Search] Uploaded %d document(s) for '%s'.", total_uploaded, chunks[0]["filename"])

    def _build_search_fields(self) -> list:
        # Keep schema aligned with original monolith for backward-compatible queries/filters.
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

    def _safe_id(self, filename: str, chunk_index: int) -> str:
        # URL-safe deterministic ID prevents collisions across reruns.
        return base64.urlsafe_b64encode(filename.encode()).decode().rstrip("=") + f"_{chunk_index}"

    def _batched(self, items: list, size: int) -> Generator[list, None, None]:
        for index in range(0, len(items), size):
            yield items[index : index + size]

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        # Lightweight retry handles transient OpenAI network/service errors.
        for attempt in range(1, 3):
            try:
                response = self.openai_client.embeddings.create(
                    input=texts,
                    model=config.EMBEDDING_DEPLOYMENT,
                )
                return [item.embedding for item in response.data]
            except Exception as exc:
                if attempt == 2:
                    raise
                log.warning("  [Embed] Attempt %d failed (%s). Retrying in 5 s…", attempt, exc)
                time.sleep(5)
        raise RuntimeError("Embedding failed after retries.")

    def _chunk_to_document(self, chunk: dict, vector: list[float]) -> dict:
        # Preserve metadata fields for Search filtering/faceting.
        return {
            "id": self._safe_id(chunk["filename"], chunk["chunk_index"]),
            "filename": chunk["filename"],
            "content": chunk["content"],
            "content_vector": vector,
            **{key: chunk.get(key) for key in METADATA_KEYS},
        }
