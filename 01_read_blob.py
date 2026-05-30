"""
Step 1 — read blobs and orchestrate steps 02 → 03 → 04.

Run the pipeline via:  python main.py
"""

import importlib.util
import logging
import sys
from pathlib import Path
from typing import Generator

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.storage.blob import BlobServiceClient
from openai import AzureOpenAI

import config


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


def _load_class(module_filename: str, class_name: str):
    # These step files start with numbers (01/02/03/04), so standard imports are awkward.
    # Load by path to keep the explicit step naming convention the user requested.
    module_path = Path(__file__).with_name(module_filename)
    module_name = module_filename.replace(".py", "")
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module '{module_filename}'.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)


PreProcessor = _load_class("02_pre_process.py", "PreProcessor")
DocIntelligenceProcessor = _load_class("03_doc_intelligence_process.py", "DocIntelligenceProcessor")
AISearchIndexer = _load_class("04_ai_search.py", "AISearchIndexer")

METADATA_KEYS = ("year", "well_id", "doc_type", "rig_location")
SUPPORTED_EXTENSIONS = (".pdf", ".csv")


class BlobReader:
    """Read blob names/metadata and download bytes for a target container."""

    def __init__(self, blob_service: BlobServiceClient):
        self.blob_service = blob_service
        self.container = blob_service.get_container_client(config.BLOB_CONTAINER_NAME)

    def iter_blobs(self) -> Generator[tuple[str, dict], None, None]:
        # Include blob metadata in the listing so downstream steps can keep filters/facets.
        log.info("Scanning container '%s' for blobs…", config.BLOB_CONTAINER_NAME)
        blobs = list(self.container.list_blobs(include=["metadata"]))
        log.info("Found %d blob(s).", len(blobs))
        for blob in blobs:
            yield blob.name, blob.metadata or {}

    def download_blob_bytes(self, blob_name: str) -> bytes:
        return self.container.download_blob(blob_name).readall()

    def is_supported_file(self, blob_name: str) -> bool:
        return blob_name.lower().endswith(SUPPORTED_EXTENSIONS)


class PipelineRunner:
    """Run the full indexing flow with simple class-based steps."""

    def __init__(self):
        # Shared credential for both Search data plane and index management calls.
        search_cred = AzureKeyCredential(config.AZURE_SEARCH_KEY)

        # Instantiate all Azure clients once per run to avoid per-blob connection overhead.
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
        search_index_client = SearchIndexClient(
            endpoint=config.AZURE_SEARCH_ENDPOINT,
            credential=search_cred,
        )

        self.reader = BlobReader(blob_service)
        self.pre_processor = PreProcessor()
        self.doc_processor = DocIntelligenceProcessor(doc_client)
        self.search_indexer = AISearchIndexer(openai_client, search_client, search_index_client)

    def run(self) -> None:
        log.info("=" * 60)
        log.info("Smart Indexer 4-Step Pipeline – starting")
        log.info("=" * 60)

        # Guard index creation before blob processing starts.
        self.search_indexer.ensure_search_index()
        processed = 0
        failed = 0
        skipped = 0

        for blob_name, blob_meta in self.reader.iter_blobs():
            log.info("-" * 60)
            log.info("Processing blob: %s", blob_name)
            log.info(
                "  Metadata: year=%s  well_id=%s  doc_type=%s  rig_location=%s",
                *(blob_meta.get(key) for key in METADATA_KEYS),
            )

            # Keep this pipeline strict and predictable: only process PDF and CSV inputs.
            if not self.reader.is_supported_file(blob_name):
                log.info("  Skipping unsupported blob type: %s", blob_name)
                skipped += 1
                continue

            try:
                # 01 Read
                blob_bytes = self.reader.download_blob_bytes(blob_name)
                # 02 Pre-process
                payload = self.pre_processor.preprocess(blob_name, blob_bytes, blob_meta)
                # 03 Doc Intelligence process + chunk
                chunks = self.doc_processor.process(payload)

                if not chunks:
                    log.warning("  No chunks produced for '%s'. Skipping upload.", blob_name)
                    skipped += 1
                    continue

                # 04 Embed + index
                self.search_indexer.upload_chunks(chunks)
                processed += 1
            except Exception as exc:
                log.error("  ERROR processing '%s': %s", blob_name, exc, exc_info=True)
                failed += 1

        log.info("=" * 60)
        log.info(
            "Pipeline complete. Processed: %d blob(s) | Failed: %d blob(s) | Skipped: %d blob(s).",
            processed,
            failed,
            skipped,
        )
        log.info("=" * 60)


def run_pipeline() -> None:
    PipelineRunner().run()
