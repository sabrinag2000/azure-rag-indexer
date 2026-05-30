"""
Document Intelligence processing and Markdown chunking step.
"""

import logging

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import DocumentContentFormat
from langchain_text_splitters import MarkdownHeaderTextSplitter

import config


log = logging.getLogger(__name__)

HEADERS_TO_SPLIT_ON = [("#", "H1"), ("##", "H2"), ("###", "H3")]


class DocIntelligenceProcessor:
    """Convert normalized payloads into chunked documents for indexing."""

    def __init__(self, doc_client: DocumentIntelligenceClient):
        self.doc_client = doc_client

    def process(self, payload: dict) -> list[dict]:
        # Both PDF and CSV paths converge here and must output the same chunk document shape.
        source_type = payload.get("source_type")
        blob_name = payload["blob_name"]
        metadata = payload.get("metadata", {})

        if source_type == "pdf":
            # PDF bytes are sent to Azure Document Intelligence.
            markdown = self.extract_markdown(payload["blob_bytes"], blob_name)
        elif source_type == "csv":
            # CSV was already transformed into markdown-like content in step 02.
            markdown = payload.get("prepared_markdown", "")
            log.info("  [Doc Intel] Using preprocessed CSV markdown for '%s'.", blob_name)
        else:
            raise ValueError(f"Unsupported payload source_type '{source_type}' for '{blob_name}'.")

        if not markdown.strip():
            return []
        return self.chunk_markdown(markdown, blob_name, metadata)

    def extract_markdown(self, pdf_bytes: bytes, blob_name: str) -> str:
        log.info("  [Doc Intel] Analysing '%s'…", blob_name)
        poller = self.doc_client.begin_analyze_document(
            model_id="prebuilt-layout",
            body=pdf_bytes,
            content_type="application/pdf",
            output_content_format=DocumentContentFormat.MARKDOWN,
        )
        text = poller.result().content or ""
        log.info("  [Doc Intel] Done. Extracted %d characters of Markdown.", len(text))
        return text

    def chunk_markdown(self, markdown_text: str, blob_name: str, metadata: dict) -> list[dict]:
        # Header-aware splitting gives cleaner sections than plain character splitting.
        splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=HEADERS_TO_SPLIT_ON,
            strip_headers=False,
        )
        raw_sections = [
            doc.page_content.strip()
            for doc in splitter.split_text(markdown_text)
            if doc.page_content.strip()
        ]

        # Enforce size guard while preserving semantic blocks.
        final_texts: list[str] = []
        for section in raw_sections:
            if len(section) <= config.MAX_CHUNK_CHARS:
                final_texts.append(section)
            else:
                sub_sections = self._split_oversize_section(section, config.MAX_CHUNK_CHARS)
                for piece in sub_sections:
                    if len(piece) > config.MAX_CHUNK_CHARS:
                        log.warning(
                            "  [Chunker] '%s': single block (%d chars) exceeds MAX_CHUNK_CHARS=%d"
                            " — keeping whole to preserve table integrity.",
                            blob_name,
                            len(piece),
                            config.MAX_CHUNK_CHARS,
                        )
                    final_texts.append(piece)

        chunks = [
            {"filename": blob_name, "content": text, "chunk_index": idx, **metadata}
            for idx, text in enumerate(final_texts)
        ]
        log.info("  [Chunker] '%s' -> %d chunk(s) after Markdown splitting.", blob_name, len(chunks))
        return chunks

    def _split_oversize_section(self, text: str, max_chars: int) -> list[str]:
        # Split only on blank lines to avoid breaking rows/paragraphs mid-block.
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
        for paragraph in paragraphs:
            para_len = len(paragraph)
            if current_chunk and current_len + para_len + 1 > max_chars:
                sub_chunks.append("\n\n".join(current_chunk))
                current_chunk = []
                current_len = 0
            current_chunk.append(paragraph)
            current_len += para_len + 1
        if current_chunk:
            sub_chunks.append("\n\n".join(current_chunk))
        return sub_chunks
