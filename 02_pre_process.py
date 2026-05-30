"""
Pre-processing step for blob files before Doc Intelligence processing.
"""

import csv
from io import StringIO


METADATA_KEYS = ("year", "well_id", "doc_type", "rig_location")


class PreProcessor:
    """Prepare PDF/CSV blobs into a normalized payload for downstream processing."""

    def preprocess(self, blob_name: str, blob_bytes: bytes, blob_meta: dict) -> dict:
        # Keep metadata normalized at the boundary so every downstream step sees one shape.
        normalized_meta = self._parse_metadata(blob_meta)
        lower_name = blob_name.lower()
        if lower_name.endswith(".pdf"):
            return self.preprocess_pdf_input(blob_bytes, blob_name, normalized_meta)
        if lower_name.endswith(".csv"):
            return self.preprocess_csv_input(blob_bytes, blob_name, normalized_meta)
        raise ValueError(f"Unsupported file type for blob '{blob_name}'.")

    def preprocess_pdf_input(self, blob_bytes: bytes, blob_name: str, metadata: dict) -> dict:
        # For PDFs, preserve raw bytes for the Doc Intelligence call in step 03.
        return {
            "source_type": "pdf",
            "blob_name": blob_name,
            "metadata": metadata,
            "blob_bytes": blob_bytes,
            "prepared_markdown": "",
        }

    def preprocess_csv_input(self, blob_bytes: bytes, blob_name: str, metadata: dict) -> dict:
        # CSV path prepares markdown/table-friendly text so chunking behaves like PDF markdown.
        csv_text = self._decode_csv_bytes(blob_bytes)
        rows = list(csv.reader(StringIO(csv_text)))
        rows = self.normalize_tables(rows)

        markdown_sections: list[str] = [f"# CSV Source: {blob_name}"]
        table_text = self._rows_to_markdown(rows)
        if table_text:
            markdown_sections.append(table_text)

        # Lightweight, non-ML hints to keep figure/image context available for future enhancers.
        figure_hints = self.extract_figure_hints(table_text)
        if figure_hints:
            markdown_sections.append("## Figure and table hints")
            markdown_sections.append(figure_hints)

        return {
            "source_type": "csv",
            "blob_name": blob_name,
            "metadata": metadata,
            "blob_bytes": b"",
            "prepared_markdown": "\n\n".join(markdown_sections).strip(),
        }

    def normalize_tables(self, rows: list[list[str]]) -> list[list[str]]:
        # Collapse irregular whitespace so the same CSV does not produce noisy chunk diffs.
        normalized_rows: list[list[str]] = []
        for row in rows:
            normalized_rows.append([" ".join((cell or "").strip().split()) for cell in row])
        return normalized_rows

    def extract_figure_hints(self, text: str) -> str:
        hints: list[str] = []
        lower_text = text.lower()
        if "figure" in lower_text:
            hints.append("- Figure references detected in source content.")
        if "image" in lower_text or "photo" in lower_text:
            hints.append("- Image-related fields detected and kept for downstream enrichment.")
        if "chart" in lower_text or "diagram" in lower_text:
            hints.append("- Chart or diagram references detected.")
        if "| " in text and " |" in text:
            hints.append("- Tabular content normalized as Markdown table for consistent chunking.")
        return "\n".join(hints)

    def _parse_metadata(self, blob_meta: dict) -> dict:
        return {key: blob_meta.get(key) for key in METADATA_KEYS}

    def _decode_csv_bytes(self, blob_bytes: bytes) -> str:
        # Try common encodings in order; this avoids hard-failing on legacy exports.
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                return blob_bytes.decode(encoding)
            except UnicodeDecodeError:
                continue
        return blob_bytes.decode("utf-8", errors="replace")

    def _rows_to_markdown(self, rows: list[list[str]]) -> str:
        if not rows:
            return ""

        # Treat first CSV row as headers for consistent table rendering.
        headers = rows[0]
        body_rows = rows[1:] if len(rows) > 1 else []
        column_count = max(len(headers), max((len(r) for r in body_rows), default=0))
        if column_count == 0:
            return ""

        # Pad uneven rows so markdown table columns stay aligned.
        headers = self._pad_row(headers, column_count)
        body_rows = [self._pad_row(row, column_count) for row in body_rows]

        lines = [
            f"| {' | '.join(self._escape_markdown_cell(cell) for cell in headers)} |",
            f"| {' | '.join(['---'] * column_count)} |",
        ]
        for row in body_rows:
            lines.append(f"| {' | '.join(self._escape_markdown_cell(cell) for cell in row)} |")
        return "\n".join(lines)

    def _pad_row(self, row: list[str], target_len: int) -> list[str]:
        return row + [""] * (target_len - len(row))

    def _escape_markdown_cell(self, value: str) -> str:
        return (value or "").replace("|", "\\|")
