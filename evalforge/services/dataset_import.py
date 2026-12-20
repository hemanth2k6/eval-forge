"""CSV and JSONL dataset parsing and validation."""

import csv
import io
import json
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Literal

from evalforge.schemas.common import DatasetImportFormat

ResolvedImportFormat = Literal["csv", "jsonl"]

_RESERVED_FIELDS = {"input", "expected_output", "metadata"}
_MAX_REPORTED_ERRORS = 100


@dataclass(frozen=True, slots=True)
class ParsedItem:
    """Normalized dataset item ready for persistence."""

    input: Any
    expected_output: Any | None
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ParsedDatasetImport:
    """Result of parsing an uploaded CSV or JSONL dataset file."""

    format: ResolvedImportFormat
    items: list[ParsedItem]
    skipped_blank_rows: int


class DatasetImportError(Exception):
    """Raised when an import file cannot be decoded or fails validation."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        errors: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.errors = errors or []


def detect_import_format(
    *,
    requested_format: DatasetImportFormat,
    filename: str | None,
    content_type: str | None,
) -> ResolvedImportFormat:
    """Resolve import format from explicit parameter, filename extension, or MIME type."""
    if requested_format in ("csv", "jsonl"):
        return requested_format

    if filename:
        suffix = PurePosixPath(filename.lower()).suffix
        if suffix == ".csv":
            return "csv"
        if suffix in (".jsonl", ".ndjson"):
            return "jsonl"

    if content_type:
        mime = content_type.split(";", 1)[0].strip().lower()
        if mime in ("text/csv", "application/csv"):
            return "csv"
        if mime in ("application/x-ndjson", "application/jsonl", "application/jsonlines"):
            return "jsonl"

    raise DatasetImportError(
        "Unsupported or ambiguous file format. Upload a .csv/.jsonl/.ndjson file or pass "
        "format=csv|jsonl.",
        status_code=400,
    )


def _decode_utf8(raw_bytes: bytes) -> str:
    try:
        # utf-8-sig transparently strips an optional UTF-8 BOM.
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetImportError(
            "Import file must be valid UTF-8 text.",
            status_code=400,
        ) from exc


def _record_error(errors: list[dict[str, Any]], row: int, message: str) -> None:
    if len(errors) < _MAX_REPORTED_ERRORS:
        errors.append({"row": row, "error": message})


def _parse_csv(text: str) -> tuple[list[ParsedItem], int]:
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if not reader.fieldnames:
        raise DatasetImportError("CSV file is empty or missing a header row.", status_code=400)

    normalized_headers = [name.strip() if name is not None else "" for name in reader.fieldnames]
    if any(not header for header in normalized_headers):
        raise DatasetImportError("CSV header contains an empty column name.", status_code=400)
    if len(set(normalized_headers)) != len(normalized_headers):
        raise DatasetImportError("CSV header contains duplicate column names.", status_code=400)
    if "input" not in normalized_headers:
        raise DatasetImportError("CSV header must include an 'input' column.", status_code=400)

    reader.fieldnames = normalized_headers
    items: list[ParsedItem] = []
    errors: list[dict[str, Any]] = []
    skipped_blank_rows = 0

    for row_number, row in enumerate(reader, start=2):
        # Blank lines yield empty values across all columns.
        if all(
            value is None or (isinstance(value, str) and not value.strip())
            for value in row.values()
        ):
            skipped_blank_rows += 1
            continue

        if None in row:
            _record_error(errors, row_number, "Row contains more columns than the CSV header.")
            continue

        raw_input = row.get("input")
        if raw_input is None or not raw_input.strip():
            _record_error(errors, row_number, "Column 'input' is required and cannot be blank.")
            continue

        raw_expected = row.get("expected_output")
        expected_output: str | None = (
            raw_expected if raw_expected is not None and raw_expected != "" else None
        )

        metadata: dict[str, Any] = {}
        raw_metadata = row.get("metadata")
        if raw_metadata is not None and raw_metadata.strip():
            try:
                parsed_metadata = json.loads(raw_metadata)
            except json.JSONDecodeError as exc:
                _record_error(
                    errors,
                    row_number,
                    f"Column 'metadata' must be valid JSON: {exc.msg}.",
                )
                continue
            if not isinstance(parsed_metadata, dict):
                _record_error(errors, row_number, "Column 'metadata' must be a JSON object.")
                continue
            metadata.update(parsed_metadata)

        # Preserve any additional CSV columns under metadata without overriding explicit keys.
        for key, value in row.items():
            if key not in _RESERVED_FIELDS and value is not None and value != "":
                metadata.setdefault(key, value)

        items.append(
            ParsedItem(
                input=raw_input,
                expected_output=expected_output,
                metadata=metadata,
            )
        )

    if errors:
        raise DatasetImportError(
            "Import validation failed.",
            status_code=422,
            errors=errors,
        )

    if not items:
        raise DatasetImportError("CSV file contains no dataset items.", status_code=400)

    return items, skipped_blank_rows


def _parse_jsonl(text: str) -> tuple[list[ParsedItem], int]:
    items: list[ParsedItem] = []
    errors: list[dict[str, Any]] = []
    skipped_blank_rows = 0

    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            skipped_blank_rows += 1
            continue

        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            _record_error(errors, line_number, f"Invalid JSON: {exc.msg}.")
            continue

        if not isinstance(payload, dict):
            _record_error(errors, line_number, "Each JSONL line must be a JSON object.")
            continue

        if "input" not in payload or payload["input"] is None:
            _record_error(errors, line_number, "Field 'input' is required and cannot be null.")
            continue

        if isinstance(payload["input"], str) and not payload["input"].strip():
            _record_error(errors, line_number, "Field 'input' cannot be blank.")
            continue

        metadata: dict[str, Any] = {}
        if "metadata" in payload and payload["metadata"] is not None:
            if not isinstance(payload["metadata"], dict):
                _record_error(errors, line_number, "Field 'metadata' must be a JSON object.")
                continue
            metadata.update(payload["metadata"])

        # Preserve any additional top-level fields under metadata without overriding explicit keys.
        for key, value in payload.items():
            if key not in _RESERVED_FIELDS:
                metadata.setdefault(key, value)

        items.append(
            ParsedItem(
                input=payload["input"],
                expected_output=payload.get("expected_output"),
                metadata=metadata,
            )
        )

    if errors:
        raise DatasetImportError(
            "Import validation failed.",
            status_code=422,
            errors=errors,
        )

    if not items:
        raise DatasetImportError("JSONL file contains no dataset items.", status_code=400)

    return items, skipped_blank_rows


def parse_dataset_import(
    raw_bytes: bytes,
    *,
    requested_format: DatasetImportFormat = "auto",
    filename: str | None = None,
    content_type: str | None = None,
) -> ParsedDatasetImport:
    """Decode and validate an uploaded CSV or JSONL dataset file."""
    resolved_format = detect_import_format(
        requested_format=requested_format,
        filename=filename,
        content_type=content_type,
    )
    text = _decode_utf8(raw_bytes)

    if resolved_format == "csv":
        items, skipped_blank_rows = _parse_csv(text)
    else:
        items, skipped_blank_rows = _parse_jsonl(text)

    return ParsedDatasetImport(
        format=resolved_format,
        items=items,
        skipped_blank_rows=skipped_blank_rows,
    )
