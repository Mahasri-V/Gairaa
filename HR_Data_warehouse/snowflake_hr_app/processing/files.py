"""Bounded parsers and full-dataset profiler for CSV, Excel, JSON and Parquet source files."""

from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re

import pandas as pd
from .transform import (
    _EMBEDDED_JUNK_CHARS_RE,
    _is_categorical_text_column,
    _is_empty,
    _numeric_token,
    detect_dataset,
    infer_schema_from_samples,
    normalize_column,
    normalized_record_with_audit,
    record_hash,
    validate_record,
)

BATCH_SIZE = 1000


def _array_batches(stream):
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0
    eof = False
    started = False
    after_value = False
    after_comma = False
    batch = []

    def refill():
        nonlocal buffer, position, eof
        if position:
            buffer = buffer[position:]
            position = 0
        chunk = stream.read(65536)
        if chunk:
            buffer += chunk
        else:
            eof = True

    while True:
        while True:
            while position < len(buffer) and buffer[position].isspace():
                position += 1
            if position < len(buffer) or eof:
                break
            refill()
        if not started:
            if position >= len(buffer) or buffer[position] != "[":
                raise ValueError("JSON array must start with '['.")
            position += 1
            started = True
            continue
        if position >= len(buffer):
            if eof:
                raise ValueError("JSON array is missing its closing bracket.")
            refill()
            continue
        if after_value:
            if buffer[position] == "]":
                position += 1
                if batch:
                    yield batch
                return
            if buffer[position] == ",":
                position += 1
                after_value = False
                after_comma = True
                continue
            raise ValueError("JSON array items must be separated by commas.")
        if buffer[position] == "]":
            if after_comma:
                raise ValueError("JSON array cannot end with a trailing comma.")
            position += 1
            if batch:
                yield batch
            return
        if buffer[position] == ",":
            raise ValueError("JSON array contains an unexpected comma.")
        try:
            item, end = decoder.raw_decode(buffer, position)
        except json.JSONDecodeError as exc:
            if eof:
                raise ValueError(f"Invalid JSON array: {exc.msg}") from exc
            refill()
            continue
        if not isinstance(item, dict):
            raise ValueError("Each JSON array item must be an object.")
        batch.append(item)
        position = end
        after_value = True
        after_comma = False
        if len(batch) >= BATCH_SIZE:
            yield batch
            batch = []


def _json_batches(path: Path):
    """Read JSON Lines or a top-level JSON array without loading it all at once."""
    with path.open("r", encoding="utf-8-sig") as stream:
        first = ""
        while not first:
            char = stream.read(1)
            if not char:
                return
            if not char.isspace():
                first = char
        stream.seek(0)
        if first == "[":
            yield from _array_batches(stream)
            return

        batch = []
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                if line_number == 1 and line.lstrip().startswith("{"):
                    stream.seek(0)
                    value = json.load(stream)
                    rows = value if isinstance(value, list) else value.get("records") if isinstance(value, dict) else None
                    if not isinstance(rows, list):
                        raise ValueError("JSON must be an array, JSON Lines, or an object with a 'records' array.") from exc
                    for start in range(0, len(rows), BATCH_SIZE):
                        chunk = rows[start : start + BATCH_SIZE]
                        if not all(isinstance(item, dict) for item in chunk):
                            raise ValueError("Every JSON record must be an object.")
                        yield chunk
                    return
                raise ValueError(f"Invalid JSON at line {line_number}: {exc.msg}") from exc
            if isinstance(row, dict) and isinstance(row.get("records"), list):
                records = row["records"]
                for start in range(0, len(records), BATCH_SIZE):
                    chunk = records[start : start + BATCH_SIZE]
                    if not all(isinstance(item, dict) for item in chunk):
                        raise ValueError("Every JSON record must be an object.")
                    yield chunk
                return
            if not isinstance(row, dict):
                raise ValueError(f"JSON line {line_number} must contain an object.")
            batch.append(row)
            if len(batch) >= BATCH_SIZE:
                yield batch
                batch = []
        if batch:
            yield batch


def iter_record_batches(path: Path, file_format: str):
    fmt = file_format.lower().lstrip(".")
    if fmt == "csv":
        for frame in pd.read_csv(path, dtype=object, chunksize=BATCH_SIZE, keep_default_na=False):
            yield frame.to_dict(orient="records")
    elif fmt in {"xlsx", "xls"}:
        if fmt == "xls":
            try:
                import xlrd  # noqa: F401
            except ImportError as exc:
                raise ValueError("Legacy Excel (.xls) uploads require xlrd. Convert to .xlsx or install xlrd.") from exc
        frame = pd.read_excel(path, dtype=object, keep_default_na=False)
        for start in range(0, len(frame), BATCH_SIZE):
            yield frame.iloc[start : start + BATCH_SIZE].to_dict(orient="records")
    elif fmt == "json":
        yield from _json_batches(path)
    elif fmt == "parquet":
        try:
            import pyarrow.parquet as parquet
        except ImportError as exc:
            raise ValueError("Parquet uploads require pyarrow.") from exc
        file = parquet.ParquetFile(path)
        for batch in file.iter_batches(batch_size=BATCH_SIZE):
            yield batch.to_pylist()
    else:
        raise ValueError(f"Unsupported file format: {fmt}")


def _date_format_label(value) -> str | None:
    if not isinstance(value, str):
        return None
    token = value.strip()
    if not token:
        return None
    patterns = (
        (r"^\d{4}-\d{2}-\d{2}$", "YYYY-MM-DD"),
        (r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", "ISO-DATETIME"),
        (r"^\d{2}/\d{2}/\d{4}$", "DD/MM or MM/DD/YYYY"),
        (r"^\d{4}/\d{2}/\d{2}$", "YYYY/MM/DD"),
        (r"^\d{2}-\d{2}-\d{4}$", "DD-MM or MM-DD-YYYY"),
        (r"^\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}$", "DD Mon YYYY"),
        (r"^[A-Za-z]{3,9}\s+\d{1,2},\s+\d{4}$", "Mon DD, YYYY"),
        (r"^\d{1,2}-[A-Za-z]{3,9}-\d{4}$", "DD-Mon-YYYY"),
    )
    for regex, label in patterns:
        if re.match(regex, token):
            return label
    return None


def _profile_duplicate_key(record: dict, dataset_type: str, digest: str):
    if dataset_type == "employee":
        employee_number = next(
            (record.get(name) for name in ("employee_number", "employee_id", "employee_no") if record.get(name) is not None),
            None,
        )
        if employee_number is not None and str(employee_number).strip():
            return ("employee", str(employee_number).strip().casefold())
    return ("record", digest)


def inspect_file(path: Path, file_format: str, preview_limit: int = 20):
    """Stream the entire file to discover columns, schema, and a full profiling report."""
    columns = []
    seen_columns = set()
    preview = []
    count = 0

    # Pass 1: discover every column across the ENTIRE file (including columns
    # first appearing after row 5,000) and gather bounded per-column non-empty
    # observations so memory stays bounded while late columns are typed accurately.
    samples_by_column: dict[str, list] = {}
    per_column_sample_cap = 500
    for batch in iter_record_batches(path, file_format):
        for row in batch:
            if not isinstance(row, dict):
                continue
            for key, value in row.items():
                if key not in seen_columns:
                    seen_columns.add(key)
                    columns.append(key)
                norm_key = normalize_column(key)
                bucket = samples_by_column.setdefault(norm_key, [])
                if len(bucket) < per_column_sample_cap and not _is_empty(value):
                    bucket.append(value)
            count += 1
            if len(preview) < preview_limit:
                preview.append(row)
    if count == 0:
        raise ValueError("The file contains no records.")
    if not columns:
        raise ValueError("The file has no detectable columns.")

    dataset_type = detect_dataset(columns)
    schema = infer_schema_from_samples(samples_by_column)
    norm_columns = [normalize_column(c) for c in columns]

    # Pass 2: profile every row in the dataset (missing, duplicates, invalid, format issues).
    missing_by_column = {col: 0 for col in norm_columns}
    invalid_by_reason: dict[str, int] = {}
    invalid_records = 0
    duplicate_rows = 0
    seen_keys = set()

    case_variants: dict[str, dict[str, set[str]]] = {}
    date_formats_by_col: dict[str, set[str]] = {}
    special_char_counts: dict[str, int] = {}
    mixed_numeric_cols: dict[str, dict[str, int]] = {}
    numeric_types = {"INTEGER", "NUMBER", "DECIMAL", "NUMERIC", "FLOAT", "DOUBLE", "REAL"}

    for batch in iter_record_batches(path, file_format):
        for raw in batch:
            if not isinstance(raw, dict):
                raw = {"value": raw}
            raw_norm = {normalize_column(k): v for k, v in raw.items()}
            for col in norm_columns:
                val = raw_norm.get(col)
                if _is_empty(val):
                    missing_by_column[col] = missing_by_column.get(col, 0) + 1
                    continue
                if isinstance(val, str):
                    stripped = val.strip()
                    if schema.get(col) == "DATE":
                        fmt_label = _date_format_label(stripped)
                        if fmt_label:
                            date_formats_by_col.setdefault(col, set()).add(fmt_label)
                    elif schema.get(col) in numeric_types:
                        bucket = mixed_numeric_cols.setdefault(col, {"numeric": 0, "non_numeric": 0})
                        try:
                            Decimal(_numeric_token(stripped, col))
                            bucket["numeric"] += 1
                        except InvalidOperation:
                            bucket["non_numeric"] += 1
                    elif _is_categorical_text_column(col) and any(ch.isalpha() for ch in stripped):
                        variants = case_variants.setdefault(col, {}).setdefault(stripped.casefold(), set())
                        if len(variants) < 10:
                            variants.add(stripped)
                        if _EMBEDDED_JUNK_CHARS_RE.search(stripped):
                            special_char_counts[col] = special_char_counts.get(col, 0) + 1

            cleaned, _audit = normalized_record_with_audit(raw, schema)
            reasons = validate_record(cleaned, dataset_type, schema)
            digest = record_hash(cleaned)
            dup_key = _profile_duplicate_key(cleaned, dataset_type, digest)
            if dup_key in seen_keys:
                duplicate_rows += 1
                reasons.append("duplicate_employee_id" if dup_key[0] == "employee" else "duplicate_record_in_batch")
            else:
                seen_keys.add(dup_key)
                if reasons:
                    invalid_records += 1
            for reason in reasons:
                invalid_by_reason[reason] = invalid_by_reason.get(reason, 0) + 1

    inconsistent_case = [
        {"column": col, "distinct_case_groups": sum(1 for forms in groups.values() if len(forms) > 1)}
        for col, groups in sorted(case_variants.items())
        if any(len(forms) > 1 for forms in groups.values())
    ]
    inconsistent_dates = [
        {"column": col, "formats": sorted(fmts)}
        for col, fmts in sorted(date_formats_by_col.items())
        if len(fmts) > 1
    ]
    special_chars_found = [
        {"column": col, "count": cnt}
        for col, cnt in sorted(special_char_counts.items())
    ]
    mixed_types_found = [
        {"column": col, "numeric_values": stats["numeric"], "non_numeric_values": stats["non_numeric"]}
        for col, stats in sorted(mixed_numeric_cols.items())
        if stats["numeric"] > 0 and stats["non_numeric"] > 0
    ]

    missing_nonzero = {col: cnt for col, cnt in sorted(missing_by_column.items()) if cnt > 0}
    profile = {
        "total_rows": count,
        "total_columns": len(columns),
        "dataset_type": dataset_type,
        "columns": columns,
        "schema": schema,
        "total_missing_values": sum(missing_nonzero.values()),
        "missing_by_column": missing_nonzero,
        "duplicate_rows": duplicate_rows,
        "invalid_records": invalid_records,
        "invalid_by_reason": dict(sorted(invalid_by_reason.items())),
        "inconsistent_formats": {
            "mixed_case_columns": inconsistent_case,
            "mixed_date_columns": inconsistent_dates,
            "special_character_columns": special_chars_found,
            "mixed_numeric_columns": mixed_types_found,
        },
        "profiled_rows": count,
    }
    return {
        "columns": columns,
        "schema": schema,
        "dataset_type": dataset_type,
        "records": count,
        "preview": preview,
        "profile": profile,
    }
