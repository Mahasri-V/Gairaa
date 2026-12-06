"""Bounded parsers for CSV, Excel, JSON and Parquet source files."""

import json
from pathlib import Path

import pandas as pd
from .transform import infer_schema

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


def inspect_file(path: Path, file_format: str, preview_limit: int = 20):
    columns = []
    preview = []
    sample = []
    count = 0
    for batch in iter_record_batches(path, file_format):
        if not columns and batch:
            columns = list(batch[0].keys())
        count += len(batch)
        if len(sample) < BATCH_SIZE:
            sample.extend(batch[: BATCH_SIZE - len(sample)])
        if len(preview) < preview_limit:
            preview.extend(batch[: preview_limit - len(preview)])
    if count == 0:
        raise ValueError("The file contains no records.")
    if not columns:
        raise ValueError("The file has no detectable columns.")
    return {"columns": columns, "schema": infer_schema(sample), "records": count, "preview": preview}
