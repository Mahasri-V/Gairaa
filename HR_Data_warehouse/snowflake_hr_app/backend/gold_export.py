"""Stream Gold table results as CSV in bounded Snowflake fetches."""

import csv
import io
import json

_DIMENSION_BATCH_COLUMNS = {
    "APP_DIM_DEPARTMENT": ("DEPARTMENT_NAME", "DEPARTMENT_NAME"),
    "APP_DIM_JOB": ("JOB_ROLE", "JOB_ROLE"),
    "APP_DIM_DATE": ("FULL_DATE", "SNAPSHOT_DATE"),
}


def gold_export_statement(table, columns):
    """Build a selected-batch export for a catalog-validated Gold table."""
    fq = f"WORKFORCE_HR_DW.GOLD.{table}"
    if "BATCH_ID" in {str(column).upper() for column in columns}:
        return f"SELECT * FROM {fq} WHERE BATCH_ID=%s"
    if table in _DIMENSION_BATCH_COLUMNS:
        dimension, fact = _DIMENSION_BATCH_COLUMNS[table]
        return (f"SELECT * FROM {fq} WHERE {dimension} IN "
                f"(SELECT {fact} FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD WHERE BATCH_ID=%s)")
    return None


def _csv_value(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, default=str, ensure_ascii=False)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def csv_chunks(cursor, columns, first_rows, connection, fetch_size=1000):
    """Own the open cursor and connection until the download completes."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    try:
        writer.writerow(columns)
        rows = first_rows
        while True:
            for row in rows:
                writer.writerow([_csv_value(value) for value in row])
            yield buffer.getvalue().encode("utf-8")
            buffer.seek(0)
            buffer.truncate(0)
            rows = cursor.fetchmany(fetch_size)
            if not rows:
                break
    finally:
        buffer.close()
        cursor.close()
        connection.close()
