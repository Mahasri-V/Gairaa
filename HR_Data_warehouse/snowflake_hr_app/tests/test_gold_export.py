import csv
import io
from datetime import date

from snowflake_hr_app.backend.gold_export import csv_chunks, gold_export_statement


class Cursor:
    def __init__(self, batches):
        self.batches = iter(batches)
        self.closed = False

    def fetchmany(self, size):
        assert size == 2
        return next(self.batches, [])

    def close(self):
        self.closed = True


class Connection:
    closed = False

    def close(self):
        self.closed = True


def test_gold_csv_stream_preserves_rows_and_closes_resources():
    cursor = Cursor([[("second", None, {"x": 2})], []])
    connection = Connection()
    content = b"".join(csv_chunks(cursor, ["name", "date", "details"],
                                 [("first, quoted", date(2026, 1, 2), {"x": 1})], connection, 2))
    rows = list(csv.reader(io.StringIO(content.decode("utf-8"))))
    assert rows == [["name", "date", "details"], ["first, quoted", "2026-01-02", '{"x": 1}'],
                    ["second", "", '{"x": 2}']]
    assert cursor.closed and connection.closed


def test_empty_gold_csv_contains_header():
    cursor, connection = Cursor([]), Connection()
    content = b"".join(csv_chunks(cursor, ["id"], [], connection, 2))
    assert content == b"id\r\n"
    assert cursor.closed and connection.closed


def test_fact_and_shared_dimension_exports_are_batch_scoped():
    fact = gold_export_statement("APP_FACT_HR_RECORD", ["BATCH_ID", "CLEAN_DATA"])
    department = gold_export_statement("APP_DIM_DEPARTMENT", ["DEPARTMENT_NAME"])
    date_dimension = gold_export_statement("APP_DIM_DATE", ["FULL_DATE"])
    assert "GOLD.APP_FACT_HR_RECORD WHERE BATCH_ID=%s" in fact
    assert "DEPARTMENT_NAME IN" in department and "WHERE BATCH_ID=%s" in department
    assert "SELECT SNAPSHOT_DATE" in date_dimension and "WHERE BATCH_ID=%s" in date_dimension
    assert gold_export_statement("APP_UNKNOWN", ["VALUE"]) is None
