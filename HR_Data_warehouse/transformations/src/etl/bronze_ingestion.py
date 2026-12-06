
import csv
import hashlib
import json
import os
import sys
import uuid

from datetime import datetime, timezone
from pathlib import Path

import psycopg2
from psycopg2.extras import execute_values, Json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config.db_config import DB_CONFIG, validate_db_config


DEFAULT_SOURCE_FILE = (
    PROJECT_ROOT
    / "data"
    / "source"
    / "WA_Fn-UseC_-HR-Employee-Attrition.csv.csv"
)
SOURCE_FILE = Path(os.environ.get("HR_EMPLOYEE_SOURCE_FILE", DEFAULT_SOURCE_FILE))

BATCH_SIZE = 500


def calculate_row_hash(record):
    """Generate a stable SHA-256 hash for a source record."""

    canonical_record = json.dumps(
        record,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":")
    )

    return hashlib.sha256(
        canonical_record.encode("utf-8")
    ).hexdigest()


def read_source_csv():
    """Read CSV fields as strings to preserve original values."""

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Source CSV not found: {SOURCE_FILE}"
        )

    with SOURCE_FILE.open(
        mode="r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("CSV has no header.")

        records = []

        for row_number, record in enumerate(reader, start=1):

            if None in record:
                raise ValueError(
                    f"Unexpected extra fields at source row {row_number}"
                )

            if any(value is None for value in record.values()):
                raise ValueError(
                    f"Missing CSV field at source row {row_number}"
                )

            records.append({
                "source_row_number": row_number,
                "employee_number": record.get("EmployeeNumber"),
                "raw_data": record,
                "row_hash": calculate_row_hash(record)
            })

    return records


def create_bronze_table(connection):
    """Create the Bronze schema and table."""

    sql_file = (
        PROJECT_ROOT
        / "sql"
        / "bronze"
        / "01_create_bronze_table.sql"
    )

    sql_script = sql_file.read_text(encoding="utf-8")

    with connection.cursor() as cursor:
        cursor.execute(sql_script)

    connection.commit()


def load_bronze_records(connection, records, batch_id):

    insert_sql = """
        INSERT INTO bronze.bronze_hr_employee (
            batch_id,
            source_file,
            source_row_number,
            employee_number,
            row_hash,
            raw_data
        )
        VALUES %s
    """

    values = [
        (
            str(batch_id),
            SOURCE_FILE.name,
            record["source_row_number"],
            record["employee_number"],
            record["row_hash"],
            Json(record["raw_data"])
        )
        for record in records
    ]

    with connection.cursor() as cursor:
        execute_values(
            cursor,
            insert_sql,
            values,
            page_size=BATCH_SIZE
        )

        return len(values)


def run_bronze_ingestion():

    connection = None

    try:
        validate_db_config()

        print("=" * 60)
        print("WORKFORCE HR - BRONZE DATA INGESTION")
        print("=" * 60)

        records = read_source_csv()

        print(f"\nSource file: {SOURCE_FILE.name}")
        print(f"Source records: {len(records)}")

        configured_batch_id = os.getenv("HR_BATCH_ID")
        batch_id = (
            uuid.UUID(configured_batch_id)
            if configured_batch_id
            else uuid.uuid4()
        )

        connection = psycopg2.connect(**DB_CONFIG)

        create_bronze_table(connection)

        inserted_count = load_bronze_records(
            connection,
            records,
            batch_id
        )

        connection.commit()

        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM bronze.bronze_hr_employee
                WHERE batch_id = %s
                """,
                (str(batch_id),)
            )

            verified_count = cursor.fetchone()[0]

        print(f"\nBatch ID: {batch_id}")
        print(f"Inserted records: {inserted_count}")
        print(f"Verified batch records: {verified_count}")

        if verified_count != len(records):
            raise RuntimeError(
                "Bronze record count does not match source count."
            )

        print("\nRESULT: BRONZE INGESTION SUCCESSFUL")
        print("=" * 60)

    except Exception as error:

        if connection:
            connection.rollback()

        print(f"\nBRONZE INGESTION FAILED: {error}")
        sys.exit(1)

    finally:
        if connection:
            connection.close()


if __name__ == "__main__":
    run_bronze_ingestion()
