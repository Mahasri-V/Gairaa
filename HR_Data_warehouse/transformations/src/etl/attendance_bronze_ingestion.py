
import argparse
import csv
import hashlib
import json
import os
import sys
import uuid

from collections import defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

import psycopg2
from psycopg2.extras import Json, execute_values


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_SOURCE_FILE = (
    PROJECT_ROOT
    / "data"
    / "source"
    / "synthetic"
    / "attendance_dec_2026_jan_2027.csv"
)
SOURCE_FILE = Path(
    os.environ.get("HR_ATTENDANCE_SOURCE_FILE", DEFAULT_SOURCE_FILE)
)

REQUIRED_COLUMNS = {
    "employee_number",
    "attendance_date",
    "attendance_status",
    "work_hours",
    "overtime_hours",
    "record_type",
}


# ==================================================
# 2. DATABASE CONFIGURATION
# ==================================================

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.db_config import DB_CONFIG, validate_db_config


# ==================================================
# 3. ROW HASHING
# ==================================================

def calculate_row_hash(row):
    """
    Hash the original CSV row.

    Preserves compatibility with existing Bronze records.
    """

    canonical_json = json.dumps(
        row,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        canonical_json.encode("utf-8")
    ).hexdigest()


# ==================================================
# 4. VALIDATION HELPERS
# ==================================================

def parse_attendance_date(value, row_number):

    try:
        return datetime.strptime(
            value.strip(),
            "%Y-%m-%d"
        ).date()

    except (ValueError, AttributeError):
        raise ValueError(
            f"Invalid attendance_date at CSV row {row_number}: {value}"
        )


def parse_hours(value, column_name, row_number):

    try:
        hours = Decimal(value.strip())

    except (InvalidOperation, AttributeError):
        raise ValueError(
            f"Invalid {column_name} at CSV row {row_number}: {value}"
        )

    if not hours.is_finite() or not Decimal("0") <= hours <= Decimal("24"):
        raise ValueError(
            f"{column_name} must be between 0 and 24 "
            f"at CSV row {row_number}."
        )

    return hours


# ==================================================
# 5. READ AND VALIDATE ATTENDANCE CSV
# ==================================================

def read_attendance_records(source_file=SOURCE_FILE):

    source_file = Path(source_file)

    if not source_file.is_file():
        raise FileNotFoundError(
            f"Attendance source file not found: {source_file}"
        )

    records_by_key = {}

    with source_file.open(
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("Attendance CSV header is missing.")

        missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames)

        if missing_columns:
            raise ValueError(
                f"Missing required CSV columns: {sorted(missing_columns)}"
            )

        for row_number, original_row in enumerate(reader, start=1):

            if None in original_row:
                raise ValueError(
                    f"Unexpected extra columns at CSV row {row_number}."
                )

            if any(value is None for value in original_row.values()):
                raise ValueError(
                    f"Missing CSV values at row {row_number}."
                )

            # Preserve original CSV values for hashing.
            raw_row = dict(original_row)

            employee_number = (
                raw_row["employee_number"].strip()
            )

            if not employee_number:
                raise ValueError(
                    f"Empty employee_number at row {row_number}."
                )

            attendance_date = parse_attendance_date(
                raw_row["attendance_date"],
                row_number
            )

            attendance_status = (
                raw_row["attendance_status"].strip().upper()
            )

            if attendance_status not in {
                "PRESENT",
                "ABSENT",
                "LEAVE"
            }:
                raise ValueError(
                    f"Invalid attendance_status at row {row_number}: "
                    f"{attendance_status}"
                )

            work_hours = parse_hours(
                raw_row["work_hours"],
                "work_hours",
                row_number
            )

            overtime_hours = parse_hours(
                raw_row["overtime_hours"],
                "overtime_hours",
                row_number
            )

            record_type = (
                raw_row["record_type"].strip().upper()
            )

            if record_type != "SYNTHETIC":
                raise ValueError(
                    f"Invalid record_type at row {row_number}: "
                    f"{record_type}"
                )

            if attendance_status != "PRESENT":
                if work_hours != 0 or overtime_hours != 0:
                    raise ValueError(
                        "ABSENT and LEAVE records must have zero "
                        f"work_hours and overtime_hours at row {row_number}."
                    )

            row_hash = calculate_row_hash(raw_row)

            business_key = (
                employee_number,
                attendance_date
            )

            record = {
                "source_row_number": row_number,
                "employee_number": employee_number,
                "attendance_date": attendance_date,
                "attendance_status": attendance_status,
                "work_hours": work_hours,
                "overtime_hours": overtime_hours,
                "record_type": record_type,
                "row_hash": row_hash,
                "raw_data": raw_row,
            }

            previous = records_by_key.get(business_key)

            if previous:

                if previous["row_hash"] != row_hash:
                    raise ValueError(
                        "Conflicting duplicate employee/date records "
                        f"inside the CSV: {business_key}"
                    )

                continue

            records_by_key[business_key] = record

    if not records_by_key:
        raise ValueError("Attendance CSV contains no records.")

    return list(records_by_key.values())


# ==================================================
# 6. FIND EXISTING BRONZE RECORDS
# ==================================================

def get_existing_attendance_records(connection, records):
    """
    Find existing records using:
    employee_number + attendance_date.

    Returns:
        {
            (employee_number, attendance_date): {row_hash, ...}
        }
    """

    existing = defaultdict(set)

    employee_numbers = sorted({
        record["employee_number"]
        for record in records
    })

    query = """
        SELECT
            employee_number,
            attendance_date,
            row_hash
        FROM bronze.bronze_hr_attendance
        WHERE employee_number = ANY(%s);
    """

    with connection.cursor() as cursor:

        cursor.execute(
            query,
            (employee_numbers,)
        )

        for employee_number, attendance_date, row_hash in cursor.fetchall():

            key = (
                employee_number,
                attendance_date
            )

            existing[key].add(row_hash.strip())

    return existing


# ==================================================
# 7. IDENTIFY NEW RECORDS
# ==================================================

def identify_new_records(records, existing_records):

    new_records = []
    unchanged_count = 0

    for record in records:

        business_key = (
            record["employee_number"],
            record["attendance_date"]
        )

        existing_hashes = existing_records.get(
            business_key,
            set()
        )

        if not existing_hashes:
            new_records.append(record)
            continue

        if len(existing_hashes) > 1:
            raise RuntimeError(
                "Multiple historical versions found for attendance "
                f"business key: {business_key}. Manual review is required."
            )

        existing_hash = next(iter(existing_hashes))

        if existing_hash == record["row_hash"]:
            unchanged_count += 1
            continue

        raise RuntimeError(
            "An existing attendance record has changed. "
            f"Manual review is required for: {business_key}"
        )

    return new_records, unchanged_count


# ==================================================
# 8. INSERT NEW BRONZE RECORDS
# ==================================================

def insert_bronze_records(
    connection,
    records,
    source_file=SOURCE_FILE,
    batch_id=None,
):

    if not records:
        return None

    source_file = Path(source_file)

    batch_id = str(uuid.UUID(batch_id)) if batch_id else str(uuid.uuid4())

    values = [
        (
            batch_id,
            source_file.name,
            record["source_row_number"],
            record["employee_number"],
            record["attendance_date"],
            record["row_hash"],
            Json(record["raw_data"]),
        )
        for record in records
    ]

    query = """
        INSERT INTO bronze.bronze_hr_attendance (
            batch_id,
            source_file,
            source_row_number,
            employee_number,
            attendance_date,
            row_hash,
            raw_data
        )
        VALUES %s;
    """

    with connection.cursor() as cursor:

        execute_values(
            cursor,
            query,
            values,
            page_size=1000
        )

    return batch_id


# ==================================================
# 9. VERIFY INSERTED BATCH
# ==================================================

def verify_bronze_batch(connection, batch_id, expected_count):

    with connection.cursor() as cursor:

        cursor.execute(
            """
            SELECT
                COUNT(*),
                COUNT(DISTINCT employee_number),
                COUNT(DISTINCT attendance_date),
                COUNT(*) FILTER (
                    WHERE UPPER(TRIM(raw_data ->> 'record_type'))
                          = 'SYNTHETIC'
                )
            FROM bronze.bronze_hr_attendance
            WHERE batch_id = %s;
            """,
            (batch_id,)
        )

        total, employees, dates, synthetic_count = cursor.fetchone()

    if total != expected_count:
        raise RuntimeError(
            f"Bronze verification failed. "
            f"Expected {expected_count}, found {total}."
        )

    if synthetic_count != expected_count:
        raise RuntimeError(
            "Bronze verification failed: unexpected record_type values."
        )

    return {
        "total": total,
        "employees": employees,
        "dates": dates,
        "synthetic": synthetic_count,
    }


# ==================================================
# 10. MAIN PIPELINE
# ==================================================

def main(source_file=SOURCE_FILE):

    source_file = Path(source_file).resolve()

    print("\nBRONZE ATTENDANCE INCREMENTAL INGESTION")
    print("---------------------------------------")

    validate_db_config()

    records = read_attendance_records(source_file)

    print(f"Source file: {source_file.name}")
    print(f"Unique source records: {len(records)}")

    connection = psycopg2.connect(**DB_CONFIG)

    try:

        existing_records = get_existing_attendance_records(
            connection,
            records
        )

        new_records, unchanged_count = identify_new_records(
            records,
            existing_records
        )

        print(f"Unchanged records skipped: {unchanged_count}")
        print(f"New records identified: {len(new_records)}")

        if not new_records:

            connection.commit()

            print("\nNo new attendance records found.")
            print("Bronze ingestion is already up to date.")
            print("\nRESULT: NO NEW RECORDS")

            return

        batch_id = insert_bronze_records(
            connection,
            new_records,
            source_file,
            os.getenv("HR_BATCH_ID"),
        )

        verification = verify_bronze_batch(
            connection,
            batch_id,
            len(new_records)
        )

        connection.commit()

        print(f"\nBatch ID: {batch_id}")
        print(f"Inserted records: {verification['total']}")
        print(f"Unique employees: {verification['employees']}")
        print(f"Unique attendance dates: {verification['dates']}")
        print(f"Synthetic records: {verification['synthetic']}")

        print("\nRESULT: BRONZE ATTENDANCE INGESTION SUCCESSFUL")

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# ==================================================
# 11. COMMAND-LINE ENTRY POINT
# ==================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Incremental attendance Bronze ingestion"
    )

    parser.add_argument(
        "--source-file",
        type=Path,
        default=SOURCE_FILE,
        help="Optional attendance CSV source path"
    )

    args = parser.parse_args()

    main(args.source_file)
