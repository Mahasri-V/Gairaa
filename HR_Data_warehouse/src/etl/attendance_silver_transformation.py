
import json
import math
import sys
from pathlib import Path

import psycopg2
from psycopg2.extras import execute_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.db_config import DB_CONFIG, validate_db_config


def ensure_global_attendance_uniqueness(cursor):
    """
    Prevent the same employee/date attendance record
    from being inserted again through another Bronze batch.
    """

    cursor.execute("""
        SELECT employee_number, attendance_date, COUNT(*)
        FROM silver.silver_hr_attendance
        GROUP BY employee_number, attendance_date
        HAVING COUNT(*) > 1
        LIMIT 1;
    """)

    duplicate = cursor.fetchone()

    if duplicate:
        raise ValueError(
            "Existing Silver data contains duplicate employee/date "
            f"records: {duplicate}. Resolve these before migration."
        )

    cursor.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS
            uq_silver_attendance_employee_date
        ON silver.silver_hr_attendance (
            employee_number,
            attendance_date
        );
    """)


def normalize_attendance_record(row):
    """
    Validate and normalize one Bronze attendance record.
    """

    (
        bronze_id,
        batch_id,
        source_row_number,
        employee_number,
        attendance_date,
        row_hash,
        raw_data,
        ingested_at
    ) = row

    if isinstance(raw_data, str):
        raw_data = json.loads(raw_data)

    status = str(
        raw_data["attendance_status"]
    ).strip().upper()

    record_type = str(
        raw_data["record_type"]
    ).strip().upper()

    work_hours = float(raw_data["work_hours"])
    overtime_hours = float(raw_data["overtime_hours"])

    if not employee_number or not str(employee_number).strip():
        raise ValueError(
            f"Empty employee number in Bronze record {bronze_id}."
        )

    if status not in ("PRESENT", "ABSENT", "LEAVE"):
        raise ValueError(
            f"Invalid attendance status: {status}"
        )

    if record_type != "SYNTHETIC":
        raise ValueError(
            f"Unexpected record type: {record_type}"
        )

    if not math.isfinite(work_hours) or not 0 <= work_hours <= 24:
        raise ValueError(
            f"Invalid work hours in Bronze record {bronze_id}."
        )

    if (
        not math.isfinite(overtime_hours)
        or not 0 <= overtime_hours <= 24
    ):
        raise ValueError(
            f"Invalid overtime hours in Bronze record {bronze_id}."
        )

    if status != "PRESENT" and (
        work_hours != 0 or overtime_hours != 0
    ):
        raise ValueError(
            "Absent/leave records must have zero work hours."
        )

    normalized_employee = str(employee_number).strip()

    return {
        "bronze_id": bronze_id,
        "batch_id": batch_id,
        "source_row_number": source_row_number,
        "employee_number": normalized_employee,
        "attendance_date": attendance_date,
        "attendance_status": status,
        "work_hours": work_hours,
        "overtime_hours": overtime_hours,
        "record_type": record_type,
        "row_hash": str(row_hash).strip(),
        "ingested_at": ingested_at,
    }


def transform_attendance():

    validate_db_config()

    conn = psycopg2.connect(**DB_CONFIG)

    try:

        with conn:
            with conn.cursor() as cursor:

                # --------------------------------------
                # 1. Protect against cross-batch duplicates
                # --------------------------------------

                ensure_global_attendance_uniqueness(cursor)

                # --------------------------------------
                # 2. Find latest Bronze batch
                # --------------------------------------

                cursor.execute("""
                    SELECT batch_id::text
                    FROM bronze.bronze_hr_attendance
                    GROUP BY batch_id
                    ORDER BY MAX(ingested_at) DESC
                    LIMIT 1;
                """)

                result = cursor.fetchone()

                if not result:
                    raise ValueError(
                        "No Bronze attendance batch found."
                    )

                batch_id = result[0]

                # --------------------------------------
                # 3. Read latest Bronze batch
                # --------------------------------------

                cursor.execute("""
                    SELECT
                        bronze_attendance_id,
                        batch_id::text,
                        source_row_number,
                        employee_number,
                        attendance_date,
                        row_hash,
                        raw_data,
                        ingested_at
                    FROM bronze.bronze_hr_attendance
                    WHERE batch_id = %s
                    ORDER BY source_row_number;
                """, (batch_id,))

                bronze_records = cursor.fetchall()

                if not bronze_records:
                    raise ValueError(
                        "Latest Bronze batch is empty."
                    )

                # --------------------------------------
                # 4. Validate and normalize records
                # --------------------------------------

                unique_records = {}

                for row in bronze_records:

                    record = normalize_attendance_record(row)

                    key = (
                        record["employee_number"],
                        record["attendance_date"]
                    )

                    business_values = (
                        record["attendance_status"],
                        record["work_hours"],
                        record["overtime_hours"],
                        record["record_type"]
                    )

                    if key in unique_records:

                        existing = unique_records[key]

                        existing_values = (
                            existing["attendance_status"],
                            existing["work_hours"],
                            existing["overtime_hours"],
                            existing["record_type"]
                        )

                        if existing_values != business_values:
                            raise ValueError(
                                "Conflicting attendance records found "
                                f"for employee/date: {key}. "
                                "Manual correction review is required."
                            )

                        continue

                    unique_records[key] = record

                # --------------------------------------
                # 5. Validate employee dimension matching
                # --------------------------------------

                cursor.execute("""
                    SELECT COUNT(*)
                    FROM bronze.bronze_hr_attendance b
                    WHERE b.batch_id = %s
                      AND NOT EXISTS (
                          SELECT 1
                          FROM gold.dim_employee e
                          WHERE e.employee_number::TEXT =
                                TRIM(b.employee_number)
                            AND b.attendance_date
                                BETWEEN e.effective_start_date
                                AND e.effective_end_date
                      );
                """, (batch_id,))

                invalid_employee_matches = cursor.fetchone()[0]

                if invalid_employee_matches != 0:
                    raise ValueError(
                        f"{invalid_employee_matches} attendance records "
                        "do not match a valid employee dimension version."
                    )

                # --------------------------------------
                # 6. Prepare Silver records
                # --------------------------------------

                values = []

                for record in unique_records.values():

                    values.append((
                        record["batch_id"],
                        record["source_row_number"],
                        record["employee_number"],
                        record["attendance_date"],
                        record["attendance_status"],
                        record["work_hours"],
                        record["overtime_hours"],
                        record["record_type"],
                        record["row_hash"]
                    ))

                # --------------------------------------
                # 7. Incremental insert
                # --------------------------------------

                insert_sql = """
                    INSERT INTO silver.silver_hr_attendance (
                        batch_id,
                        source_row_number,
                        employee_number,
                        attendance_date,
                        attendance_status,
                        work_hours,
                        overtime_hours,
                        record_type,
                        row_hash
                    )
                    VALUES %s
                    ON CONFLICT DO NOTHING;
                """

                execute_values(
                    cursor,
                    insert_sql,
                    values,
                    page_size=500
                )

                inserted_records = cursor.rowcount

                # --------------------------------------
                # 8. Verify every source key exists in Silver
                # --------------------------------------

                cursor.execute("""
                    SELECT COUNT(*)
                    FROM (
                        SELECT DISTINCT
                            employee_number,
                            attendance_date
                        FROM bronze.bronze_hr_attendance
                        WHERE batch_id = %s
                    ) b
                    JOIN silver.silver_hr_attendance s
                      ON s.employee_number = TRIM(b.employee_number)
                     AND s.attendance_date = b.attendance_date;
                """, (batch_id,))

                verified_records = cursor.fetchone()[0]

                expected_records = len(unique_records)

                if verified_records != expected_records:
                    raise ValueError(
                        f"Expected {expected_records} distinct records, "
                        f"but only {verified_records} were found in Silver."
                    )

                # --------------------------------------
                # 9. Reject silent corrections
                # --------------------------------------

                cursor.execute("""
                    SELECT COUNT(*)
                    FROM (
                        SELECT DISTINCT ON (
                            employee_number,
                            attendance_date
                        )
                            employee_number,
                            attendance_date,
                            UPPER(TRIM(
                                raw_data->>'attendance_status'
                            )) AS attendance_status,
                            (raw_data->>'work_hours')::NUMERIC
                                AS work_hours,
                            (raw_data->>'overtime_hours')::NUMERIC
                                AS overtime_hours,
                            UPPER(TRIM(
                                raw_data->>'record_type'
                            )) AS record_type
                        FROM bronze.bronze_hr_attendance
                        WHERE batch_id = %s
                        ORDER BY
                            employee_number,
                            attendance_date,
                            source_row_number
                    ) b
                    JOIN silver.silver_hr_attendance s
                      ON s.employee_number = TRIM(b.employee_number)
                     AND s.attendance_date = b.attendance_date
                    WHERE
                        s.attendance_status <> b.attendance_status
                        OR s.work_hours <> b.work_hours
                        OR s.overtime_hours <> b.overtime_hours
                        OR s.record_type <> b.record_type;
                """, (batch_id,))

                conflicting_records = cursor.fetchone()[0]

                if conflicting_records:
                    raise ValueError(
                        f"{conflicting_records} existing attendance "
                        "records have different business values. "
                        "A correction workflow is required."
                    )

                # --------------------------------------
                # 10. Validate batch statistics
                # --------------------------------------

                employees = len({
                    record["employee_number"]
                    for record in unique_records.values()
                })

                dates = len({
                    record["attendance_date"]
                    for record in unique_records.values()
                })

                synthetic = sum(
                    1
                    for record in unique_records.values()
                    if record["record_type"] == "SYNTHETIC"
                )

                if synthetic != expected_records:
                    raise ValueError(
                        "Synthetic attendance validation failed."
                    )

                # --------------------------------------
                # 11. Display results
                # --------------------------------------

                print("\nSILVER ATTENDANCE TRANSFORMATION")
                print("--------------------------------")
                print(f"Batch ID: {batch_id}")
                print(f"Bronze records read: {len(bronze_records)}")
                print(f"Unique source records: {expected_records}")
                print(f"New Silver records inserted: {inserted_records}")
                print(f"Verified Silver records: {verified_records}")
                print(f"Unique employees: {employees}")
                print(f"Unique attendance dates: {dates}")
                print(f"Synthetic records: {synthetic}")
                print(
                    f"Invalid employee matches: "
                    f"{invalid_employee_matches}"
                )
                print(
                    f"Conflicting records: {conflicting_records}"
                )

                print(
                    "\nRESULT: SILVER ATTENDANCE TRANSFORMATION SUCCESSFUL"
                )

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


if __name__ == "__main__":
    transform_attendance()
