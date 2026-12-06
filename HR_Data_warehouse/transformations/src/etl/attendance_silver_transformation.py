
import json
from pathlib import Path

import psycopg2
from psycopg2.extras import execute_values

import sys
sys.path.append(str(Path(__file__).resolve().parents[2]))

from config.db_config import DB_CONFIG, validate_db_config


def transform_attendance():
    validate_db_config()

    conn = psycopg2.connect(**DB_CONFIG)

    try:
        with conn:
            with conn.cursor() as cursor:

                # Get only the latest Bronze attendance batch.
                cursor.execute("""
                    SELECT batch_id::text
                    FROM bronze.bronze_hr_attendance
                    GROUP BY batch_id
                    ORDER BY MAX(ingested_at) DESC
                    LIMIT 1;
                """)

                result = cursor.fetchone()

                if not result:
                    raise ValueError("No Bronze attendance batch found.")

                batch_id = result[0]

                # Read the latest batch.
                cursor.execute("""
                    SELECT
                        source_row_number,
                        employee_number,
                        attendance_date,
                        row_hash,
                        raw_data
                    FROM bronze.bronze_hr_attendance
                    WHERE batch_id = %s
                    ORDER BY source_row_number;
                """, (batch_id,))

                bronze_records = cursor.fetchall()

                if not bronze_records:
                    raise ValueError("Latest Bronze batch is empty.")

                values = []

                for row in bronze_records:
                    source_row_number, employee_number, attendance_date, row_hash, raw_data = row

                    if isinstance(raw_data, str):
                        raw_data = json.loads(raw_data)

                    status = str(raw_data["attendance_status"]).strip().upper()
                    work_hours = float(raw_data["work_hours"])
                    overtime_hours = float(raw_data["overtime_hours"])
                    record_type = str(raw_data["record_type"]).strip().upper()

                    if status not in ("PRESENT", "ABSENT", "LEAVE"):
                        raise ValueError(
                            f"Invalid attendance status: {status}"
                        )

                    if record_type != "SYNTHETIC":
                        raise ValueError(
                            f"Unexpected record type: {record_type}"
                        )

                    if not 0 <= work_hours <= 24:
                        raise ValueError("Invalid work hours.")

                    if not 0 <= overtime_hours <= 24:
                        raise ValueError("Invalid overtime hours.")

                    if status != "PRESENT" and (
                        work_hours != 0 or overtime_hours != 0
                    ):
                        raise ValueError(
                            "Absent/leave records must have zero work hours."
                        )

                    values.append((
                        batch_id,
                        source_row_number,
                        str(employee_number),
                        attendance_date,
                        status,
                        work_hours,
                        overtime_hours,
                        record_type,
                        row_hash
                    ))

                # Check that every attendance record matches an employee
                # version valid on that attendance date.
                cursor.execute("""
                    SELECT COUNT(*)
                    FROM bronze.bronze_hr_attendance b
                    WHERE b.batch_id = %s
                      AND NOT EXISTS (
                          SELECT 1
                          FROM gold.dim_employee e
                          WHERE e.employee_number::TEXT = b.employee_number
                            AND b.attendance_date
                                BETWEEN e.effective_start_date
                                AND e.effective_end_date
                      );
                """, (batch_id,))

                invalid_employee_matches = cursor.fetchone()[0]

                if invalid_employee_matches != 0:
                    raise ValueError(
                        f"{invalid_employee_matches} attendance records "
                        "do not match a valid employee version."
                    )

                # Insert transformed records.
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
                    ON CONFLICT (
                        batch_id,
                        employee_number,
                        attendance_date
                    ) DO NOTHING;
                """

                execute_values(
                    cursor,
                    insert_sql,
                    values,
                    page_size=500
                )

                # Verify inserted batch.
                cursor.execute("""
                    SELECT
                        COUNT(*),
                        COUNT(DISTINCT employee_number),
                        COUNT(DISTINCT attendance_date),
                        COUNT(*) FILTER (
                            WHERE record_type = 'SYNTHETIC'
                        ),
                        COUNT(DISTINCT (
                            employee_number,
                            attendance_date
                        ))
                    FROM silver.silver_hr_attendance
                    WHERE batch_id = %s;
                """, (batch_id,))

                total, employees, dates, synthetic, unique_pairs = (
                    cursor.fetchone()
                )

                if total != len(values):
                    raise ValueError(
                        f"Expected {len(values)} records, found {total}."
                    )

                if synthetic != total or unique_pairs != total:
                    raise ValueError(
                        "Synthetic record or duplicate validation failed."
                    )

                print("\nSILVER ATTENDANCE TRANSFORMATION")
                print("--------------------------------")
                print(f"Batch ID: {batch_id}")
                print(f"Bronze records read: {len(bronze_records)}")
                print(f"Silver records verified: {total}")
                print(f"Unique employees: {employees}")
                print(f"Unique attendance dates: {dates}")
                print(f"Synthetic records: {synthetic}")
                print(f"Invalid employee matches: {invalid_employee_matches}")
                print("Duplicate employee/date records: 0")
                print(
                    "\nRESULT: SILVER ATTENDANCE TRANSFORMATION SUCCESSFUL"
                )

    finally:
        conn.close()


if __name__ == "__main__":
    transform_attendance()
