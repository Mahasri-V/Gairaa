
from pathlib import Path
import sys

import psycopg2

sys.path.append(str(Path(__file__).resolve().parents[2]))

from config.db_config import DB_CONFIG, validate_db_config


def load_attendance_fact():
    validate_db_config()
    conn = psycopg2.connect(**DB_CONFIG)

    try:
        with conn:
            with conn.cursor() as cursor:

                # 1. Find the latest Silver attendance batch.
                cursor.execute("""
                    SELECT batch_id::text
                    FROM silver.silver_hr_attendance
                    GROUP BY batch_id
                    ORDER BY MAX(transformed_at) DESC
                    LIMIT 1;
                """)

                result = cursor.fetchone()

                if not result:
                    raise ValueError("No Silver attendance batch found.")

                batch_id = result[0]

                # 2. Get the expected Silver batch statistics.
                cursor.execute("""
                    SELECT
                        COUNT(*),
                        COUNT(DISTINCT employee_number),
                        COUNT(DISTINCT attendance_date),
                        MIN(attendance_date),
                        MAX(attendance_date)
                    FROM silver.silver_hr_attendance
                    WHERE batch_id = %s;
                """, (batch_id,))

                (
                    expected_count,
                    expected_employees,
                    expected_dates,
                    start_date,
                    end_date
                ) = cursor.fetchone()

                if expected_count == 0:
                    raise ValueError("Selected Silver batch is empty.")

                # 3. Check that every Silver row resolves to exactly
                # one employee SCD2 version and one date dimension row.
                cursor.execute("""
                    SELECT COUNT(*)
                    FROM silver.silver_hr_attendance s
                    WHERE s.batch_id = %s
                      AND (
                          (
                              SELECT COUNT(*)
                              FROM gold.dim_employee e
                              WHERE e.employee_number::TEXT =
                                    s.employee_number
                                AND s.attendance_date
                                    BETWEEN e.effective_start_date
                                    AND e.effective_end_date
                          ) <> 1
                          OR
                          (
                              SELECT COUNT(*)
                              FROM gold.dim_date d
                              WHERE d.full_date = s.attendance_date
                          ) <> 1
                      );
                """, (batch_id,))

                unresolved = cursor.fetchone()[0]

                if unresolved != 0:
                    raise ValueError(
                        f"{unresolved} Silver records have unresolved "
                        "or ambiguous dimension mappings."
                    )

                # 4. Load the attendance fact table.
                cursor.execute("""
                    INSERT INTO gold.fact_attendance (
                        employee_sk,
                        date_sk,
                        department_sk,
                        attendance_status,
                        work_hours,
                        overtime_hours,
                        record_type
                    )
                    SELECT
                        e.employee_sk,
                        d.date_sk,
                        e.department_sk,
                        s.attendance_status,
                        s.work_hours,
                        s.overtime_hours,
                        s.record_type
                    FROM silver.silver_hr_attendance s
                    JOIN gold.dim_employee e
                      ON e.employee_number::TEXT = s.employee_number
                     AND s.attendance_date
                         BETWEEN e.effective_start_date
                         AND e.effective_end_date
                    JOIN gold.dim_date d
                      ON d.full_date = s.attendance_date
                    WHERE s.batch_id = %s
                    ON CONFLICT (employee_sk, date_sk) DO NOTHING;
                """, (batch_id,))

                inserted_count = cursor.rowcount

                # 5. Verify every Silver row has an exact matching
                # Gold fact record.
                cursor.execute("""
                    SELECT COUNT(*)
                    FROM silver.silver_hr_attendance s
                    JOIN gold.dim_employee e
                      ON e.employee_number::TEXT = s.employee_number
                     AND s.attendance_date
                         BETWEEN e.effective_start_date
                         AND e.effective_end_date
                    JOIN gold.dim_date d
                      ON d.full_date = s.attendance_date
                    JOIN gold.fact_attendance f
                      ON f.employee_sk = e.employee_sk
                     AND f.date_sk = d.date_sk
                    WHERE s.batch_id = %s
                      AND f.department_sk = e.department_sk
                      AND f.attendance_status = s.attendance_status
                      AND f.work_hours = s.work_hours
                      AND f.overtime_hours = s.overtime_hours
                      AND f.record_type = s.record_type;
                """, (batch_id,))

                matched_count = cursor.fetchone()[0]

                if matched_count != expected_count:
                    raise ValueError(
                        f"Silver/Gold mismatch: expected "
                        f"{expected_count}, matched {matched_count}."
                    )

                # 6. Get verified Gold attendance statistics.
                cursor.execute("""
                    SELECT
                        COUNT(*),
                        COUNT(DISTINCT f.employee_sk),
                        COUNT(DISTINCT f.date_sk),
                        COUNT(*) FILTER (
                            WHERE f.record_type = 'SYNTHETIC'
                        ),
                        COUNT(*) FILTER (
                            WHERE f.attendance_status = 'PRESENT'
                        ),
                        COUNT(*) FILTER (
                            WHERE f.attendance_status = 'ABSENT'
                        ),
                        COUNT(*) FILTER (
                            WHERE f.attendance_status = 'LEAVE'
                        )
                    FROM silver.silver_hr_attendance s
                    JOIN gold.dim_employee e
                      ON e.employee_number::TEXT = s.employee_number
                     AND s.attendance_date
                         BETWEEN e.effective_start_date
                         AND e.effective_end_date
                    JOIN gold.dim_date d
                      ON d.full_date = s.attendance_date
                    JOIN gold.fact_attendance f
                      ON f.employee_sk = e.employee_sk
                     AND f.date_sk = d.date_sk
                    WHERE s.batch_id = %s
                      AND f.department_sk = e.department_sk
                      AND f.attendance_status = s.attendance_status
                      AND f.work_hours = s.work_hours
                      AND f.overtime_hours = s.overtime_hours
                      AND f.record_type = s.record_type;
                """, (batch_id,))

                (
                    total,
                    employees,
                    dates,
                    synthetic,
                    present,
                    absent,
                    leave
                ) = cursor.fetchone()

                if synthetic != expected_count:
                    raise ValueError(
                        "Not all verified attendance records are synthetic."
                    )

                if present + absent + leave != expected_count:
                    raise ValueError(
                        "Attendance status totals do not match expected rows."
                    )

                if employees != expected_employees:
                    raise ValueError("Employee count validation failed.")

                if dates != expected_dates:
                    raise ValueError("Attendance date count validation failed.")

                print("\nGOLD ATTENDANCE FACT LOAD")
                print("-------------------------")
                print(f"Batch ID: {batch_id}")
                print(f"Period: {start_date} to {end_date}")
                print(f"New rows inserted: {inserted_count}")
                print(f"Expected Silver records: {expected_count}")
                print(f"Matched Gold records: {matched_count}")
                print(f"Unique employees: {employees}")
                print(f"Unique attendance dates: {dates}")
                print(f"Synthetic records: {synthetic}")
                print(f"Present records: {present}")
                print(f"Absent records: {absent}")
                print(f"Leave records: {leave}")
                print(f"Unresolved dimension records: {unresolved}")
                print("\nRESULT: GOLD ATTENDANCE FACT LOAD SUCCESSFUL")

    finally:
        conn.close()


if __name__ == "__main__":
    load_attendance_fact()
