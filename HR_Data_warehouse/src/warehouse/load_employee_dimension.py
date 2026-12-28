
import sys
from pathlib import Path

import psycopg2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config.db_config import DB_CONFIG, validate_db_config
from src.warehouse.scd_manager import (
    SCD1_FIELDS,
    SCD2_FIELDS,
    apply_scd_type1,
    apply_scd_type2,
)


def prepare_employee_dimension(connection):
    """Ensure employee dimension metadata columns exist."""

    with connection.cursor() as cursor:
        cursor.execute("""
            ALTER TABLE gold.dim_employee
            ADD COLUMN IF NOT EXISTS source_row_hash CHAR(64);

            ALTER TABLE gold.dim_employee
            ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ
            DEFAULT CURRENT_TIMESTAMP;
        """)


def fetch_latest_silver_batch_id(connection):
    """Get the most recently transformed employee batch."""

    query = """
        SELECT batch_id
        FROM silver.silver_hr_employee
        GROUP BY batch_id
        ORDER BY MAX(transformed_at) DESC, batch_id DESC
        LIMIT 1;
    """

    with connection.cursor() as cursor:
        cursor.execute(query)
        result = cursor.fetchone()

    if result is None:
        raise RuntimeError(
            "No transformed employee batch exists in Silver."
        )

    return result[0]


def fetch_latest_silver_employees(connection, batch_id):
    """Read employees and resolve Gold dimension keys."""

    query = """
        SELECT
            s.employee_number::INTEGER AS employee_number,
            s.age,
            s.gender,
            s.marital_status,
            s.business_travel,
            s.overtime,
            d.department_sk,
            j.job_sk,
            e.education_sk,
            s.snapshot_date,
            s.row_hash
        FROM silver.silver_hr_employee s
        LEFT JOIN gold.dim_department d
            ON d.department_name = s.department
        LEFT JOIN gold.dim_job j
            ON j.job_role = s.job_role
            AND j.job_level = s.job_level
        LEFT JOIN gold.dim_education e
            ON e.education_level = s.education
            AND e.education_field = s.education_field
        WHERE s.batch_id = %s
        ORDER BY s.employee_number;
    """

    with connection.cursor() as cursor:
        cursor.execute(query, (batch_id,))
        columns = [
            description[0]
            for description in cursor.description
        ]
        rows = [
            dict(zip(columns, row))
            for row in cursor.fetchall()
        ]

    if not rows:
        raise RuntimeError(
            f"No employee records found in Silver batch {batch_id}."
        )

    return rows


def validate_source_employees(employees):
    """Validate source records before loading."""

    employee_numbers = [
        employee["employee_number"]
        for employee in employees
    ]

    if len(employee_numbers) != len(set(employee_numbers)):
        raise RuntimeError(
            "Duplicate employee numbers found in Silver."
        )

    snapshot_dates = {
        employee["snapshot_date"]
        for employee in employees
    }

    if None in snapshot_dates or len(snapshot_dates) != 1:
        raise RuntimeError(
            "Batch must contain exactly one valid snapshot date."
        )

    for employee in employees:

        if employee["row_hash"] is None:
            raise RuntimeError(
                f"Missing row hash for employee "
                f"{employee['employee_number']}."
            )

        if len(str(employee["row_hash"]).strip()) != 64:
            raise RuntimeError(
                f"Invalid SHA-256 row hash for employee "
                f"{employee['employee_number']}."
            )

        missing = [
            key
            for key in (
                "department_sk",
                "job_sk",
                "education_sk",
            )
            if employee[key] is None
        ]

        if missing:
            raise RuntimeError(
                f"Missing dimension mappings for employee "
                f"{employee['employee_number']}: {missing}"
            )

        if employee["age"] is None or not 18 <= employee["age"] <= 100:
            raise RuntimeError(
                f"Invalid age for employee "
                f"{employee['employee_number']}."
            )

        if employee["gender"] not in {"Male", "Female"}:
            raise RuntimeError(
                f"Invalid gender for employee "
                f"{employee['employee_number']}."
            )

    return set(employee_numbers), next(iter(snapshot_dates))


def fetch_current_employees(connection, employee_numbers):
    """Fetch and lock current employee dimension records."""

    query = """
        SELECT
            employee_sk,
            employee_number,
            age,
            gender,
            marital_status,
            business_travel,
            overtime,
            department_sk,
            job_sk,
            education_sk,
            source_row_hash
        FROM gold.dim_employee
        WHERE employee_number = ANY(%s)
          AND is_current = TRUE
        ORDER BY employee_number
        FOR UPDATE;
    """

    with connection.cursor() as cursor:
        cursor.execute(query, (list(employee_numbers),))
        columns = [
            description[0]
            for description in cursor.description
        ]
        rows = [
            dict(zip(columns, row))
            for row in cursor.fetchall()
        ]

    return {
        row["employee_number"]: row
        for row in rows
    }


def insert_new_employee(connection, employee):
    """Insert the first employee dimension version."""

    query = """
        INSERT INTO gold.dim_employee (
            employee_number,
            age,
            gender,
            marital_status,
            business_travel,
            overtime,
            department_sk,
            job_sk,
            education_sk,
            effective_start_date,
            effective_end_date,
            is_current,
            source_row_hash,
            updated_at
        )
        VALUES (
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s,
            DATE '9999-12-31',
            TRUE,
            %s,
            CURRENT_TIMESTAMP
        );
    """

    with connection.cursor() as cursor:
        cursor.execute(
            query,
            (
                employee["employee_number"],
                employee["age"],
                employee["gender"],
                employee["marital_status"],
                employee["business_travel"],
                employee["overtime"],
                employee["department_sk"],
                employee["job_sk"],
                employee["education_sk"],
                employee["snapshot_date"],
                employee["row_hash"],
            ),
        )


def refresh_source_metadata(connection, employee_sk, row_hash):
    """Refresh the source hash and update timestamp."""

    query = """
        UPDATE gold.dim_employee
        SET
            source_row_hash = %s,
            updated_at = CURRENT_TIMESTAMP
        WHERE employee_sk = %s
          AND source_row_hash IS DISTINCT FROM %s;
    """

    with connection.cursor() as cursor:
        cursor.execute(query, (row_hash, employee_sk, row_hash))
        return cursor.rowcount


def load_employees(connection, employees, current_employees):
    """Apply SCD1 corrections and SCD2 historical changes."""

    stats = {
        "inserted": 0,
        "scd1_updated": 0,
        "scd2_updated": 0,
        "unchanged": 0,
        "metadata_refreshed": 0,
    }

    for employee in employees:

        employee_number = employee["employee_number"]
        current = current_employees.get(employee_number)

        # Insert a new employee.
        if current is None:
            insert_new_employee(connection, employee)
            stats["inserted"] += 1
            continue

        # Step 1: Detect SCD1 corrections.
        scd1_changes = {
            field: employee[field]
            for field in SCD1_FIELDS
            if current[field] != employee[field]
        }

        if scd1_changes:
            apply_scd_type1(
                connection,
                employee_number,
                changes=scd1_changes,
            )

            # Update the in-memory current record.
            # SCD1 updates all versions without changing employee_sk.
            current.update(scd1_changes)

            stats["scd1_updated"] += 1

        # Step 2: Detect SCD2 historical changes.
        scd2_changes = {
            field: employee[field]
            for field in SCD2_FIELDS
            if current[field] != employee[field]
        }

        if scd2_changes:
            apply_scd_type2(
                connection,
                employee_number,
                employee["snapshot_date"],
                scd2_changes,
                employee["row_hash"],
            )

            stats["scd2_updated"] += 1
            continue

        # Step 3: Refresh metadata if no SCD2 change occurred.
        # SCD1 changes are already applied.
        if refresh_source_metadata(
            connection,
            current["employee_sk"],
            employee["row_hash"],
        ):
            stats["metadata_refreshed"] += 1

        if not scd1_changes:
            stats["unchanged"] += 1

    return stats


def verify_employee_dimension(connection, expected_employee_numbers):
    """Verify employee keys, current versions and date intervals."""

    with connection.cursor() as cursor:

        cursor.execute("""
            SELECT
                COUNT(*),
                COUNT(DISTINCT employee_number),
                COUNT(*) FILTER (WHERE is_current = TRUE),
                COUNT(*) FILTER (
                    WHERE department_sk IS NULL
                       OR job_sk IS NULL
                       OR education_sk IS NULL
                ),
                COUNT(*) FILTER (
                    WHERE is_current = TRUE
                      AND effective_end_date <> DATE '9999-12-31'
                ),
                COUNT(*) FILTER (
                    WHERE effective_start_date > effective_end_date
                )
            FROM gold.dim_employee;
        """)

        (
            total_records,
            unique_employees,
            current_count,
            missing_keys,
            invalid_current_dates,
            invalid_intervals,
        ) = cursor.fetchone()

        cursor.execute("""
            SELECT employee_number
            FROM gold.dim_employee
            WHERE is_current = TRUE;
        """)

        actual_employee_numbers = {
            row[0] for row in cursor.fetchall()
        }

        cursor.execute("""
            WITH employee_versions AS (
                SELECT
                    employee_number,
                    effective_start_date,
                    effective_end_date,
                    LAG(effective_end_date) OVER (
                        PARTITION BY employee_number
                        ORDER BY effective_start_date, employee_sk
                    ) AS previous_end_date
                FROM gold.dim_employee
            )
            SELECT COUNT(*)
            FROM employee_versions
            WHERE previous_end_date IS NOT NULL
              AND previous_end_date >= effective_start_date;
        """)

        overlapping_versions = cursor.fetchone()[0]

    if actual_employee_numbers != expected_employee_numbers:
        missing = expected_employee_numbers - actual_employee_numbers
        unexpected = actual_employee_numbers - expected_employee_numbers

        raise RuntimeError(
            f"Current employee set mismatch. "
            f"Missing: {len(missing)}, unexpected: {len(unexpected)}."
        )

    if unique_employees != current_count:
        raise RuntimeError(
            "Employee natural-key/current-version validation failed."
        )

    if any((
        missing_keys,
        invalid_current_dates,
        invalid_intervals,
        overlapping_versions,
    )):
        raise RuntimeError(
            "Employee dimension integrity validation failed: "
            f"missing keys={missing_keys}, "
            f"invalid current dates={invalid_current_dates}, "
            f"invalid intervals={invalid_intervals}, "
            f"overlapping versions={overlapping_versions}."
        )

    return (
        total_records,
        unique_employees,
        current_count,
        missing_keys,
        invalid_current_dates,
        invalid_intervals,
        overlapping_versions,
    )


def run_employee_dimension_loading():

    connection = None

    try:
        validate_db_config()

        print("=" * 65)
        print("WORKFORCE HR - EMPLOYEE DIMENSION LOADING")
        print("=" * 65)

        connection = psycopg2.connect(**DB_CONFIG)

        prepare_employee_dimension(connection)

        batch_id = fetch_latest_silver_batch_id(connection)
        print(f"\nSelected Silver batch: {batch_id}")

        employees = fetch_latest_silver_employees(
            connection,
            batch_id,
        )

        expected_employee_numbers, snapshot_date = (
            validate_source_employees(employees)
        )

        print(f"Snapshot observation date: {snapshot_date}")
        print(f"Source employees: {len(employees)}")

        current_employees = fetch_current_employees(
            connection,
            expected_employee_numbers,
        )

        stats = load_employees(
            connection,
            employees,
            current_employees,
        )

        verification = verify_employee_dimension(
            connection,
            expected_employee_numbers,
        )

        (
            total_records,
            unique_employees,
            current_count,
            missing_keys,
            invalid_current_dates,
            invalid_intervals,
            overlapping_versions,
        ) = verification

        connection.commit()

        print("\nLOADING RESULTS")
        print("-" * 65)
        print(f"New employees inserted : {stats['inserted']}")
        print(f"SCD1 corrections       : {stats['scd1_updated']}")
        print(f"SCD2 versions created  : {stats['scd2_updated']}")
        print(f"Unchanged employees    : {stats['unchanged']}")
        print(f"Metadata refreshed     : {stats['metadata_refreshed']}")

        print("\nDIMENSION VALIDATION")
        print("-" * 65)
        print(f"Total dimension records: {total_records}")
        print(f"Unique employees       : {unique_employees}")
        print(f"Current employees      : {current_count}")
        print(f"Missing dimension keys : {missing_keys}")
        print(f"Invalid current dates  : {invalid_current_dates}")
        print(f"Invalid date intervals : {invalid_intervals}")
        print(f"Overlapping versions   : {overlapping_versions}")

        print("\nRESULT: EMPLOYEE DIMENSION LOADED SUCCESSFULLY")
        print("=" * 65)

    except Exception as error:

        if connection:
            connection.rollback()

        print(f"\nEMPLOYEE DIMENSION LOADING FAILED: {error}")
        sys.exit(1)

    finally:
        if connection:
            connection.close()


if __name__ == "__main__":
    run_employee_dimension_loading()
