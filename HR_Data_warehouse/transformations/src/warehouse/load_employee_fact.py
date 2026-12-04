
import sys
from pathlib import Path

import psycopg2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config.db_config import DB_CONFIG, validate_db_config


def get_latest_batch_id(connection):
    """Get the latest successfully transformed employee batch."""

    query = """
        SELECT batch_id
        FROM silver.silver_hr_employee
        GROUP BY batch_id
        ORDER BY MAX(transformed_at) DESC
        LIMIT 1;
    """

    with connection.cursor() as cursor:
        cursor.execute(query)
        result = cursor.fetchone()

    if result is None:
        raise RuntimeError("No employee records found in Silver.")

    return result[0]


def validate_source_mappings(connection, batch_id):
    """
    Verify that every Silver employee has exactly one
    effective-date employee dimension match and one date match.
    """

    query = """
        SELECT
            COUNT(*) AS expected_records,
            COUNT(DISTINCT s.employee_number) AS unique_employees,

            COUNT(*) FILTER (
                WHERE employee_match.match_count <> 1
            ) AS invalid_employee_matches,

            COUNT(*) FILTER (
                WHERE date_match.match_count <> 1
            ) AS invalid_date_matches

        FROM silver.silver_hr_employee s

        CROSS JOIN LATERAL (
            SELECT COUNT(*) AS match_count
            FROM gold.dim_employee e
            WHERE e.employee_number = s.employee_number::INTEGER
              AND s.snapshot_date BETWEEN
                  e.effective_start_date
                  AND e.effective_end_date
        ) employee_match

        CROSS JOIN LATERAL (
            SELECT COUNT(*) AS match_count
            FROM gold.dim_date d
            WHERE d.full_date = s.snapshot_date
        ) date_match

        WHERE s.batch_id = %s;
    """

    with connection.cursor() as cursor:
        cursor.execute(query, (batch_id,))
        result = cursor.fetchone()

    (
        expected_records,
        unique_employees,
        invalid_employee_matches,
        invalid_date_matches,
    ) = result

    if expected_records == 0:
        raise RuntimeError("Latest Silver batch contains no records.")

    if invalid_employee_matches != 0:
        raise RuntimeError(
            f"{invalid_employee_matches} Silver records do not "
            "have exactly one matching SCD2 employee version."
        )

    if invalid_date_matches != 0:
        raise RuntimeError(
            f"{invalid_date_matches} Silver records do not "
            "have exactly one matching date dimension record."
        )

    if expected_records != unique_employees:
        raise RuntimeError(
            "Duplicate employee records detected in the Silver batch."
        )

    return expected_records, unique_employees


def load_employee_snapshot_fact(connection, batch_id):
    """
    Load employee snapshot facts using the employee version
    effective on the snapshot date.
    """

    query = """
        INSERT INTO gold.fact_employee_snapshot (
            employee_sk,
            date_sk,
            department_sk,
            job_sk,
            monthly_income,
            daily_rate,
            hourly_rate,
            monthly_rate,
            years_at_company,
            total_working_years,
            years_in_current_role,
            attrition
        )

        SELECT
            e.employee_sk,
            d.date_sk,
            e.department_sk,
            e.job_sk,
            s.monthly_income,
            s.daily_rate,
            s.hourly_rate,
            s.monthly_rate,
            s.years_at_company,
            s.total_working_years,
            s.years_in_current_role,
            s.attrition

        FROM silver.silver_hr_employee s

        INNER JOIN gold.dim_employee e
            ON e.employee_number = s.employee_number::INTEGER
            AND s.snapshot_date BETWEEN
                e.effective_start_date
                AND e.effective_end_date

        INNER JOIN gold.dim_date d
            ON d.full_date = s.snapshot_date

        WHERE s.batch_id = %s

        ON CONFLICT (employee_sk, date_sk)
        DO NOTHING;
    """

    with connection.cursor() as cursor:
        cursor.execute(query, (batch_id,))
        return cursor.rowcount


def verify_fact_table(connection, batch_id, expected_records):
    """
    Verify that every employee snapshot from the latest
    Silver batch exists in the fact table with the correct
    effective-date employee surrogate key.
    """

    query = """
        SELECT
            COUNT(*) AS matched_records,
            COUNT(DISTINCT f.employee_sk) AS unique_employees,
            COUNT(DISTINCT f.date_sk) AS snapshot_dates,

            COUNT(*) FILTER (
                WHERE f.monthly_income IS DISTINCT FROM s.monthly_income
                   OR f.daily_rate IS DISTINCT FROM s.daily_rate
                   OR f.hourly_rate IS DISTINCT FROM s.hourly_rate
                   OR f.monthly_rate IS DISTINCT FROM s.monthly_rate
                   OR f.years_at_company IS DISTINCT FROM s.years_at_company
                   OR f.total_working_years
                        IS DISTINCT FROM s.total_working_years
                   OR f.years_in_current_role
                        IS DISTINCT FROM s.years_in_current_role
                   OR f.attrition IS DISTINCT FROM s.attrition
            ) AS mismatched_records

        FROM silver.silver_hr_employee s

        INNER JOIN gold.dim_employee e
            ON e.employee_number = s.employee_number::INTEGER
            AND s.snapshot_date BETWEEN
                e.effective_start_date
                AND e.effective_end_date

        INNER JOIN gold.dim_date d
            ON d.full_date = s.snapshot_date

        INNER JOIN gold.fact_employee_snapshot f
            ON f.employee_sk = e.employee_sk
            AND f.date_sk = d.date_sk

        WHERE s.batch_id = %s;
    """

    with connection.cursor() as cursor:
        cursor.execute(query, (batch_id,))
        result = cursor.fetchone()

    (
        matched_records,
        unique_employees,
        snapshot_dates,
        mismatched_records,
    ) = result

    if matched_records != expected_records:
        raise RuntimeError(
            f"Expected {expected_records} fact records, "
            f"but found {matched_records} matching records."
        )

    if unique_employees != expected_records:
        raise RuntimeError(
            "Fact employee count does not match the Silver batch."
        )

    if mismatched_records != 0:
        raise RuntimeError(
            f"Found {mismatched_records} fact records "
            "with mismatched measures."
        )

    return (
        matched_records,
        unique_employees,
        snapshot_dates,
        mismatched_records,
    )


def run_fact_loading():
    connection = None

    try:
        validate_db_config()

        print("=" * 65)
        print("WORKFORCE HR - EMPLOYEE SNAPSHOT FACT LOADING")
        print("=" * 65)

        connection = psycopg2.connect(**DB_CONFIG)

        # Identify the latest Silver batch.
        batch_id = get_latest_batch_id(connection)

        print(f"\nLatest Silver batch: {batch_id}")

        # Validate mappings before inserting facts.
        expected_records, expected_employees = (
            validate_source_mappings(connection, batch_id)
        )

        print(f"Expected records: {expected_records}")
        print(f"Expected employees: {expected_employees}")

        # Insert using effective-date SCD2 matching.
        inserted = load_employee_snapshot_fact(
            connection,
            batch_id
        )

        # Validate before committing.
        (
            matched_records,
            unique_employees,
            snapshot_dates,
            mismatched_records,
        ) = verify_fact_table(
            connection,
            batch_id,
            expected_records
        )

        connection.commit()

        print("\nLOADING RESULTS")
        print("-" * 65)
        print(f"New fact records inserted: {inserted}")
        print(f"Verified fact records: {matched_records}")
        print(f"Unique employees: {unique_employees}")
        print(f"Snapshot dates: {snapshot_dates}")
        print(f"Mismatched records: {mismatched_records}")

        print("\nRESULT: EMPLOYEE SNAPSHOT FACT LOADED SUCCESSFULLY")
        print("=" * 65)

    except Exception as error:

        if connection:
            connection.rollback()

        print(f"\nFACT LOADING FAILED: {error}")
        sys.exit(1)

    finally:
        if connection:
            connection.close()


if __name__ == "__main__":
    run_fact_loading()
