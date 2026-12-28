
import psycopg2
from datetime import timedelta

from config.db_config import DB_CONFIG, validate_db_config
from src.warehouse.load_employee_dimension import (
    fetch_current_employees,
    load_employees,
)


def test_employee_dimension_scd1_scd2_integration():

    employee_number = 1

    validate_db_config()
    connection = psycopg2.connect(**DB_CONFIG)

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT employee_sk, employee_number, age, gender,
                       marital_status, business_travel, overtime,
                       department_sk, job_sk, education_sk,
                       source_row_hash, effective_start_date
                FROM gold.dim_employee
                WHERE employee_number = %s
                  AND is_current = TRUE
                """,
                (employee_number,),
            )

            original = cursor.fetchone()
            assert original is not None

            columns = [
                description[0]
                for description in cursor.description
            ]
            original_employee = dict(zip(columns, original))

            cursor.execute(
                """
                SELECT COUNT(*)
                FROM gold.dim_employee
                WHERE employee_number = %s
                """,
                (employee_number,),
            )
            original_version_count = cursor.fetchone()[0]

        # Create a synthetic source record.
        synthetic_employee = original_employee.copy()

        synthetic_employee["age"] = (
            original_employee["age"] + 1
            if original_employee["age"] < 100
            else original_employee["age"] - 1
        )

        synthetic_employee["business_travel"] = (
            "Travel_Rarely"
            if original_employee["business_travel"] != "Travel_Rarely"
            else "Travel_Frequently"
        )

        synthetic_employee["snapshot_date"] = (
            original_employee["effective_start_date"]
            + timedelta(days=1)
        )

        synthetic_employee["row_hash"] = (
            "a" * 64
        )

        # Fetch and lock the current employee.
        current_employees = fetch_current_employees(
            connection,
            {employee_number},
        )

        # Execute the actual loader logic.
        stats = load_employees(
            connection,
            [synthetic_employee],
            current_employees,
        )

        assert stats["scd1_updated"] == 1
        assert stats["scd2_updated"] == 1
        assert stats["inserted"] == 0

        with connection.cursor() as cursor:

            cursor.execute(
                """
                SELECT employee_sk, age, business_travel,
                       effective_start_date, effective_end_date,
                       is_current
                FROM gold.dim_employee
                WHERE employee_number = %s
                ORDER BY effective_start_date, employee_sk
                """,
                (employee_number,),
            )

            versions = cursor.fetchall()

            assert len(versions) == original_version_count + 1

            old_version = next(
                row for row in versions
                if row[0] == original_employee["employee_sk"]
            )

            current_version = next(
                row for row in versions
                if row[5] is True
            )

            # SCD1 must update age in all versions.
            assert all(
                row[1] == synthetic_employee["age"]
                for row in versions
            )

            # SCD2 must close the old version.
            assert old_version[4] == (
                synthetic_employee["snapshot_date"]
                - timedelta(days=1)
            )
            assert old_version[5] is False

            # SCD2 must create a new current version.
            assert current_version[0] != old_version[0]
            assert current_version[2] == (
                synthetic_employee["business_travel"]
            )
            assert current_version[3] == (
                synthetic_employee["snapshot_date"]
            )
            assert current_version[5] is True

        # Roll back all synthetic changes.
        connection.rollback()

        # Verify the original database state.
        with connection.cursor() as cursor:

            cursor.execute(
                """
                SELECT employee_sk, age, business_travel,
                       effective_start_date, is_current
                FROM gold.dim_employee
                WHERE employee_number = %s
                  AND is_current = TRUE
                """,
                (employee_number,),
            )

            restored = cursor.fetchone()

            assert restored[0] == original_employee["employee_sk"]
            assert restored[1] == original_employee["age"]
            assert restored[2] == original_employee["business_travel"]
            assert restored[3] == original_employee["effective_start_date"]
            assert restored[4] is True

            cursor.execute(
                """
                SELECT COUNT(*)
                FROM gold.dim_employee
                WHERE employee_number = %s
                """,
                (employee_number,),
            )

            assert cursor.fetchone()[0] == original_version_count

    finally:
        connection.rollback()
        connection.close()
