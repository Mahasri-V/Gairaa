
import psycopg2
from datetime import timedelta

from config.db_config import DB_CONFIG, validate_db_config
from src.warehouse.scd_manager import (
    apply_scd_type1,
    apply_scd_type2,
)


def test_scd_type1_and_backdated_type2_with_rollback():

    employee_number = 1

    validate_db_config()
    connection = psycopg2.connect(**DB_CONFIG)

    try:
        # ----------------------------------
        # Capture original employee data
        # ----------------------------------

        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    employee_sk,
                    age,
                    gender,
                    business_travel,
                    overtime,
                    effective_start_date,
                    effective_end_date,
                    data_quality_note
                FROM gold.dim_employee
                WHERE employee_number = %s
                  AND is_current = TRUE
                """,
                (employee_number,),
            )

            original = cursor.fetchone()
            assert original is not None, "Employee 1 not found"

            original_sk = original[0]
            original_age = original[1]
            original_gender = original[2]
            original_business_travel = original[3]
            original_overtime = original[4]
            original_start_date = original[5]
            original_end_date = original[6]
            original_note = original[7]

            cursor.execute(
                """
                SELECT COUNT(*)
                FROM gold.dim_employee
                WHERE employee_number = %s
                """,
                (employee_number,),
            )

            original_version_count = cursor.fetchone()[0]

        # ----------------------------------
        # SCD TYPE 1: Correct employee age
        # ----------------------------------

        corrected_age = (
            original_age + 1
            if original_age < 100
            else original_age - 1
        )

        updated_rows = apply_scd_type1(
            connection,
            employee_number,
            changes={"age": corrected_age},
            new_note="Synthetic SCD1 correction test",
        )

        assert updated_rows >= 1

        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT age, data_quality_note
                FROM gold.dim_employee
                WHERE employee_number = %s
                """,
                (employee_number,),
            )

            type1_rows = cursor.fetchall()

            assert len(type1_rows) == original_version_count

            assert all(
                row[0] == corrected_age
                for row in type1_rows
            )

            assert all(
                row[1] == "Synthetic SCD1 correction test"
                for row in type1_rows
            )

        # ----------------------------------
        # SCD TYPE 2: Create a later version
        # ----------------------------------

        later_change_date = (
            original_start_date + timedelta(days=10)
        )

        new_business_travel = (
            "Travel_Rarely"
            if original_business_travel != "Travel_Rarely"
            else "Travel_Frequently"
        )

        apply_scd_type2(
            connection,
            employee_number,
            later_change_date,
            {"business_travel": new_business_travel},
        )

        # ----------------------------------
        # SCD TYPE 2: Apply a backdated change
        # ----------------------------------

        backdated_change_date = (
            original_start_date + timedelta(days=5)
        )

        # overtime is BOOLEAN in PostgreSQL.
        new_overtime = not original_overtime

        old_sk, backdated_sk = apply_scd_type2(
            connection,
            employee_number,
            backdated_change_date,
            {"overtime": new_overtime},
        )

        assert old_sk != backdated_sk

        # ----------------------------------
        # Verify all three date intervals
        # ----------------------------------

        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    employee_sk,
                    age,
                    business_travel,
                    overtime,
                    effective_start_date,
                    effective_end_date,
                    is_current
                FROM gold.dim_employee
                WHERE employee_number = %s
                ORDER BY effective_start_date
                """,
                (employee_number,),
            )

            versions = cursor.fetchall()

            assert len(versions) == original_version_count + 2

            first_version = next(
                row for row in versions
                if row[4] == original_start_date
            )

            backdated_version = next(
                row for row in versions
                if row[4] == backdated_change_date
            )

            later_version = next(
                row for row in versions
                if row[4] == later_change_date
            )

            # Original interval
            assert first_version[5] == (
                backdated_change_date - timedelta(days=1)
            )

            assert first_version[2] == original_business_travel
            assert first_version[3] == original_overtime
            assert first_version[6] is False

            # Backdated interval
            assert backdated_version[5] == (
                later_change_date - timedelta(days=1)
            )

            assert backdated_version[2] == original_business_travel
            assert backdated_version[3] == new_overtime
            assert backdated_version[6] is False
            assert backdated_version[0] == backdated_sk

            # Later interval remains unchanged
            assert later_version[2] == new_business_travel
            assert later_version[3] == original_overtime
            assert later_version[5] == original_end_date
            assert later_version[6] is True

            # SCD Type 1 applies across all versions
            assert all(
                row[1] == corrected_age
                for row in versions
            )

            print("\nBackdated SCD2 validation successful.")
            print("Original interval:", first_version[4:6])
            print("Backdated interval:", backdated_version[4:6])
            print("Later interval:", later_version[4:6])

        # ----------------------------------
        # ROLLBACK all synthetic changes
        # ----------------------------------

        connection.rollback()

        # ----------------------------------
        # Verify original data is restored
        # ----------------------------------

        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    employee_sk,
                    age,
                    gender,
                    business_travel,
                    overtime,
                    effective_start_date,
                    effective_end_date,
                    data_quality_note
                FROM gold.dim_employee
                WHERE employee_number = %s
                  AND is_current = TRUE
                """,
                (employee_number,),
            )

            restored = cursor.fetchone()

            assert restored is not None
            assert restored[0] == original_sk
            assert restored[1] == original_age
            assert restored[2] == original_gender
            assert restored[3] == original_business_travel
            assert restored[4] == original_overtime
            assert restored[5] == original_start_date
            assert restored[6] == original_end_date
            assert restored[7] == original_note

            cursor.execute(
                """
                SELECT COUNT(*)
                FROM gold.dim_employee
                WHERE employee_number = %s
                """,
                (employee_number,),
            )

            assert cursor.fetchone()[0] == original_version_count

        print("Rollback validation successful.")

    finally:
        connection.rollback()
        connection.close()
