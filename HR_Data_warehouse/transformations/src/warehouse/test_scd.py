
import sys
from pathlib import Path
from datetime import timedelta

import psycopg2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config.db_config import DB_CONFIG, validate_db_config
from src.warehouse.scd_manager import (
    apply_scd_type1,
    apply_scd_type2,
)


def run_scd_test():
    connection = None

    try:
        validate_db_config()
        connection = psycopg2.connect(**DB_CONFIG)

        print("=" * 60)
        print("SCD TYPE 1 AND TYPE 2 TEST")
        print("=" * 60)

        employee_number = "1"

        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT employee_sk, business_travel,
                       effective_start_date, data_quality_note
                FROM gold.dim_employee
                WHERE employee_number = %s
                  AND is_current = TRUE;
                """,
                (employee_number,)
            )
            original = cursor.fetchone()

        if original is None:
            raise RuntimeError("Test employee was not found.")

        original_sk, old_travel, start_date, original_note = original
        change_date = start_date + timedelta(days=1)

        # ------------------------------------------------
        # TEST 1: SCD TYPE 1
        # ------------------------------------------------
        print("\nTEST 1: SCD TYPE 1")

        updated_count = apply_scd_type1(
            connection,
            employee_number,
            "Synthetic Type 1 correction test"
        )

        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM gold.dim_employee
                WHERE employee_number = %s
                  AND data_quality_note =
                      'Synthetic Type 1 correction test';
                """,
                (employee_number,)
            )
            type1_count = cursor.fetchone()[0]

        assert updated_count >= 1
        assert type1_count >= 1

        print("Type 1 update: PASS")
        print(f"Rows updated: {updated_count}")

        # ------------------------------------------------
        # TEST 2: SCD TYPE 2
        # ------------------------------------------------
        print("\nTEST 2: SCD TYPE 2")

        travel_options = [
            "Travel_Rarely",
            "Travel_Frequently",
            "Non-Travel",
        ]

        new_travel = next(
            value for value in travel_options
            if value != old_travel
        )

        old_sk, new_sk = apply_scd_type2(
            connection,
            employee_number,
            change_date,
            {"business_travel": new_travel}
        )

        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT employee_sk,
                       business_travel,
                       effective_start_date,
                       effective_end_date,
                       is_current,
                       data_quality_note
                FROM gold.dim_employee
                WHERE employee_number = %s
                ORDER BY effective_start_date;
                """,
                (employee_number,)
            )
            versions = cursor.fetchall()

        assert len(versions) == 2
        assert versions[0][0] == old_sk
        assert versions[1][0] == new_sk
        assert old_sk != new_sk
        assert versions[0][4] is False
        assert versions[1][4] is True
        assert versions[0][3] == change_date - timedelta(days=1)
        assert versions[1][2] == change_date
        assert versions[1][1] == new_travel

        print("Type 2 version creation: PASS")
        print(f"Old employee_sk: {old_sk}")
        print(f"New employee_sk: {new_sk}")
        print(f"Old business travel: {old_travel}")
        print(f"New business travel: {new_travel}")
        print(f"Change date: {change_date}")
        print("Old version closed: PASS")
        print("New current version created: PASS")

        # ------------------------------------------------
        # ROLLBACK: KEEP WAREHOUSE UNCHANGED
        # ------------------------------------------------
        connection.rollback()

        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM gold.dim_employee
                WHERE employee_number = %s;
                """,
                (employee_number,)
            )
            final_count = cursor.fetchone()[0]

            cursor.execute(
                """
                SELECT data_quality_note
                FROM gold.dim_employee
                WHERE employee_number = %s
                  AND is_current = TRUE;
                """,
                (employee_number,)
            )
            final_note = cursor.fetchone()[0]

        assert final_count == 1
        assert final_note == original_note

        print("\nROLLBACK VERIFICATION: PASS")
        print("Synthetic changes were not permanently saved.")
        print("\nRESULT: SCD TYPE 1 AND TYPE 2 TESTS PASSED")

    except Exception as error:
        if connection:
            connection.rollback()

        print(f"\nSCD TEST FAILED: {error}")
        raise

    finally:
        if connection:
            connection.close()


if __name__ == "__main__":
    run_scd_test()
