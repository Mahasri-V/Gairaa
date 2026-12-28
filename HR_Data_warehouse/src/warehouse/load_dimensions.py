
import sys
from pathlib import Path

import psycopg2
from psycopg2.extras import execute_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config.db_config import DB_CONFIG, validate_db_config


def correct_education_constraint(connection):
    """
    Education level alone is not unique.
    The combination of education level and field is unique.
    """

    with connection.cursor() as cursor:
        cursor.execute("""
            ALTER TABLE gold.dim_education
            DROP CONSTRAINT IF EXISTS dim_education_education_level_key;

            ALTER TABLE gold.dim_education
            DROP CONSTRAINT IF EXISTS uq_dim_education_level_field;

            ALTER TABLE gold.dim_education
            ADD CONSTRAINT uq_dim_education_level_field
            UNIQUE (education_level, education_field);
        """)


def load_departments(connection):
    with connection.cursor() as cursor:
        cursor.execute("""
            INSERT INTO gold.dim_department (department_name)
            SELECT DISTINCT department
            FROM silver.silver_hr_employee
            ON CONFLICT (department_name) DO NOTHING;
        """)


def load_jobs(connection):
    with connection.cursor() as cursor:
        cursor.execute("""
            INSERT INTO gold.dim_job (job_role, job_level)
            SELECT DISTINCT job_role, job_level
            FROM silver.silver_hr_employee
            ON CONFLICT (job_role, job_level) DO NOTHING;
        """)


def load_education(connection):
    with connection.cursor() as cursor:
        cursor.execute("""
            INSERT INTO gold.dim_education (
                education_level,
                education_field
            )
            SELECT DISTINCT education, education_field
            FROM silver.silver_hr_employee
            ON CONFLICT (education_level, education_field)
            DO NOTHING;
        """)


def load_dates(connection):
    with connection.cursor() as cursor:
        cursor.execute("""
            INSERT INTO gold.dim_date (
                date_sk,
                full_date,
                year,
                month,
                day,
                quarter
            )
            SELECT DISTINCT
                TO_CHAR(snapshot_date, 'YYYYMMDD')::INTEGER,
                snapshot_date,
                EXTRACT(YEAR FROM snapshot_date)::SMALLINT,
                EXTRACT(MONTH FROM snapshot_date)::SMALLINT,
                EXTRACT(DAY FROM snapshot_date)::SMALLINT,
                EXTRACT(QUARTER FROM snapshot_date)::SMALLINT
            FROM silver.silver_hr_employee
            ON CONFLICT (date_sk) DO NOTHING;
        """)


def get_table_counts(connection):
    tables = [
        "dim_department",
        "dim_job",
        "dim_education",
        "dim_date"
    ]

    counts = {}

    with connection.cursor() as cursor:
        for table in tables:
            cursor.execute(
                f"SELECT COUNT(*) FROM gold.{table};"
            )
            counts[table] = cursor.fetchone()[0]

    return counts


def run_dimension_loading():
    connection = None

    try:
        validate_db_config()

        print("=" * 60)
        print("WORKFORCE HR - GOLD DIMENSION LOADING")
        print("=" * 60)

        connection = psycopg2.connect(**DB_CONFIG)

        # Correct the education dimension's unique key.
        correct_education_constraint(connection)

        # Load all dimension tables.
        load_departments(connection)
        load_jobs(connection)
        load_education(connection)
        load_dates(connection)

        connection.commit()

        counts = get_table_counts(connection)

        print("\nGOLD DIMENSION TABLE COUNTS")

        for table, count in counts.items():
            print(f"{table}: {count}")

        if any(count == 0 for count in counts.values()):
            raise RuntimeError(
                "One or more dimension tables are empty."
            )

        print("\nRESULT: GOLD DIMENSIONS LOADED SUCCESSFULLY")
        print("=" * 60)

    except Exception as error:
        if connection:
            connection.rollback()

        print(f"\nDIMENSION LOADING FAILED: {error}")
        sys.exit(1)

    finally:
        if connection:
            connection.close()


if __name__ == "__main__":
    run_dimension_loading()
