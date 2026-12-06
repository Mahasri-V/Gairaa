
import hashlib
import importlib
import json
import os
import subprocess
import sys
import uuid

from datetime import datetime, timedelta
from pathlib import Path

import psycopg2
from dotenv import load_dotenv

from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path("/opt/airflow/transformations")

SOURCE_ROOT = PROJECT_ROOT / "data" / "source"

EMPLOYEE_SOURCE = (
    SOURCE_ROOT / "WA_Fn-UseC_-HR-Employee-Attrition.csv.csv"
)

DAG_ID = "workforce_hr_warehouse_dag"

TASK_TIMEOUT = timedelta(minutes=10)


# ==================================================
# 2. DATABASE CONFIGURATION
# ==================================================

def get_db_config():

    # The warehouse compose file and the Airflow worker need different host
    # and port values, but they must use the same database and password.
    # The transformations .env is mounted into the worker with this project.
    load_dotenv(PROJECT_ROOT / ".env", override=True)

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    import config.db_config as db_config
    importlib.reload(db_config)

    db_config.validate_db_config()

    return db_config.DB_CONFIG


# ==================================================
# 3. EMPLOYEE SOURCE HASH GENERATION
# ==================================================

def calculate_employee_hash(record):

    canonical_record = json.dumps(
        record,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":")
    )

    return hashlib.sha256(
        canonical_record.encode("utf-8")
    ).hexdigest()


def get_source_file(dag_run, source_type, default_source):

    conf = getattr(dag_run, "conf", {}) or {}

    if conf.get("source_type") != source_type:
        return default_source

    configured_path = conf.get(f"{source_type}_source_file")

    if not configured_path:
        raise ValueError(f"{source_type} source file is missing from DAG run configuration.")

    source_file = Path(configured_path).resolve()
    upload_directory = (SOURCE_ROOT / "uploads").resolve()

    if upload_directory not in source_file.parents:
        raise ValueError("Uploaded source file is outside the configured upload directory.")

    if not source_file.is_file():
        raise FileNotFoundError(f"Uploaded source file not found: {source_file}")

    return source_file


def get_batch_id(dag_run):
    conf = getattr(dag_run, "conf", {}) or {}
    configured_id = conf.get("batch_id")
    if configured_id:
        return str(uuid.UUID(str(configured_id)))
    run_id = getattr(dag_run, "run_id", None) or "manual-run"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{DAG_ID}:{run_id}"))


def get_employee_source_hashes(source_file=EMPLOYEE_SOURCE):

    if not source_file.is_file():
        raise FileNotFoundError(
            f"Employee source file not found: {source_file}"
        )

    hashes = []

    with source_file.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        import csv

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("Employee CSV header is missing.")

        for record in reader:
            hashes.append(calculate_employee_hash(record))

    if not hashes:
        raise ValueError("Employee CSV contains no records.")

    return sorted(hashes)


# ==================================================
# 4. EXISTING EMPLOYEE BRONZE BATCH VALIDATION
# ==================================================

def find_matching_batch(connection, table_name, source_hashes):

    allowed_tables = {
        "bronze.bronze_hr_employee",
    }

    if table_name not in allowed_tables:
        raise ValueError("Invalid Bronze table.")

    with connection.cursor() as cursor:

        cursor.execute(f"""
            SELECT batch_id::text
            FROM {table_name}
            GROUP BY batch_id
            ORDER BY MAX(ingested_at) DESC;
        """)

        batches = [
            row[0]
            for row in cursor.fetchall()
        ]

        for batch_id in batches:

            cursor.execute(f"""
                SELECT row_hash
                FROM {table_name}
                WHERE batch_id = %s;
            """, (batch_id,))

            existing_hashes = sorted(
                row[0].strip()
                for row in cursor.fetchall()
            )

            if existing_hashes == source_hashes:
                return batch_id

    return None


# ==================================================
# 5. PYTHON SCRIPT EXECUTION
# ==================================================

def run_script(relative_path, environment_overrides=None):

    script_path = PROJECT_ROOT / relative_path

    if not script_path.is_file():
        raise FileNotFoundError(
            f"Script not found: {script_path}"
        )

    environment = os.environ.copy()

    existing_pythonpath = environment.get("PYTHONPATH", "")

    environment["PYTHONPATH"] = (
        str(PROJECT_ROOT)
        if not existing_pythonpath
        else str(PROJECT_ROOT) + os.pathsep + existing_pythonpath
    )
    if environment_overrides:
        environment.update(environment_overrides)

    database = get_db_config()
    environment.update({
        "POSTGRES_HOST": database["host"],
        "POSTGRES_PORT": str(database["port"]),
        "POSTGRES_DB": database["database"],
        "POSTGRES_USER": database["user"],
        "POSTGRES_PASSWORD": database["password"],
    })

    print(f"Running: {relative_path}")

    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(PROJECT_ROOT),
        env=environment,
        check=True,
        timeout=TASK_TIMEOUT.total_seconds()
    )

    print(f"Completed: {relative_path}")


# ==================================================
# 6. EMPLOYEE BRONZE INGESTION
# ==================================================

def guard_employee_bronze(dag_run=None):

    conf = getattr(dag_run, "conf", {}) or {}
    is_uploaded_source = conf.get("source_type") in {"employee", "attendance"}
    source_file = get_source_file(
        dag_run,
        "employee",
        EMPLOYEE_SOURCE
    )
    source_hashes = get_employee_source_hashes(source_file)

    connection = psycopg2.connect(**get_db_config())

    try:

        matching_batch = find_matching_batch(
            connection,
            "bronze.bronze_hr_employee",
            source_hashes
        )

        if matching_batch:

            print(
                "Employee ingestion skipped. "
                f"Identical batch already exists: {matching_batch}"
            )

            return

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT COUNT(*)
                FROM bronze.bronze_hr_employee;
            """)

            existing_count = cursor.fetchone()[0]

        if existing_count > 0 and not is_uploaded_source:

            raise RuntimeError(
                "Employee source differs from existing Bronze data. "
                "Manual review is required before replacing the default source."
            )

    finally:
        connection.close()

    run_script(
        "src/etl/bronze_ingestion.py",
        {
            "HR_EMPLOYEE_SOURCE_FILE": str(source_file),
            "HR_BATCH_ID": get_batch_id(dag_run),
        }
    )


# ==================================================
# 7. ATTENDANCE BRONZE INGESTION
# ==================================================

def guard_attendance_bronze(dag_run=None):

    """
    Attendance ingestion uses row-level hash comparison
    inside attendance_bronze_ingestion.py.

    Identical records are skipped.
    New employee/date records are inserted.
    Changed existing records are rejected for review.

    Do not compare the entire source CSV with one old batch:
    doing so would block valid incremental additions.
    """

    source_file = get_source_file(
        dag_run,
        "attendance",
        SOURCE_ROOT / "synthetic" / "attendance_dec_2026_jan_2027.csv"
    )
    run_script(
        "src/etl/attendance_bronze_ingestion.py",
        {
            "HR_ATTENDANCE_SOURCE_FILE": str(source_file),
            "HR_BATCH_ID": get_batch_id(dag_run),
        }
    )


# ==================================================
# 8. EMPLOYEE PIPELINE TASKS
# ==================================================

def validate_source(dag_run=None):
    source_file = get_source_file(
        dag_run,
        "employee",
        EMPLOYEE_SOURCE
    )
    run_script(
        "src/validate_source.py",
        {"HR_EMPLOYEE_SOURCE_FILE": str(source_file)}
    )


def validate_run_source(dag_run=None):
    conf = getattr(dag_run, "conf", {}) or {}
    source_type = conf.get("source_type", "employee")
    if source_type not in {"employee", "attendance"}:
        raise ValueError(f"Unsupported source_type: {source_type}")
    print(f"Validated upload source type: {source_type}; running both warehouse paths.")
    return source_type


def transform_employee_silver():
    run_script("src/etl/silver_transformation.py")


def load_dimensions():
    run_script("src/warehouse/load_dimensions.py")


def load_employee_dimension():
    run_script("src/warehouse/load_employee_dimension.py")


def load_employee_fact():
    run_script("src/warehouse/load_employee_fact.py")


# ==================================================
# 9. ATTENDANCE SILVER TRANSFORMATION
# ==================================================

def transform_attendance_silver():
    run_script("src/etl/attendance_silver_transformation.py")


# ==================================================
# 10. ATTENDANCE DATE DIMENSION
# ==================================================

def ensure_attendance_dates():

    connection = psycopg2.connect(**get_db_config())

    try:

        with connection:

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

                        TO_CHAR(
                            s.attendance_date,
                            'YYYYMMDD'
                        )::INTEGER,

                        s.attendance_date,

                        EXTRACT(
                            YEAR FROM s.attendance_date
                        )::SMALLINT,

                        EXTRACT(
                            MONTH FROM s.attendance_date
                        )::SMALLINT,

                        EXTRACT(
                            DAY FROM s.attendance_date
                        )::SMALLINT,

                        EXTRACT(
                            QUARTER FROM s.attendance_date
                        )::SMALLINT

                    FROM silver.silver_hr_attendance s

                    ON CONFLICT (date_sk) DO NOTHING;
                """)

                cursor.execute("""
                    SELECT COUNT(DISTINCT s.attendance_date)

                    FROM silver.silver_hr_attendance s

                    LEFT JOIN gold.dim_date d
                        ON d.full_date = s.attendance_date

                    WHERE d.date_sk IS NULL;
                """)

                missing_dates = cursor.fetchone()[0]

                if missing_dates != 0:

                    raise RuntimeError(
                        f"{missing_dates} attendance dates "
                        "are missing from gold.dim_date."
                    )

                print(
                    "Attendance date dimension validation passed."
                )

    finally:
        connection.close()


# ==================================================
# 11. ATTENDANCE FACT LOADING
# ==================================================

def load_attendance_fact():
    run_script("src/warehouse/load_attendance_fact.py")


# ==================================================
# 12. DEFAULT CONFIGURATION
# ==================================================

DEFAULT_ARGS = {
    "owner": "workforce_data_engineering",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=1),
}


# ==================================================
# 13. AIRFLOW DAG DEFINITION
# ==================================================

with DAG(

    dag_id=DAG_ID,

    description=(
        "End-to-end Workforce HR Dimensional "
        "Warehouse ETL Pipeline"
    ),

    start_date=datetime(2026, 12, 3),

    schedule=None,

    catchup=False,

    max_active_runs=1,

    default_args=DEFAULT_ARGS,

    dagrun_timeout=timedelta(minutes=30),

    tags=[
        "HR",
        "ETL",
        "PostgreSQL",
        "Bronze",
        "Silver",
        "Gold"
    ]

) as dag:

    # Validate the upload type, then run both warehouse paths so every task
    # completes. The selected upload is used by its matching Bronze loader;
    # the other loader uses its configured default source.

    source_validation_task = PythonOperator(
        task_id="validate_run_source",
        python_callable=validate_run_source,
    )

    # Employee source validation

    validate_task = PythonOperator(
        task_id="validate_source",
        python_callable=validate_source,
        execution_timeout=TASK_TIMEOUT
    )

    # Employee Bronze

    employee_bronze_task = PythonOperator(
        task_id="employee_bronze_ingestion",
        python_callable=guard_employee_bronze,
        execution_timeout=TASK_TIMEOUT
    )

    # Employee Silver

    employee_silver_task = PythonOperator(
        task_id="employee_silver_transformation",
        python_callable=transform_employee_silver,
        execution_timeout=TASK_TIMEOUT
    )

    # Dimensions

    dimensions_task = PythonOperator(
        task_id="load_dimensions",
        python_callable=load_dimensions,
        execution_timeout=TASK_TIMEOUT
    )

    # Employee dimension with SCD

    employee_dimension_task = PythonOperator(
        task_id="load_employee_dimension",
        python_callable=load_employee_dimension,
        execution_timeout=TASK_TIMEOUT
    )

    # Employee snapshot fact

    employee_fact_task = PythonOperator(
        task_id="load_employee_snapshot_fact",
        python_callable=load_employee_fact,
        execution_timeout=TASK_TIMEOUT
    )

    # Attendance Bronze

    attendance_bronze_task = PythonOperator(
        task_id="attendance_bronze_ingestion",
        python_callable=guard_attendance_bronze,
        execution_timeout=TASK_TIMEOUT
    )

    # Attendance Silver

    attendance_silver_task = PythonOperator(
        task_id="attendance_silver_transformation",
        python_callable=transform_attendance_silver,
        execution_timeout=TASK_TIMEOUT
    )

    # Attendance date dimension

    attendance_dates_task = PythonOperator(
        task_id="ensure_attendance_date_dimension",
        python_callable=ensure_attendance_dates,
        execution_timeout=TASK_TIMEOUT
    )

    # Attendance fact

    attendance_fact_task = PythonOperator(
        task_id="load_attendance_fact",
        python_callable=load_attendance_fact,
        execution_timeout=TASK_TIMEOUT
    )

    # ==================================================
    # 14. TASK DEPENDENCIES
    # ==================================================

    source_validation_task >> validate_task

    validate_task >> employee_bronze_task >> employee_silver_task
    employee_silver_task >> dimensions_task >> employee_dimension_task
    employee_dimension_task >> [employee_fact_task, attendance_bronze_task]
    attendance_bronze_task >> attendance_silver_task >> attendance_dates_task
    attendance_dates_task >> attendance_fact_task
