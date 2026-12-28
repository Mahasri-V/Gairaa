"""Additive Airflow DAG for user-triggered Snowflake HR uploads."""

import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = (REPO_ROOT / "snowflake_hr_app").resolve()
for _path in (str(REPO_ROOT), str(APP_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def run_snowflake_upload(dag_run=None):
    from processing.pipeline import UPLOAD_ROOT, process_batch

    conf = getattr(dag_run, "conf", {}) or {}
    required = ("batch_id", "file_path", "source_file", "file_format")
    missing = [key for key in required if not str(conf.get(key) or "").strip()]
    if missing:
        raise ValueError(f"Upload DAG run is missing required fields: {missing}")

    fmt = str(conf["file_format"]).strip().lower().lstrip(".")
    supported_formats = {"csv", "xlsx", "xls", "json", "parquet"}
    if fmt not in supported_formats:
        raise ValueError(
            f"Unsupported file_format '{conf['file_format']}'. Supported formats: {sorted(supported_formats)}."
        )

    path = Path(str(conf["file_path"])).resolve()
    if UPLOAD_ROOT not in path.parents:
        raise ValueError(
            f"Uploaded file_path '{path}' is outside the configured upload root '{UPLOAD_ROOT}'."
        )
    if not path.is_file():
        raise ValueError(
            f"Uploaded file '{path}' does not exist in the configured upload root '{UPLOAD_ROOT}'."
        )
    return process_batch(str(conf["batch_id"]).strip(), str(path), str(conf["source_file"]).strip(), fmt)


with DAG(
    dag_id="workforce_hr_snowflake_upload_dag",
    description="Process uploaded HR files through Snowflake Bronze, Silver, and Gold.",
    start_date=datetime(2025, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=4,
    default_args={"owner": "workforce_data_engineering", "retries": 1,
                  "retry_delay": timedelta(minutes=1)},
    dagrun_timeout=timedelta(hours=2),
    tags=["HR", "Snowflake", "Bronze", "Silver", "Gold", "Upload"],
) as dag:
    process_task = PythonOperator(
        task_id="snowflake_bronze_silver_gold",
        python_callable=run_snowflake_upload,
        execution_timeout=timedelta(hours=2),
    )
