"""Additive Airflow DAG for user-triggered Snowflake HR uploads."""

import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator

APP_ROOT = (Path(__file__).resolve().parents[1] / "snowflake_hr_app").resolve()
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


def run_snowflake_upload(dag_run=None):
    from processing.pipeline import UPLOAD_ROOT, process_batch

    conf = getattr(dag_run, "conf", {}) or {}
    required = ("batch_id", "file_path", "source_file", "file_format")
    missing = [key for key in required if not conf.get(key)]
    if missing:
        raise ValueError(f"Upload DAG run is missing fields: {missing}")
    path = Path(conf["file_path"]).resolve()
    if UPLOAD_ROOT not in path.parents or not path.is_file():
        raise ValueError("Uploaded file is missing from the shared Snowflake app upload directory.")
    return process_batch(conf["batch_id"], str(path), conf["source_file"], conf["file_format"])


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
