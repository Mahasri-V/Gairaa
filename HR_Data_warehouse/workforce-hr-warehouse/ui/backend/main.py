import json
import logging
import os
import sys
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import psycopg2
from dotenv import dotenv_values, load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI(
    title="Workforce HR Data Warehouse API",
    version="1.0.0",
)
logger = logging.getLogger(__name__)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]
load_dotenv(BASE_DIR / ".env")
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

transformations_dir_setting = os.getenv("HR_TRANSFORMATIONS_DIR")
if transformations_dir_setting:
    transformations_dir = Path(transformations_dir_setting)
    if not transformations_dir.is_absolute():
        transformations_dir = BASE_DIR / transformations_dir
else:
    transformations_dir = BASE_DIR.parents[2] / "transformations"
TRANSFORMATIONS_DIR = transformations_dir.resolve()
AIRFLOW_TRANSFORMATIONS_ROOT = os.getenv(
    "AIRFLOW_TRANSFORMATIONS_ROOT",
    "/opt/airflow/transformations",
).rstrip("/")
AIRFLOW_API_URL = os.getenv(
    "AIRFLOW_API_URL",
    "http://127.0.0.1:8083",
).rstrip("/")
AIRFLOW_DAG_ID = os.getenv(
    "AIRFLOW_DAG_ID",
    "workforce_hr_warehouse_dag",
)

ALLOWED_EXTENSIONS = {".csv"}
MAX_FILE_SIZE = 50 * 1024 * 1024

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.db_config import DB_CONFIG, validate_db_config
from src.validate_source import EXPECTED_COLUMNS as EMPLOYEE_COLUMNS
from src.etl.attendance_bronze_ingestion import (
    REQUIRED_COLUMNS as ATTENDANCE_COLUMNS,
    read_attendance_records,
)


def _read_dataframe(path: Path) -> pd.DataFrame:
    if path.suffix.lower() != ".csv":
        raise HTTPException(400, "Only CSV files are supported.")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def _normalize_uploaded_file(path: Path, upload_id: str) -> tuple[str, Path]:
    try:
        dataframe = _read_dataframe(path)
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(422, f"Could not read uploaded data: {error}") from error

    columns = set(dataframe.columns)
    if columns == set(EMPLOYEE_COLUMNS):
        source_type = "employee"
        if dataframe["EmployeeNumber"].duplicated().any():
            raise HTTPException(422, "EmployeeNumber values must be unique.")
        if dataframe.apply(lambda column: column.astype(str).str.strip().eq("").any()).any():
            raise HTTPException(422, "CSV rows cannot contain empty fields.")
        numeric_columns = [
            column for column in EMPLOYEE_COLUMNS
            if column not in {
                "Attrition", "BusinessTravel", "Department", "EducationField",
                "Gender", "JobRole", "MaritalStatus", "OverTime", "Over18",
            }
        ]
        for column in numeric_columns:
            if pd.to_numeric(dataframe[column], errors="coerce").isna().any():
                raise HTTPException(422, f"Column {column} must contain numeric values.")
        for column in ("Attrition", "OverTime"):
            if not dataframe[column].str.strip().str.lower().isin({"yes", "no"}).all():
                raise HTTPException(422, f"Column {column} must contain Yes or No.")
        if not dataframe["Gender"].isin({"Male", "Female"}).all():
            raise HTTPException(422, "Gender must be Male or Female.")
    elif ATTENDANCE_COLUMNS.issubset(columns):
        source_type = "attendance"
        try:
            read_attendance_records(path)
        except Exception as error:
            raise HTTPException(422, f"Attendance CSV validation failed: {error}") from error
    else:
        raise HTTPException(
            422,
            "File columns do not match the employee or attendance schema "
            "supported by this warehouse.",
        )

    if dataframe.empty:
        raise HTTPException(422, "Uploaded file contains no data rows.")

    upload_directory = TRANSFORMATIONS_DIR / "data" / "source" / "uploads"
    upload_directory.mkdir(parents=True, exist_ok=True)
    staged_path = upload_directory / f"{upload_id}.csv"
    try:
        dataframe.to_csv(staged_path, index=False, encoding="utf-8")
    except Exception as error:
        staged_path.unlink(missing_ok=True)
        raise HTTPException(422, f"Could not normalize uploaded data: {error}") from error

    return source_type, staged_path


def _airflow_json_request(
    path: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    token: str | None = None,
) -> dict:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = Request(
        f"{AIRFLOW_API_URL}{path}",
        data=body,
        headers=headers,
        method=method,
    )
    try:
        with urlopen(request, timeout=15) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        response_body = error.read().decode("utf-8", errors="replace")
        if error.code == 401:
            raise HTTPException(
                503,
                "Airflow rejected the configured credentials. Set "
                "AIRFLOW_USERNAME and AIRFLOW_PASSWORD in ui/backend/.env "
                "to a valid Airflow account, then restart the backend.",
            ) from error
        raise HTTPException(
            502,
            f"Airflow API returned HTTP {error.code}: {response_body}",
        ) from error
    except (URLError, TimeoutError) as error:
        raise HTTPException(
            503,
            "Airflow API is unavailable. Check AIRFLOW_API_URL and the Airflow service.",
        ) from error


def _airflow_token() -> str:
    placeholder_markers = ("replace_with", "your-airflow-", "your_username", "your_password")

    def is_template(value: str | None) -> bool:
        return not value or any(marker in value.lower() for marker in placeholder_markers)

    env_file = dotenv_values(BASE_DIR / ".env")

    def credential(name: str) -> str | None:
        process_value = os.getenv(name)
        if not is_template(process_value):
            return process_value
        return env_file.get(name) or process_value

    username = credential("AIRFLOW_USERNAME")
    password = credential("AIRFLOW_PASSWORD")
    if (
        is_template(username)
        or is_template(password)
    ):
        raise HTTPException(
            503,
            "Airflow credentials are missing or still template values. Set "
            "AIRFLOW_USERNAME and AIRFLOW_PASSWORD in ui/backend/.env to a "
            "valid Airflow account, then restart the backend.",
        )

    response = _airflow_json_request(
        "/auth/token",
        method="POST",
        payload={"username": username, "password": password},
    )
    token = response.get("access_token")
    if not token:
        raise HTTPException(502, "Airflow did not return an access token.")
    return token


def _trigger_pipeline(token: str, source_type: str, staged_path: Path) -> str:
    try:
        relative_path = staged_path.resolve().relative_to(TRANSFORMATIONS_DIR)
    except ValueError as error:
        raise HTTPException(500, "Staged file is outside the Airflow shared directory.") from error

    container_path = f"{AIRFLOW_TRANSFORMATIONS_ROOT}/{relative_path.as_posix()}"
    run_id = f"upload__{uuid.uuid4().hex}"
    _airflow_json_request(
        f"/api/v2/dags/{AIRFLOW_DAG_ID}/dagRuns",
        method="POST",
        token=token,
        payload={
            "dag_run_id": run_id,
            "conf": {
                "source_type": source_type,
                "batch_id": staged_path.stem,
                f"{source_type}_source_file": container_path,
            },
        },
    )
    return run_id


@app.get("/")
def home():
    return {
        "message": "Workforce HR Data Warehouse API is running",
        "status": "healthy",
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, "No filename provided.")

    original_name = Path(file.filename).name
    extension = Path(original_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Unsupported file format.")

    upload_id = uuid.uuid4().hex
    destination = UPLOAD_DIR / f"{upload_id}{extension}"
    staged_path = None
    total_size = 0

    try:
        with destination.open("wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_size += len(chunk)
                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(413, "File size exceeds the 50 MB limit.")
                output.write(chunk)

        if total_size == 0:
            raise HTTPException(400, "Uploaded file is empty.")

        source_type, staged_path = _normalize_uploaded_file(destination, upload_id)
        token = _airflow_token()
        run_id = _trigger_pipeline(token, source_type, staged_path)
        return {
            "success": True,
            "original_filename": original_name,
            "file_size": total_size,
            "source_type": source_type,
            "batch_id": upload_id,
            "run_id": run_id,
            "status": "QUEUED",
        }
    except HTTPException:
        destination.unlink(missing_ok=True)
        if staged_path:
            staged_path.unlink(missing_ok=True)
        raise
    except Exception as error:
        destination.unlink(missing_ok=True)
        if staged_path:
            staged_path.unlink(missing_ok=True)
        logger.exception("Could not start pipeline for uploaded file %s", original_name)
        raise HTTPException(500, "Upload or pipeline startup failed.") from error
    finally:
        await file.close()


@app.get("/api/runs/{run_id}")
def get_pipeline_run(run_id: str):
    token = _airflow_token()
    encoded_run_id = run_id.replace("/", "%2F")
    run = _airflow_json_request(
        f"/api/v2/dags/{AIRFLOW_DAG_ID}/dagRuns/{encoded_run_id}",
        token=token,
    )
    task_response = _airflow_json_request(
        f"/api/v2/dags/{AIRFLOW_DAG_ID}/dagRuns/{encoded_run_id}/taskInstances",
        token=token,
    )
    if isinstance(task_response, list):
        tasks = task_response
    else:
        tasks = task_response.get(
            "task_instances",
            task_response.get("taskInstances", []),
        )
    return {
        "run_id": run_id,
        "state": run.get("state", "unknown"),
        "tasks": [
            {"task_id": task.get("task_id"), "state": task.get("state", "unknown")}
            for task in tasks
        ],
    }


@app.get("/api/analytics")
def get_analytics():
    try:
        validate_db_config()
        with psycopg2.connect(**DB_CONFIG, connect_timeout=5) as connection:
            with connection.cursor() as cursor:
                cursor.execute("""
                    WITH latest AS (
                        SELECT MAX(date_sk) AS date_sk
                        FROM gold.fact_employee_snapshot
                    )
                    SELECT
                        COUNT(DISTINCT f.employee_sk),
                        COUNT(DISTINCT f.department_sk),
                        COALESCE(ROUND(AVG(f.monthly_income)), 0),
                        COUNT(*) FILTER (WHERE f.attrition),
                        COUNT(*),
                        latest.date_sk,
                        d.full_date::text
                    FROM gold.fact_employee_snapshot f
                    CROSS JOIN latest
                    JOIN gold.dim_date d ON d.date_sk = latest.date_sk
                    WHERE f.date_sk = latest.date_sk
                    GROUP BY latest.date_sk, d.full_date;
                """)
                metrics = cursor.fetchone()
                if not metrics or metrics[4] == 0:
                    raise HTTPException(404, "No processed employee snapshot is available yet.")

                cursor.execute("""
                    SELECT
                        d.department_name,
                        COUNT(*) AS employees,
                        COUNT(*) FILTER (WHERE f.attrition) AS attrition_count,
                        ROUND(
                            100.0 * COUNT(*) FILTER (WHERE f.attrition)
                            / NULLIF(COUNT(*), 0),
                            2
                        ) AS attrition_rate
                    FROM gold.fact_employee_snapshot f
                    JOIN gold.dim_department d
                        ON d.department_sk = f.department_sk
                    WHERE f.date_sk = %s
                    GROUP BY d.department_name
                    ORDER BY employees DESC;
                """, (metrics[5],))
                departments = cursor.fetchall()

                cursor.execute("""
                    SELECT
                        CASE
                            WHEN monthly_income < 3000 THEN 'Below 3,000'
                            WHEN monthly_income < 6000 THEN '3,000–5,999'
                            WHEN monthly_income < 10000 THEN '6,000–9,999'
                            ELSE '10,000+'
                        END AS band,
                        COUNT(*)
                    FROM gold.fact_employee_snapshot
                    WHERE date_sk = %s
                    GROUP BY band
                    ORDER BY MIN(monthly_income);
                """, (metrics[5],))
                salary_bands = cursor.fetchall()

                cursor.execute("""
                    SELECT d.full_date::text, COUNT(DISTINCT f.employee_sk)
                    FROM gold.fact_employee_snapshot f
                    JOIN gold.dim_date d ON d.date_sk = f.date_sk
                    GROUP BY d.full_date
                    ORDER BY d.full_date;
                """)
                workforce_trend = cursor.fetchall()

                cursor.execute("""
                    SELECT
                        COUNT(*),
                        COUNT(*) FILTER (WHERE attendance_status = 'PRESENT'),
                        COUNT(*) FILTER (WHERE attendance_status = 'ABSENT'),
                        COUNT(*) FILTER (WHERE attendance_status = 'LEAVE'),
                        ROUND(
                            100.0 * COUNT(*) FILTER (WHERE attendance_status = 'PRESENT')
                            / NULLIF(COUNT(*) FILTER (
                                WHERE attendance_status IN ('PRESENT', 'ABSENT')
                            ), 0),
                            2
                        )
                    FROM gold.fact_attendance;
                """)
                attendance = cursor.fetchone()

                cursor.execute("""
                    SELECT COUNT(*), COUNT(DISTINCT employee_number),
                           COUNT(*) FILTER (WHERE employee_number IS NULL),
                           COUNT(*) FILTER (WHERE monthly_income < 0)
                    FROM silver.silver_hr_employee
                    WHERE batch_id = (
                        SELECT batch_id FROM silver.silver_hr_employee
                        GROUP BY batch_id ORDER BY MAX(transformed_at) DESC LIMIT 1
                    );
                """)
                quality = cursor.fetchone()

                cursor.execute("""
                    SELECT COUNT(*), COUNT(*) FILTER (WHERE is_current),
                           COUNT(DISTINCT employee_number)
                    FROM gold.dim_employee;
                """)
                scd = cursor.fetchone()

                cursor.execute("""
                    SELECT table_schema, table_name
                    FROM information_schema.tables
                    WHERE table_schema IN ('gold', 'silver', 'bronze')
                      AND table_type = 'BASE TABLE'
                    ORDER BY CASE table_schema WHEN 'bronze' THEN 1
                         WHEN 'silver' THEN 2 ELSE 3 END, table_name;
                """)
                warehouse_tables = [
                    {"layer": row[0], "name": row[1]}
                    for row in cursor.fetchall()
                ]

                return {
                    "metrics": {
                        "employees": metrics[0],
                        "departments": metrics[1],
                        "average_monthly_income": int(metrics[2]),
                        "attrition_count": metrics[3],
                        "attrition_rate": round(100 * metrics[3] / metrics[4], 2),
                        "snapshot_date": metrics[6],
                        "attendance_rate": float(attendance[4] or 0),
                        "attendance_records": attendance[0],
                    },
                    "departments": [
                        {
                            "name": row[0],
                            "employees": row[1],
                            "attrition_count": row[2],
                            "attrition_rate": float(row[3] or 0),
                        }
                        for row in departments
                    ],
                    "salary_bands": [
                        {"band": row[0], "employees": row[1]}
                        for row in salary_bands
                    ],
                    "workforce_trend": [
                        {"date": row[0], "employees": row[1]}
                        for row in workforce_trend
                    ],
                    "attendance": {
                        "records": attendance[0],
                        "present": attendance[1],
                        "absent": attendance[2],
                        "leave": attendance[3],
                    },
                    "data_quality": {
                        "latest_employee_batch_rows": quality[0],
                        "unique_employees": quality[1],
                        "missing_employee_numbers": quality[2],
                        "negative_income_rows": quality[3],
                    },
                    "scd": {
                        "employee_dimension_versions": scd[0],
                        "current_employees": scd[1],
                        "employees_with_history": scd[2],
                        "historical_versions": scd[0] - scd[1],
                    },
                    "warehouse_tables": warehouse_tables,
                }
    except HTTPException:
        raise
    except Exception as error:
        logger.exception("Could not read warehouse analytics")
        raise HTTPException(503, f"Warehouse analytics are unavailable: {error}") from error


@app.get("/api/history")
def get_pipeline_history():
    token = _airflow_token()
    response = _airflow_json_request(
        f"/api/v2/dags/{AIRFLOW_DAG_ID}/dagRuns?limit=10&order_by=-start_date",
        token=token,
    )
    runs = response.get("dag_runs", [])
    return {
        "runs": [
            {
                "run_id": run.get("dag_run_id"),
                "state": run.get("state"),
                "started_at": run.get("start_date"),
                "ended_at": run.get("end_date"),
                "source_type": (run.get("conf") or {}).get("source_type"),
            }
            for run in runs
        ]
    }
