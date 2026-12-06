"""FastAPI upload, pipeline monitoring and Snowflake Gold analytics APIs."""

import json
import os
from decimal import Decimal
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

APP_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(APP_ROOT / ".env")

from processing.connection import connect
from processing.files import inspect_file
from processing.pipeline import UPLOAD_ROOT, ensure_objects, process_batch, register_batch

MAX_UPLOAD_BYTES = int(os.getenv("HR_UPLOAD_MAX_MB", "200")) * 1024 * 1024
ALLOWED_FORMATS = {"csv", "xlsx", "xls", "json", "parquet"}

app = FastAPI(title="Snowflake HR Data Warehouse API", version="1.0.0")
_default_cors_origins = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
)
_configured_cors_origins = tuple(
    origin.strip()
    for origin in os.getenv("HR_CORS_ORIGINS", "").split(",")
    if origin.strip()
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(dict.fromkeys((*_default_cors_origins, *_configured_cors_origins))),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _batch_dict(row):
    keys = ("batch_id", "source_file", "file_format", "dataset_type", "status",
            "total_records", "bronze_records", "silver_valid_records", "rejected_records",
            "duplicate_records", "gold_records", "error_details", "created_at", "started_at", "completed_at")
    return dict(zip(keys, row))


def _get_batch(batch_id):
    connection = connect()
    try:
        with connection.cursor() as cursor:
            cursor.execute("""SELECT BATCH_ID,SOURCE_FILE,FILE_FORMAT,DATASET_TYPE,STATUS,
                TOTAL_RECORDS,BRONZE_RECORDS,SILVER_VALID_RECORDS,REJECTED_RECORDS,
                DUPLICATE_RECORDS,GOLD_RECORDS,ERROR_DETAILS,CREATED_AT,STARTED_AT,COMPLETED_AT
                FROM WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH WHERE BATCH_ID=%s""", (batch_id,))
            row = cursor.fetchone()
            return _batch_dict(row) if row else None
    finally:
        connection.close()


def _json_value(value):
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


def _selected_batch(connection, batch_id=None):
    with connection.cursor() as cursor:
        if batch_id:
            cursor.execute(
                "SELECT BATCH_ID,STATUS FROM WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH WHERE BATCH_ID=%s",
                (batch_id,),
            )
        else:
            cursor.execute(
                """SELECT BATCH_ID,STATUS FROM WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH
                   WHERE STATUS='SUCCEEDED' ORDER BY COMPLETED_AT DESC,CREATED_AT DESC LIMIT 1"""
            )
        row = cursor.fetchone()
    if batch_id and not row:
        raise HTTPException(status_code=404, detail="Upload batch not found.")
    return (row[0], row[1]) if row else (None, None)


def _variant_text(*keys):
    expressions = [f"NULLIF(CLEAN_DATA:\"{key}\"::STRING,'')" for key in keys]
    return "COALESCE(" + ",".join(expressions) + ")"


def _date_variant(*keys):
    expressions = []
    for key in keys:
        value = f"CLEAN_DATA:\"{key}\"::STRING"
        for pattern in ("YYYY-MM-DD", "MM/DD/YYYY", "DD/MM/YYYY", "YYYY/MM/DD", "DD-MM-YYYY", "MM-DD-YYYY"):
            expressions.append(f"TRY_TO_DATE({value},'{pattern}')")
    return "COALESCE(" + ",".join(expressions) + ")"


@app.get("/api/health")
def health():
    connection = None
    try:
        connection = connect()
        with connection.cursor() as cursor:
            cursor.execute("SELECT CURRENT_ACCOUNT(),CURRENT_USER(),CURRENT_DATABASE(),CURRENT_SCHEMA(),CURRENT_WAREHOUSE(),CURRENT_ROLE()")
            context = cursor.fetchone()
        return {"status": "ok", "warehouse": "snowflake", "account": context[0],
                "user": context[1], "database": context[2], "schema": context[3],
                "warehouse_name": context[4], "role": context[5]}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Snowflake unavailable: {type(exc).__name__}: {exc}") from exc
    finally:
        if connection:
            connection.close()


@app.post("/api/uploads")
async def upload_files(files: Annotated[list[UploadFile], File(...) ]):
    if not files or len(files) > 10:
        raise HTTPException(status_code=400, detail="Choose between 1 and 10 files per upload.")
    results = []
    for upload in files:
        source_name = Path(upload.filename or "upload").name
        extension = Path(source_name).suffix.lower().lstrip(".")
        if extension not in ALLOWED_FORMATS:
            raise HTTPException(status_code=415, detail=f"Unsupported file format for {source_name}.")
        batch_id = str(uuid.uuid4())
        path = UPLOAD_ROOT / f"{batch_id}.{extension}"
        UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
        size = 0
        try:
            with path.open("wb") as target:
                while True:
                    chunk = await upload.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail=f"{source_name} exceeds the configured upload limit.")
                    target.write(chunk)
            preview = inspect_file(path, extension)
            register_batch(batch_id, source_name, extension)
            results.append({
                "batch_id": batch_id,
                "file_name": source_name,
                "file_format": extension,
                "file_size": size,
                "status": "VALIDATED",
                "total_records": preview["records"],
                "columns": preview["columns"],
                "schema": preview["schema"],
                "preview": preview["preview"],
            })
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Could not validate {source_name}: {exc}") from exc
        finally:
            await upload.close()
    return {"uploads": results}


@app.post("/api/batches/{batch_id}/run", status_code=202)
def run_batch(batch_id: str, background_tasks: BackgroundTasks):
    try:
        uuid.UUID(batch_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid batch ID.") from exc
    batch = _get_batch(batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found.")
    if batch["status"] not in {"VALIDATED", "FAILED"}:
        raise HTTPException(status_code=409, detail=f"Batch is already {batch['status']}.")
    extension = batch["file_format"].lower()
    path = (UPLOAD_ROOT / f"{batch_id}.{extension}").resolve()
    if UPLOAD_ROOT.resolve() not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="Staged upload file is unavailable.")
    airflow_url = os.getenv("HR_SNOWFLAKE_AIRFLOW_API_URL")
    if airflow_url:
        try:
            from urllib.request import Request, urlopen
            user = os.getenv("HR_SNOWFLAKE_AIRFLOW_USERNAME", "")
            password = os.getenv("HR_SNOWFLAKE_AIRFLOW_PASSWORD", "")
            import base64
            headers = {"Content-Type": "application/json"}
            if user:
                credential = base64.b64encode(f"{user}:{password}".encode()).decode()
                headers["Authorization"] = f"Basic {credential}"
            worker_upload_root = Path(os.getenv("HR_SNOWFLAKE_AIRFLOW_UPLOAD_ROOT", str(UPLOAD_ROOT))).resolve()
            worker_path = worker_upload_root / path.name
            payload = json.dumps({"dag_run_id": f"upload__{batch_id}", "conf": {
                "batch_id": batch_id, "file_path": str(worker_path), "source_file": batch["source_file"],
                "file_format": extension,
            }}).encode()
            request = Request(f"{airflow_url.rstrip('/')}/api/v1/dags/workforce_hr_snowflake_upload_dag/dagRuns",
                              data=payload, headers=headers, method="POST")
            connection = connect()
            try:
                with connection.cursor() as cursor:
                    cursor.execute("UPDATE WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH SET STATUS='QUEUED', UPDATED_AT=CURRENT_TIMESTAMP() WHERE BATCH_ID=%s", (batch_id,))
                connection.commit()
            finally:
                connection.close()
            with urlopen(request, timeout=15) as response:
                response.read()
        except Exception as exc:
            try:
                connection = connect()
                try:
                    with connection.cursor() as cursor:
                        cursor.execute("""UPDATE WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH
                            SET STATUS='FAILED', ERROR_DETAILS=%s, COMPLETED_AT=CURRENT_TIMESTAMP(),
                                UPDATED_AT=CURRENT_TIMESTAMP() WHERE BATCH_ID=%s""",
                            (f"Airflow trigger failed: {exc}"[:4000], batch_id))
                    connection.commit()
                finally:
                    connection.close()
            except Exception:
                pass
            raise HTTPException(status_code=502, detail=f"Airflow trigger failed: {exc}") from exc
        return {"batch_id": batch_id, "status": "QUEUED", "orchestrator": "airflow"}
    background_tasks.add_task(process_batch, batch_id, str(path), batch["source_file"], extension)
    return {"batch_id": batch_id, "status": "QUEUED", "orchestrator": "fastapi-background-task"}


@app.get("/api/batches")
def batch_history(limit: int = 50):
    if limit < 1 or limit > 200:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 200.")
    connection = connect()
    try:
        with connection.cursor() as cursor:
            cursor.execute("""SELECT BATCH_ID,SOURCE_FILE,FILE_FORMAT,DATASET_TYPE,STATUS,
                TOTAL_RECORDS,BRONZE_RECORDS,SILVER_VALID_RECORDS,REJECTED_RECORDS,
                DUPLICATE_RECORDS,GOLD_RECORDS,ERROR_DETAILS,CREATED_AT,STARTED_AT,COMPLETED_AT
                FROM WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH ORDER BY CREATED_AT DESC LIMIT %s""", (limit,))
            return {"batches": [_batch_dict(row) for row in cursor.fetchall()]}
    finally:
        connection.close()


@app.get("/api/batches/{batch_id}")
def batch_status(batch_id: str):
    batch = _get_batch(batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found.")
    return batch


@app.get("/api/quality")
def quality_report(batch_id: str | None = None):
    connection = connect()
    try:
        selected_id, selected_status = _selected_batch(connection, batch_id)
        if not selected_id:
            return {"batch_id": None, "batch_status": None, "total_records": 0, "valid_records": 0,
                    "invalid_records": 0, "rejected_records": 0, "duplicate_records": 0,
                    "missing_values": 0, "invalid_email_records": 0, "invalid_date_records": 0,
                    "invalid_salary_records": 0, "invalid_department_or_category_records": 0,
                    "error_count": 0, "quality_percentage": 0.0, "reconciled": True,
                    "by_status": [], "metrics": [], "errors_by_reason": [], "rejected_rows": []}
        with connection.cursor() as cursor:
            cursor.execute("SELECT COUNT(*) FROM WORKFORCE_HR_DW.BRONZE.APP_UPLOAD_RECORD WHERE BATCH_ID=%s",
                           (selected_id,))
            total_records = int(cursor.fetchone()[0] or 0)
            cursor.execute("""SELECT COALESCE(COUNT_IF(ROW_STATUS='VALID'),0),
                COALESCE(COUNT_IF(ROW_STATUS='REJECTED'),0),
                COALESCE(COUNT_IF(ROW_STATUS='DUPLICATE'),0),
                COALESCE(SUM(ARRAY_SIZE(REJECT_REASONS)),0)
                FROM WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD WHERE BATCH_ID=%s""", (selected_id,))
            valid_records, invalid_records, duplicate_records, _ = cursor.fetchone()
            valid_records, invalid_records, duplicate_records = map(
                lambda value: int(value or 0), (valid_records, invalid_records, duplicate_records)
            )
            cursor.execute("""SELECT ROW_STATUS,COUNT(*),COALESCE(SUM(ARRAY_SIZE(REJECT_REASONS)),0)
                FROM WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD WHERE BATCH_ID=%s
                GROUP BY ROW_STATUS ORDER BY ROW_STATUS""", (selected_id,))
            grouped = cursor.fetchall()
            cursor.execute("""SELECT F.VALUE::STRING AS REASON,COUNT(*) AS ERROR_COUNT,
                COUNT(DISTINCT S.SOURCE_ROW_NUMBER) AS RECORD_COUNT
                FROM WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD S,
                     LATERAL FLATTEN(INPUT=>S.REJECT_REASONS) F
                WHERE S.BATCH_ID=%s GROUP BY F.VALUE::STRING ORDER BY F.VALUE::STRING""", (selected_id,))
            reason_rows = cursor.fetchall()
            errors_by_reason = [{"reason": row[0], "errors": int(row[1] or 0), "records": int(row[2] or 0)}
                                for row in reason_rows]
            cursor.execute("""SELECT
                COUNT(DISTINCT IFF(F.VALUE::STRING='invalid_email',S.SOURCE_ROW_NUMBER,NULL)),
                COUNT(DISTINCT IFF(STARTSWITH(F.VALUE::STRING,'invalid_date') OR F.VALUE::STRING='invalid_attendance_date',S.SOURCE_ROW_NUMBER,NULL)),
                COUNT(DISTINCT IFF(F.VALUE::STRING='invalid_salary',S.SOURCE_ROW_NUMBER,NULL)),
                COUNT(DISTINCT IFF(F.VALUE::STRING IN ('invalid_department','missing_department')
                    OR STARTSWITH(F.VALUE::STRING,'invalid_category'),S.SOURCE_ROW_NUMBER,NULL))
                FROM WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD S,
                     LATERAL FLATTEN(INPUT=>S.REJECT_REASONS) F
                WHERE S.BATCH_ID=%s""", (selected_id,))
            invalid_email_records, invalid_date_records, invalid_salary_records, invalid_department_or_category_records = map(
                lambda value: int(value or 0), cursor.fetchone()
            )
            cursor.execute("""SELECT COALESCE(COLUMN_NAME,'(unknown)'),SUM(METRIC_VALUE)
                FROM WORKFORCE_HR_DW.SILVER.APP_QUALITY_METRIC
                WHERE BATCH_ID=%s AND METRIC_NAME='MISSING_VALUES'
                GROUP BY COLUMN_NAME ORDER BY COLUMN_NAME""", (selected_id,))
            missing_by_column = [{"column": row[0], "count": int(row[1] or 0)} for row in cursor.fetchall()]
            missing_values = sum(item["count"] for item in missing_by_column)
            cursor.execute("""SELECT SOURCE_ROW_NUMBER,
                COALESCE(CLEAN_DATA:\"employee_number\"::STRING,CLEAN_DATA:\"employee_id\"::STRING,
                         CLEAN_DATA:\"employee_no\"::STRING),REJECT_REASONS
                FROM WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD
                WHERE BATCH_ID=%s AND ROW_STATUS IN ('REJECTED','DUPLICATE')
                ORDER BY SOURCE_ROW_NUMBER LIMIT 500""", (selected_id,))
            rejected_rows = []
            for row in cursor.fetchall():
                reasons = row[2] or []
                if isinstance(reasons, str):
                    try:
                        reasons = json.loads(reasons)
                    except ValueError:
                        reasons = [reasons]
                rejected_rows.append({"source_row_number": int(row[0]), "employee_id": row[1],
                                      "error_reason": "; ".join(str(reason) for reason in reasons),
                                      "reasons": reasons})
        rejected_records = invalid_records + duplicate_records
        errors_detected = sum(item["errors"] for item in errors_by_reason)
        return {"batch_id": selected_id, "batch_status": selected_status,
                "total_records": total_records, "valid_records": valid_records,
                "invalid_records": invalid_records, "rejected_records": rejected_records,
                "duplicate_records": duplicate_records, "missing_values": missing_values,
                "missing_by_column": missing_by_column,
                "invalid_email_records": invalid_email_records,
                "invalid_date_records": invalid_date_records,
                "invalid_salary_records": invalid_salary_records,
                "invalid_department_or_category_records": invalid_department_or_category_records,
                "error_count": errors_detected,
                "quality_percentage": round(valid_records * 100 / total_records, 2) if total_records else 0.0,
                "reconciled": total_records == valid_records + rejected_records,
                "by_status": [{"status": row[0], "records": int(row[1]), "errors": int(row[2] or 0)}
                              for row in grouped],
                "metrics": missing_by_column, "errors_by_reason": errors_by_reason,
                "rejected_rows": rejected_rows}
    finally:
        connection.close()


@app.get("/api/layers/{layer}")
def layer_preview(layer: str, batch_id: str | None = None, limit: int = 100, offset: int = 0):
    if limit < 1 or limit > 500 or offset < 0:
        raise HTTPException(status_code=422, detail="limit must be 1–500 and offset must be non-negative.")
    layer = layer.lower()
    allowed = {
        "bronze": "WORKFORCE_HR_DW.BRONZE.APP_UPLOAD_RECORD",
        "silver": "WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD",
        "gold": "WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD",
    }
    if layer not in allowed:
        raise HTTPException(status_code=404, detail="Layer must be bronze, silver, or gold.")
    connection = connect()
    try:
        table = allowed[layer]
        condition = " WHERE BATCH_ID=%s" if batch_id else ""
        params = [batch_id, limit, offset] if batch_id else [limit, offset]
        with connection.cursor() as cursor:
            cursor.execute(f"SELECT COUNT(*) FROM {table}{condition}", params[:1] if batch_id else [])
            count = int(cursor.fetchone()[0] or 0)
            cursor.execute(f"SELECT * FROM {table}{condition} ORDER BY BATCH_ID,SOURCE_ROW_NUMBER LIMIT %s OFFSET %s", params)
            columns = [description[0].lower() for description in cursor.description]
            rows = [dict(zip(columns, (_json_value(value) for value in row))) for row in cursor.fetchall()]
        return {"layer": layer, "total": count, "limit": limit, "offset": offset, "rows": rows}
    finally:
        connection.close()


@app.get("/api/analytics")
def analytics(department: str | None = None, employee: str | None = None,
              date_from: str | None = None, date_to: str | None = None,
              batch_id: str | None = None):
    connection = connect()
    try:
        selected_id, selected_status = _selected_batch(connection, batch_id)
        if not selected_id:
            return {"batch_id": None, "batch_status": None, "source": "WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD",
                    "kpis": {"total_records": 0, "total_employees": 0, "total_departments": 0,
                             "average_salary": None, "present_count": None, "absent_count": None,
                             "attendance_percentage": None}, "by_department": [], "by_job_role": [],
                    "by_gender": [], "by_location": [], "by_employment_status": [],
                    "salary_bands": [], "monthly_trends": [], "hiring_monthly": [],
                    "hiring_yearly": [], "attendance_by_status": [], "leave_analytics": [],
                    "employee_numbers": []}
        filters, params = ["BATCH_ID=%s"], [selected_id]
        if department:
            filters.append("DEPARTMENT_NAME=%s")
            params.append(department)
        if employee:
            filters.append("EMPLOYEE_NUMBER=%s")
            params.append(employee)
        if date_from:
            filters.append("SNAPSHOT_DATE >= %s::DATE")
            params.append(date_from)
        if date_to:
            filters.append("SNAPSHOT_DATE <= %s::DATE")
            params.append(date_to)
        where = (" WHERE " + " AND ".join(filters)) if filters else ""
        location_expr = _variant_text("location", "city", "office_location", "work_location", "office", "site")
        explicit_status_expr = _variant_text("employment_status", "employee_status", "worker_status")
        employment_expr = f"COALESCE({explicit_status_expr},IFF(DATASET_TYPE='employee',NULLIF(CLEAN_DATA:\"status\"::STRING,''),NULL),IFF(ATTRITION_FLAG,'Attrited',IFF(ATTRITION_FLAG IS NOT NULL,'Active',NULL)))"
        hire_date_expr = _date_variant("hire_date", "date_of_hire", "joining_date", "date_of_joining", "start_date")
        salary_expr = "COALESCE(MONTHLY_SALARY,TRY_TO_DECIMAL(CLEAN_DATA:\"monthly_income\"::STRING,18,2),TRY_TO_DECIMAL(CLEAN_DATA:\"monthly_salary\"::STRING,18,2),TRY_TO_DECIMAL(CLEAN_DATA:\"salary\"::STRING,18,2),TRY_TO_DECIMAL(CLEAN_DATA:\"annual_salary\"::STRING,18,2),TRY_TO_DECIMAL(CLEAN_DATA:\"base_salary\"::STRING,18,2),TRY_TO_DECIMAL(CLEAN_DATA:\"salary_amount\"::STRING,18,2))"
        attendance_expr = "COALESCE(ATTENDANCE_STATUS,CLEAN_DATA:\"attendance_status\"::STRING,IFF(DATASET_TYPE='attendance',CLEAN_DATA:\"status\"::STRING,NULL))"
        leave_expr = "COALESCE(CLEAN_DATA:\"leave_type\"::STRING,CLEAN_DATA:\"leave_status\"::STRING,IFF(DATASET_TYPE='leave',CLEAN_DATA:\"status\"::STRING,NULL))"
        with connection.cursor() as cursor:
            cursor.execute(f"""SELECT COUNT(*),COUNT(DISTINCT EMPLOYEE_NUMBER),
                COUNT(DISTINCT DEPARTMENT_NAME),
                IFF(COUNT({salary_expr})>0,AVG({salary_expr}),NULL),
                COUNT_IF(UPPER({attendance_expr}) IN ('PRESENT','WORKED')),
                COUNT_IF(UPPER({attendance_expr})='ABSENT'),
                COUNT_IF(UPPER({attendance_expr}) IN ('PRESENT','WORKED','ABSENT')),
                COUNT_IF(ATTRITION_FLAG=TRUE), COUNT_IF(ATTRITION_FLAG=FALSE), COUNT(ATTRITION_FLAG)
                FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD{where}""", params)
            row = cursor.fetchone()
            kpis = {
                "total_records": int(row[0] or 0),
                "total_employees": int(row[1] or 0) if row[1] else None,
                "total_departments": int(row[2] or 0) if row[2] else None,
                "average_salary": float(row[3]) if row[3] is not None else None,
                "present_count": int(row[4] or 0) if row[6] else None,
                "absent_count": int(row[5] or 0) if row[6] else None,
                "attendance_percentage": round(float(row[4] or 0) * 100 / int(row[6]), 2) if row[6] else None,
                "attrition_count": int(row[7] or 0) if row[7] else None,
                "active_count": int(row[8] or 0) if row[9] else None,
                "inactive_count": int(row[7] or 0) if row[9] else None,
            }
            cursor.execute(f"""SELECT DEPARTMENT_NAME,COUNT(DISTINCT EMPLOYEE_NUMBER),
                COUNT(*),AVG({salary_expr}) FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD
                {where}{' AND' if where else ' WHERE'} DEPARTMENT_NAME IS NOT NULL
                GROUP BY DEPARTMENT_NAME ORDER BY COUNT(*) DESC LIMIT 30""", params)
            by_department = [{"department": r[0], "employees": int(r[1] or 0), "records": int(r[2]),
                              "average_salary": float(r[3]) if r[3] is not None else None}
                             for r in cursor.fetchall()]
            cursor.execute(f"""SELECT JOB_ROLE,COUNT(DISTINCT EMPLOYEE_NUMBER),COUNT(*)
                FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD {where}
                {' AND' if where else ' WHERE'} JOB_ROLE IS NOT NULL
                GROUP BY JOB_ROLE ORDER BY COUNT(*) DESC LIMIT 30""", params)
            by_job = [{"job_role": r[0], "employees": int(r[1] or 0), "records": int(r[2])}
                      for r in cursor.fetchall()]
            cursor.execute(f"""SELECT GENDER,COUNT(DISTINCT EMPLOYEE_NUMBER),COUNT(*)
                FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD {where}
                {' AND' if where else ' WHERE'} GENDER IS NOT NULL
                GROUP BY GENDER ORDER BY COUNT(*) DESC LIMIT 20""", params)
            by_gender = [{"gender": r[0], "employees": int(r[1] or 0), "records": int(r[2])}
                         for r in cursor.fetchall()]
            cursor.execute(f"""SELECT {location_expr},COUNT(DISTINCT EMPLOYEE_NUMBER),COUNT(*)
                FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD {where}
                {' AND' if where else ' WHERE'} {location_expr} IS NOT NULL
                GROUP BY 1 ORDER BY COUNT(DISTINCT EMPLOYEE_NUMBER) DESC LIMIT 50""", params)
            by_location = [{"location": r[0], "employees": int(r[1] or 0), "records": int(r[2])}
                           for r in cursor.fetchall()]
            cursor.execute(f"""SELECT {employment_expr},COUNT(DISTINCT EMPLOYEE_NUMBER),COUNT(*)
                FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD {where}
                {' AND' if where else ' WHERE'} {employment_expr} IS NOT NULL
                GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 30""", params)
            by_employment_status = [{"status": r[0], "employees": int(r[1] or 0), "records": int(r[2])}
                                    for r in cursor.fetchall()]
            cursor.execute(f"""SELECT YEAR(SNAPSHOT_DATE),MONTH(SNAPSHOT_DATE),
                COUNT(DISTINCT EMPLOYEE_NUMBER),AVG({salary_expr}),
                COUNT_IF(UPPER({attendance_expr}) IN ('PRESENT','WORKED')),
                COUNT_IF(UPPER({attendance_expr})='ABSENT')
                FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD {where}
                {' AND' if where else ' WHERE'} SNAPSHOT_DATE IS NOT NULL
                GROUP BY 1,2 ORDER BY 1,2 LIMIT 120""", params)
            trends = [{"year": int(r[0]), "month": int(r[1]), "employees": int(r[2] or 0),
                       "average_salary": float(r[3]) if r[3] is not None else None,
                       "present": int(r[4] or 0), "absent": int(r[5] or 0)}
                      for r in cursor.fetchall()]
            cursor.execute(f"""WITH SALARIES AS (
                    SELECT {salary_expr} AS AMOUNT FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD {where}
                ), QUARTILES AS (
                    SELECT AMOUNT,NTILE(4) OVER (ORDER BY AMOUNT) AS BAND FROM SALARIES WHERE AMOUNT IS NOT NULL
                ) SELECT BAND,MIN(AMOUNT),MAX(AMOUNT),COUNT(*) FROM QUARTILES
                  GROUP BY BAND ORDER BY BAND""", params)
            salary_bands = [{"band": f"Q{int(r[0])} · {float(r[1]):,.0f}–{float(r[2]):,.0f}",
                             "records": int(r[3]), "minimum": float(r[1]), "maximum": float(r[2])}
                            for r in cursor.fetchall()]
            cursor.execute(f"""SELECT YEAR({hire_date_expr}),MONTH({hire_date_expr}),COUNT(*)
                FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD {where}
                {' AND' if where else ' WHERE'} {hire_date_expr} IS NOT NULL
                GROUP BY 1,2 ORDER BY 1,2""", params)
            hiring_monthly = [{"year": int(r[0]), "month": int(r[1]), "hires": int(r[2])}
                              for r in cursor.fetchall()]
            cursor.execute(f"""SELECT YEAR({hire_date_expr}),COUNT(*)
                FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD {where}
                {' AND' if where else ' WHERE'} {hire_date_expr} IS NOT NULL
                GROUP BY 1 ORDER BY 1""", params)
            hiring_yearly = [{"year": int(r[0]), "hires": int(r[1])} for r in cursor.fetchall()]
            cursor.execute(f"""SELECT {attendance_expr},COUNT(*),SUM(WORK_HOURS),SUM(OVERTIME_HOURS)
                FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD {where}
                {' AND' if where else ' WHERE'} {attendance_expr} IS NOT NULL
                GROUP BY 1 ORDER BY COUNT(*) DESC""", params)
            attendance_by_status = [{"status": r[0], "records": int(r[1]),
                                     "work_hours": float(r[2]) if r[2] is not None else None,
                                     "overtime_hours": float(r[3]) if r[3] is not None else None}
                                    for r in cursor.fetchall()]
            cursor.execute(f"""SELECT {leave_expr},COUNT(*),
                    SUM(TRY_TO_DECIMAL(CLEAN_DATA:\"leave_days\"::STRING,18,2))
                FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD {where}
                {' AND' if where else ' WHERE'} {leave_expr} IS NOT NULL
                GROUP BY 1 ORDER BY COUNT(*) DESC""", params)
            leave_analytics = [{"leave_type": r[0], "records": int(r[1]),
                                "leave_days": float(r[2]) if r[2] is not None else None}
                               for r in cursor.fetchall()]
            cursor.execute(f"""SELECT DISTINCT EMPLOYEE_NUMBER FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD
                {where}{' AND' if where else ' WHERE'} EMPLOYEE_NUMBER IS NOT NULL
                ORDER BY EMPLOYEE_NUMBER LIMIT 200""", params)
            employee_numbers = [str(r[0]) for r in cursor.fetchall()]
        return {"batch_id": selected_id, "batch_status": selected_status,
                "source": "WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD", "kpis": kpis,
                "by_department": by_department, "by_job_role": by_job,
                "by_gender": by_gender, "by_location": by_location,
                "by_employment_status": by_employment_status,
                "monthly_trends": trends, "salary_bands": salary_bands,
                "hiring_monthly": hiring_monthly, "hiring_yearly": hiring_yearly,
                "attendance_by_status": attendance_by_status, "leave_analytics": leave_analytics,
                "employee_numbers": employee_numbers}
    finally:
        connection.close()
