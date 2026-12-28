"""FastAPI upload, pipeline monitoring and Snowflake Gold analytics APIs."""

import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from ipaddress import ip_address
from decimal import Decimal
import uuid
from pathlib import Path, PurePosixPath
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from dotenv import load_dotenv
from pydantic import BaseModel

APP_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(APP_ROOT / ".env")

from backend.logging_config import configure_application_logging
from backend.gold_export import csv_chunks, gold_export_statement
from backend.airflow_client import AirflowClientError, trigger_dag_run

configure_application_logging()

from processing.connection import connect
from processing.files import inspect_file
from processing.pipeline import (
    UPLOAD_ROOT, ensure_objects, process_batch, reclean_silver_batch, register_batch,
)
from processing.transform import _title_case_category
from langgraph_ai.api import router as ai_router
from langgraph_ai import persistence as ai_persistence
from langgraph_ai import auth as ai_auth

MAX_UPLOAD_BYTES = int(os.getenv("HR_UPLOAD_MAX_MB", "200")) * 1024 * 1024
ALLOWED_FORMATS = {"csv", "xlsx", "xls", "json", "parquet"}

logger = logging.getLogger(__name__)


def initialize_ai_analyst_schema():
    """Initialize only additive AI tables before the API serves chat requests."""
    logger.info("FastAPI application startup; initializing PostgreSQL application schemas.")
    try:
        ai_persistence.initialize_schema()
        logger.info("AI Analyst PostgreSQL schema is initialized in public.")
    except Exception as exc:
        # Keep the warehouse API available; repository access reports persistence failures.
        logger.error(
            "AI Analyst PostgreSQL schema initialization failed: error_type=%s",
            type(exc).__name__,
        )


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    initialize_ai_analyst_schema()
    yield


app = FastAPI(title="Snowflake HR Data Warehouse API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def log_http_request(request: Request, call_next):
    # Deliberately omit query strings, headers, bodies, and uploaded content.
    public_paths = {"/health", "/api/auth/register", "/api/auth/login", "/api/auth/logout", "/api/auth/me"}
    if request.method in {"POST", "PATCH", "DELETE", "PUT"} and request.method != "OPTIONS":
        origin = request.headers.get("origin")
        allowed = set(globals().get("_default_cors_origins", ()))
        allowed.update(item.strip() for item in os.getenv("HR_CORS_ORIGINS", "").split(",") if item.strip())
        if not origin or origin not in allowed:
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=403, content={"detail": "Request origin is not permitted."})
    if request.method != "OPTIONS" and request.url.path not in public_paths:
        try:
            user = ai_auth.resolve_session(request.cookies.get(ai_auth.SESSION_COOKIE))
        except Exception as exc:
            logger.error("Authentication store unavailable: %s", type(exc).__name__)
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=503, content={"detail": "Authentication storage is unavailable."})
        if not user:
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=401, content={"detail": "Authentication is required."})
        request.state.user = user
    try:
        response = await call_next(request)
    except Exception as exc:
        logger.error(
            "Request failed: method=%s path=%s error_type=%s",
            request.method, request.url.path, type(exc).__name__,
        )
        raise
    if response.status_code >= 400:
        logger.warning("Request returned HTTP %s: %s %s", response.status_code,
                       request.method, request.url.path)
    else:
        logger.info("Request completed: %s %s HTTP %s", request.method,
                    request.url.path, response.status_code)
    return response


@app.get("/health")
def liveness():
    """Fast process-liveness check; never depends on Snowflake or PostgreSQL."""
    return {"status": "ok", "service": "snowflake-hr-data-warehouse-api"}


class RegisterRequest(BaseModel):
    email: str
    password: str
    confirm_password: str


class LoginRequest(BaseModel):
    email: str
    password: str


def _set_session_cookie(response: Response, token: str):
    response.set_cookie(ai_auth.SESSION_COOKIE, token, httponly=True, secure=ai_auth.is_secure_cookie(),
                        samesite="lax", max_age=ai_auth.SESSION_DAYS * 86400, path="/")


@app.post("/api/auth/register", status_code=201)
def register_account(request: RegisterRequest, response: Response):
    try:
        user = ai_auth.register(request.email, request.password, request.confirm_password)
        token, _expires = ai_auth.create_session(user["user_id"])
        _set_session_cookie(response, token)
        logger.info("Account registered")
        return user
    except ValueError as exc:
        raise HTTPException(409 if "already exists" in str(exc) else 422, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Account registration failed: %s", type(exc).__name__)
        raise HTTPException(503, "Account storage is unavailable.") from exc


@app.post("/api/auth/login")
def login_account(request: LoginRequest, response: Response):
    try:
        user = ai_auth.authenticate(request.email, request.password)
        if not user:
            logger.warning("Account login rejected")
            raise HTTPException(401, "Email or password is incorrect.")
        token, _expires = ai_auth.create_session(user["user_id"])
        _set_session_cookie(response, token)
        logger.info("Account login succeeded")
        return user
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Account login failed: %s", type(exc).__name__)
        raise HTTPException(503, "Account storage is unavailable.") from exc


@app.get("/api/auth/me")
def current_account(request: Request):
    try:
        user = ai_auth.resolve_session(request.cookies.get(ai_auth.SESSION_COOKIE))
    except Exception as exc:
        raise HTTPException(503, "Authentication storage is unavailable.") from exc
    if not user:
        raise HTTPException(401, "Authentication is required.")
    return user


@app.post("/api/auth/logout", status_code=204)
def logout_account(request: Request, response: Response):
    try:
        ai_auth.revoke_session(request.cookies.get(ai_auth.SESSION_COOKIE))
    except Exception as exc:
        raise HTTPException(503, "Authentication storage is unavailable.") from exc
    response.delete_cookie(ai_auth.SESSION_COOKIE, path="/", httponly=True,
                           secure=ai_auth.is_secure_cookie(), samesite="lax")
    response.status_code = 204
    return response


@app.post("/api/auth/claim-legacy")
def claim_legacy_account_data(request: Request):
    user = request.state.user
    connection = connect()
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT BATCH_ID FROM WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH")
            batch_ids = [str(row[0]) for row in cursor.fetchall()]
    except Exception as exc:
        raise HTTPException(503, "Snowflake upload history is unavailable for the legacy-data claim.") from exc
    finally:
        connection.close()
    try:
        return ai_persistence.claim_legacy_data(user["user_id"], user["email"], batch_ids)
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except Exception as exc:
        if "unique" in str(exc).lower() or "duplicate" in str(exc).lower():
            raise HTTPException(409, "Legacy data has already been claimed.") from exc
        logger.error("Legacy ownership claim failed: %s", type(exc).__name__)
        raise HTTPException(503, "Legacy ownership storage is unavailable.") from exc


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
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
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


def require_local_ai_access(request: Request) -> None:
    """Limit AI endpoints to direct loopback clients until app auth exists."""
    host = request.client.host if request.client else ""
    try:
        is_loopback = ip_address(host).is_loopback
    except ValueError:
        is_loopback = False
    if not is_loopback:
        raise HTTPException(status_code=403, detail="AI analyst access is limited to localhost.")


app.include_router(ai_router, dependencies=[Depends(require_local_ai_access)])


def _json_value(value):
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


def _user_id(request: Request) -> str:
    user = getattr(request.state, "user", None)
    if not user:
        raise HTTPException(401, "Authentication is required.")
    return str(user["user_id"])


def _assert_batch_owner(batch_id: str, user_id: str) -> None:
    try:
        owned = ai_persistence.owns_batch(str(batch_id), user_id)
    except Exception as exc:
        raise HTTPException(503, "Dataset ownership storage is unavailable.") from exc
    if not owned:
        raise HTTPException(404, "Upload batch not found.")


def _selected_batch(connection, batch_id=None, user_id=None):
    if user_id and batch_id:
        _assert_batch_owner(batch_id, user_id)
    with connection.cursor() as cursor:
        if user_id and not batch_id:
            owned_ids = ai_persistence.list_user_batch_ids(user_id)
            if not owned_ids:
                return None, None
            placeholders = ",".join("%s" for _ in owned_ids)
            cursor.execute(f"""SELECT BATCH_ID,STATUS FROM WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH
                WHERE BATCH_ID IN ({placeholders}) AND STATUS='SUCCEEDED'
                ORDER BY COMPLETED_AT DESC,CREATED_AT DESC LIMIT 1""", tuple(owned_ids))
        elif batch_id:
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
        logger.error("Snowflake health check failed: error_type=%s", type(exc).__name__)
        raise HTTPException(status_code=503, detail=f"Snowflake unavailable: {type(exc).__name__}: {exc}") from exc
    finally:
        if connection:
            connection.close()


@app.post("/api/uploads")
async def upload_files(request: Request, files: Annotated[list[UploadFile], File(...) ]):
    user_id = _user_id(request)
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
            try:
                ai_persistence.assign_batch_owner(batch_id, user_id)
            except Exception as exc:
                logger.error("Validated upload ownership could not be persisted: batch_id=%s error_type=%s",
                             batch_id, type(exc).__name__)
                raise HTTPException(503, "Upload validation succeeded, but PostgreSQL could not assign the batch to this account.") from exc
            results.append({
                "batch_id": batch_id,
                "file_name": source_name,
                "file_format": extension,
                "file_size": size,
                "status": "VALIDATED",
                "total_records": preview["records"],
                "dataset_type": preview.get("dataset_type"),
                "columns": preview["columns"],
                "schema": preview["schema"],
                "profile": preview.get("profile"),
                "preview": preview["preview"],
            })
        except HTTPException:
            raise
        except Exception as exc:
            logger.error("Upload validation failed: format=%s error_type=%s", extension, type(exc).__name__)
            raise HTTPException(status_code=422, detail=f"Could not validate {source_name}: {exc}") from exc
        finally:
            await upload.close()
    return {"uploads": results}


@app.post("/api/batches/{batch_id}/run", status_code=202)
def run_batch(batch_id: str, background_tasks: BackgroundTasks, request: Request):
    _assert_batch_owner(batch_id, _user_id(request))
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
    airflow_url = os.getenv("HR_SNOWFLAKE_AIRFLOW_API_URL", "").strip()
    required_value = os.getenv("HR_SNOWFLAKE_AIRFLOW_REQUIRED", "true").strip().lower()
    if required_value in {"1", "true", "yes"}:
        airflow_required = True
    elif required_value in {"0", "false", "no", ""}:
        airflow_required = False
    else:
        raise HTTPException(status_code=503, detail="Airflow orchestration configuration is invalid.")

    if airflow_required and not airflow_url:
        raise HTTPException(
            status_code=503,
            detail="Airflow orchestration is required but its API URL is not configured.",
        )

    if airflow_url:
        try:
            worker_root_value = os.getenv("HR_SNOWFLAKE_AIRFLOW_UPLOAD_ROOT", "").strip()
            worker_upload_root = PurePosixPath(worker_root_value)
            if (
                not worker_root_value
                or not worker_upload_root.is_absolute()
                or ".." in worker_upload_root.parts
            ):
                raise AirflowClientError(
                    "configuration",
                    "Airflow shared upload directory is not configured.",
                )
            worker_path = worker_upload_root / path.name
            connection = connect()
            try:
                with connection.cursor() as cursor:
                    cursor.execute("UPDATE WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH SET STATUS='QUEUED', UPDATED_AT=CURRENT_TIMESTAMP() WHERE BATCH_ID=%s", (batch_id,))
                connection.commit()
            finally:
                connection.close()
            trigger_dag_run(
                base_url=airflow_url,
                username=os.getenv("HR_SNOWFLAKE_AIRFLOW_USERNAME", "").strip(),
                password=os.getenv("HR_SNOWFLAKE_AIRFLOW_PASSWORD", ""),
                dag_id="workforce_hr_snowflake_upload_dag",
                dag_run_id=f"upload__{batch_id}",
                conf={
                    "batch_id": batch_id,
                    "file_path": str(worker_path),
                    "source_file": batch["source_file"],
                    "file_format": extension,
                },
            )
        except AirflowClientError as exc:
            try:
                connection = connect()
                try:
                    with connection.cursor() as cursor:
                        cursor.execute("""UPDATE WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH
                            SET STATUS='FAILED', ERROR_DETAILS=%s, COMPLETED_AT=CURRENT_TIMESTAMP(),
                                UPDATED_AT=CURRENT_TIMESTAMP() WHERE BATCH_ID=%s""",
                            (exc.detail[:4000], batch_id))
                    connection.commit()
                finally:
                    connection.close()
            except Exception as status_error:
                logger.error(
                    "Unable to record Airflow trigger failure status (%s).",
                    type(status_error).__name__,
                )
                raise HTTPException(
                    status_code=503,
                    detail="Airflow failed and the batch status could not be updated.",
                ) from status_error
            logger.error("Airflow DAG run submission failed (%s).", exc.code)
            status_code = 503 if exc.code == "configuration" else 502
            raise HTTPException(status_code=status_code, detail=exc.detail) from exc
        return {"batch_id": batch_id, "status": "QUEUED", "orchestrator": "airflow"}
    background_tasks.add_task(process_batch, batch_id, str(path), batch["source_file"], extension)
    return {"batch_id": batch_id, "status": "QUEUED", "orchestrator": "fastapi-background-task"}


@app.post("/api/batches/{batch_id}/clean")
def clean_batch_silver(batch_id: str, body: dict, request: Request):
    """Preview or persist configurable Silver layer cleaning rules for a batch.

    Bronze records remain untouched; all updates are audited in
    SILVER.APP_TRANSFORMATION_AUDIT.
    """
    _assert_batch_owner(batch_id, _user_id(request))
    try:
        uuid.UUID(batch_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid batch ID.") from exc
    dry_run = bool(body.get("dry_run", True))
    rules = body.get("rules") if isinstance(body.get("rules"), dict) else body
    try:
        return reclean_silver_batch(batch_id, cleaning_config=rules, dry_run=dry_run)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Silver cleaning failed: batch_id=%s error_type=%s", batch_id, type(exc).__name__)
        raise HTTPException(status_code=503, detail=f"Silver cleaning failed: {type(exc).__name__}") from exc


@app.get("/api/batches")
def batch_history(request: Request, limit: int = 50):
    if limit < 1 or limit > 200:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 200.")
    connection = connect()
    try:
        with connection.cursor() as cursor:
            batch_ids = ai_persistence.list_user_batch_ids(_user_id(request))
            if not batch_ids:
                return {"batches": []}
            placeholders = ",".join("%s" for _ in batch_ids)
            cursor.execute(f"""SELECT BATCH_ID,SOURCE_FILE,FILE_FORMAT,DATASET_TYPE,STATUS,
                TOTAL_RECORDS,BRONZE_RECORDS,SILVER_VALID_RECORDS,REJECTED_RECORDS,
                DUPLICATE_RECORDS,GOLD_RECORDS,ERROR_DETAILS,CREATED_AT,STARTED_AT,COMPLETED_AT
                FROM WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH WHERE BATCH_ID IN ({placeholders})
                ORDER BY CREATED_AT DESC LIMIT %s""", (*batch_ids, limit))
            return {"batches": [_batch_dict(row) for row in cursor.fetchall()]}
    finally:
        connection.close()


@app.get("/api/batches/{batch_id}")
def batch_status(batch_id: str, request: Request):
    _assert_batch_owner(batch_id, _user_id(request))
    batch = _get_batch(batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found.")
    return batch


@app.get("/api/quality")
def quality_report(request: Request, batch_id: str | None = None):
    user_id = _user_id(request)
    connection = connect()
    try:
        selected_id, selected_status = _selected_batch(connection, batch_id, user_id)
        if not selected_id:
            return {"batch_id": None, "batch_status": None, "total_records": 0, "valid_records": 0,
                    "invalid_records": 0, "rejected_records": 0, "duplicate_records": 0,
                    "missing_values": 0, "invalid_email_records": 0, "invalid_date_records": 0,
                    "invalid_salary_records": 0, "invalid_department_or_category_records": 0,
                    "error_count": 0, "quality_percentage": 0.0, "reconciled": True,
                    "by_status": [], "metrics": [], "errors_by_reason": [], "rejected_rows": []}
        # The additive field-audit table may not exist for batches created
        # before this release. The existing initialization path is entirely
        # CREATE IF NOT EXISTS and preserves all uploaded data.
        ensure_objects(connection)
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
            cursor.execute("""SELECT VALIDATION_STATUS,COUNT(*)
                FROM WORKFORCE_HR_DW.SILVER.APP_TRANSFORMATION_AUDIT
                WHERE BATCH_ID=%s GROUP BY VALIDATION_STATUS ORDER BY VALIDATION_STATUS""",
                           (selected_id,))
            audit_counts = {str(row[0]): int(row[1] or 0) for row in cursor.fetchall()}
            cursor.execute("""SELECT COUNT(*) FROM WORKFORCE_HR_DW.SILVER.APP_TRANSFORMATION_AUDIT
                WHERE BATCH_ID=%s""", (selected_id,))
            transformation_audit_total = int(cursor.fetchone()[0] or 0)
            cursor.execute("""SELECT SOURCE_ROW_NUMBER,COLUMN_NAME,ORIGINAL_VALUE,
                STANDARDIZED_VALUE,TRANSFORMATION,VALIDATION_STATUS,REASON
                FROM WORKFORCE_HR_DW.SILVER.APP_TRANSFORMATION_AUDIT
                WHERE BATCH_ID=%s ORDER BY SOURCE_ROW_NUMBER,COLUMN_NAME LIMIT 500""",
                           (selected_id,))
            transformation_audit = [{
                "source_row_number": int(row[0]), "column": row[1],
                "original_value": row[2], "standardized_value": row[3],
                "transformation": row[4], "status": row[5], "reason": row[6],
            } for row in cursor.fetchall()]
            cursor.execute("""SELECT DETAILS FROM WORKFORCE_HR_DW.SILVER.APP_QUALITY_METRIC
                WHERE BATCH_ID=%s AND METRIC_NAME='CLEANING_AUDIT_SUMMARY' LIMIT 1""", (selected_id,))
            summary_row = cursor.fetchone()
            cleaning_summary = None
            if summary_row and summary_row[0]:
                raw_summary = summary_row[0]
                cleaning_summary = json.loads(raw_summary) if isinstance(raw_summary, str) else raw_summary
            if not cleaning_summary:
                cursor.execute("""SELECT METRIC_NAME, METRIC_VALUE FROM WORKFORCE_HR_DW.SILVER.APP_QUALITY_METRIC
                    WHERE BATCH_ID=%s AND METRIC_NAME IN ('SPECIAL_CHARS_CORRECTED','SPELLING_CORRECTED','CASE_STANDARDIZED')""",
                    (selected_id,))
                rule_totals = {str(r[0]): int(r[1] or 0) for r in cursor.fetchall()}
                cleaning_summary = {
                    "original_row_count": total_records,
                    "cleaned_row_count": valid_records,
                    "records_retained": valid_records,
                    "records_rejected": invalid_records + duplicate_records,
                    "invalid_records_detected": invalid_records,
                    "duplicate_records_detected": duplicate_records,
                    "missing_values_detected": missing_values,
                    "special_characters_corrected": rule_totals.get("SPECIAL_CHARS_CORRECTED", 0),
                    "spelling_corrections_applied": rule_totals.get("SPELLING_CORRECTED", 0),
                    "case_standardizations_applied": rule_totals.get("CASE_STANDARDIZED", 0),
                    "values_flagged_for_review": audit_counts.get("REVIEW", 0),
                    "column_summary": {},
                }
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
                "rejected_rows": rejected_rows,
                "transformation_audit_total": transformation_audit_total,
                "transformation_audit_counts": audit_counts,
                "transformation_audit": transformation_audit,
                "transformation_audit_truncated": transformation_audit_total > len(transformation_audit),
                "cleaning_summary": cleaning_summary}
    finally:
        connection.close()


@app.get("/api/layers/{layer}")
def layer_preview(layer: str, request: Request, batch_id: str | None = None, limit: int = 100, offset: int = 0):
    user_id = _user_id(request)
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
        if batch_id:
            _assert_batch_owner(batch_id, user_id)
            condition = " WHERE BATCH_ID=%s"
            params = [batch_id, limit, offset]
        else:
            batch_ids = ai_persistence.list_user_batch_ids(user_id)
            if not batch_ids:
                return {"layer": layer, "total": 0, "limit": limit, "offset": offset, "rows": []}
            condition = " WHERE BATCH_ID IN (" + ",".join("%s" for _ in batch_ids) + ")"
            params = [*batch_ids, limit, offset]
        with connection.cursor() as cursor:
            cursor.execute(f"SELECT COUNT(*) FROM {table}{condition}", params[:-2])
            count = int(cursor.fetchone()[0] or 0)
            cursor.execute(f"SELECT * FROM {table}{condition} ORDER BY BATCH_ID,SOURCE_ROW_NUMBER LIMIT %s OFFSET %s", params)
            columns = [description[0].lower() for description in cursor.description]
            rows = [dict(zip(columns, (_json_value(value) for value in row))) for row in cursor.fetchall()]
        return {"layer": layer, "total": count, "limit": limit, "offset": offset, "rows": rows}
    finally:
        connection.close()


@app.get("/api/analytics")
def analytics(request: Request, department: str | None = None, employee: str | None = None,
              date_from: str | None = None, date_to: str | None = None,
              batch_id: str | None = None):
    user_id = _user_id(request)
    connection = connect()
    try:
        selected_id, selected_status = _selected_batch(connection, batch_id, user_id)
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
            filters.append("LOWER(TRIM(DEPARTMENT_NAME))=%s")
            params.append(department.strip().lower())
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
        location_expr = f"LOWER(TRIM({_variant_text('location', 'city', 'office_location', 'work_location', 'office', 'site')}))"
        explicit_status_expr = f"LOWER(TRIM({_variant_text('employment_status', 'employee_status', 'worker_status')}))"
        employment_expr = f"LOWER(TRIM(COALESCE({explicit_status_expr},IFF(DATASET_TYPE='employee',NULLIF(CLEAN_DATA:\"status\"::STRING,''),NULL),IFF(ATTRITION_FLAG,'Attrited',IFF(ATTRITION_FLAG IS NOT NULL,'Active',NULL)))))"
        hire_date_expr = _date_variant("hire_date", "date_of_hire", "joining_date", "date_of_joining", "start_date")
        def _clean_salary_sql(key: str) -> str:
            raw = f"CLEAN_DATA:\"{key}\"::STRING"
            cleaned = (
                f"NULLIF(TRIM(REGEXP_REPLACE(REGEXP_REPLACE({raw}, "
                "'[$,₹€£¥]', ''), "
                r"'^(INR|USD|EUR|GBP|JPY|AUD|CAD|SGD|AED|CHF|RS\\.?)\\s+|\\s+(INR|USD|EUR|GBP|JPY|AUD|CAD|SGD|AED|CHF|RS\\.?)$', '', 1, 0, 'i')), '')"
            )
            return f"TRY_TO_DECIMAL({cleaned},18,2)"

        salary_expr = "COALESCE(MONTHLY_SALARY," + ",".join(
            _clean_salary_sql(key)
            for key in (
                "monthly_income", "monthly_salary", "salary", "annual_salary",
                "base_salary", "salary_amount", "ctc", "annual_ctc", "monthly_ctc",
                "basic_pay", "gross_pay", "net_pay", "base_pay", "total_compensation",
                "compensation", "package", "remuneration",
            )
        ) + ")"
        attendance_expr = "LOWER(TRIM(COALESCE(ATTENDANCE_STATUS,CLEAN_DATA:\"attendance_status\"::STRING,IFF(DATASET_TYPE='attendance',CLEAN_DATA:\"status\"::STRING,NULL))))"
        leave_expr = "LOWER(TRIM(COALESCE(CLEAN_DATA:\"leave_type\"::STRING,CLEAN_DATA:\"leave_status\"::STRING,IFF(DATASET_TYPE='leave',CLEAN_DATA:\"status\"::STRING,NULL))))"
        with connection.cursor() as cursor:
            cursor.execute(f"""SELECT COUNT(*),COUNT(DISTINCT EMPLOYEE_NUMBER),
                COUNT(DISTINCT LOWER(TRIM(DEPARTMENT_NAME))),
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
            cursor.execute(f"""SELECT LOWER(TRIM(DEPARTMENT_NAME)),COUNT(DISTINCT EMPLOYEE_NUMBER),
                COUNT(*),AVG({salary_expr}),SUM({salary_expr}),MIN({salary_expr}),MAX({salary_expr})
                FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD
                {where}{' AND' if where else ' WHERE'} DEPARTMENT_NAME IS NOT NULL
                GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 30""", params)
            by_department = [{"department": _title_case_category(str(r[0])), "employees": int(r[1] or 0),
                              "records": int(r[2]),
                              "average_salary": float(r[3]) if r[3] is not None else None,
                              "total_salary": float(r[4]) if r[4] is not None else None,
                              "min_salary": float(r[5]) if r[5] is not None else None,
                              "max_salary": float(r[6]) if r[6] is not None else None}
                             for r in cursor.fetchall()]
            cursor.execute(f"""SELECT LOWER(TRIM(JOB_ROLE)),COUNT(DISTINCT EMPLOYEE_NUMBER),COUNT(*)
                FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD {where}
                {' AND' if where else ' WHERE'} JOB_ROLE IS NOT NULL
                GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 30""", params)
            by_job = [{"job_role": _title_case_category(str(r[0])), "employees": int(r[1] or 0), "records": int(r[2])}
                      for r in cursor.fetchall()]
            cursor.execute(f"""SELECT LOWER(TRIM(GENDER)),COUNT(DISTINCT EMPLOYEE_NUMBER),COUNT(*)
                FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD {where}
                {' AND' if where else ' WHERE'} GENDER IS NOT NULL
                GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 20""", params)
            by_gender = [{"gender": _title_case_category(str(r[0])), "employees": int(r[1] or 0), "records": int(r[2])}
                         for r in cursor.fetchall()]
            cursor.execute(f"""SELECT {location_expr},COUNT(DISTINCT EMPLOYEE_NUMBER),COUNT(*),
                AVG({salary_expr}),SUM({salary_expr}),MIN({salary_expr}),MAX({salary_expr})
                FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD {where}
                {' AND' if where else ' WHERE'} {location_expr} IS NOT NULL
                GROUP BY 1 ORDER BY COUNT(DISTINCT EMPLOYEE_NUMBER) DESC LIMIT 50""", params)
            by_location = [{"location": _title_case_category(str(r[0])), "employees": int(r[1] or 0),
                            "records": int(r[2]),
                            "average_salary": float(r[3]) if r[3] is not None else None,
                            "total_salary": float(r[4]) if r[4] is not None else None,
                            "min_salary": float(r[5]) if r[5] is not None else None,
                            "max_salary": float(r[6]) if r[6] is not None else None}
                           for r in cursor.fetchall()]
            cursor.execute(f"""SELECT {employment_expr},COUNT(DISTINCT EMPLOYEE_NUMBER),COUNT(*)
                FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD {where}
                {' AND' if where else ' WHERE'} {employment_expr} IS NOT NULL
                GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 30""", params)
            by_employment_status = [{"status": _title_case_category(str(r[0])), "employees": int(r[1] or 0), "records": int(r[2])}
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
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Snowflake analytics query failed: batch_id=%s error_type=%s",
                     batch_id or "", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail=f"Snowflake analytics query failed ({type(exc).__name__}). Retry or check Snowflake connectivity.",
        ) from exc
    finally:
        connection.close()


_WAREHOUSE_TABLE_METADATA = {
    ("CONTROL", "APP_UPLOAD_BATCH"): {
        "purpose": "Upload batch control table tracking file metadata, status, and stage row counts.",
        "primary_key": ["BATCH_ID"],
        "foreign_keys": [],
        "role": "control",
    },
    ("CONTROL", "ETL_BATCH_LOG"): {
        "purpose": "Legacy ETL pipeline run audit log.",
        "primary_key": ["BATCH_ID"],
        "foreign_keys": [],
        "role": "control",
    },
    ("CONTROL", "ETL_WATERMARK"): {
        "purpose": "Incremental ETL high-watermark tracking table.",
        "primary_key": ["PIPELINE_NAME"],
        "foreign_keys": [],
        "role": "control",
    },
    ("BRONZE", "APP_UPLOAD_RECORD"): {
        "purpose": "Immutable raw source records (VARIANT) for every multi-format upload batch.",
        "primary_key": ["BATCH_ID", "SOURCE_ROW_NUMBER"],
        "foreign_keys": ["BATCH_ID -> CONTROL.APP_UPLOAD_BATCH.BATCH_ID"],
        "role": "raw_upload",
    },
    ("BRONZE", "BRONZE_HR_EMPLOYEE"): {
        "purpose": "Raw ingested HR employee records (legacy pipeline).",
        "primary_key": ["BRONZE_ID"],
        "foreign_keys": [],
        "role": "raw_legacy",
    },
    ("BRONZE", "BRONZE_HR_ATTENDANCE"): {
        "purpose": "Raw ingested HR attendance records (legacy pipeline).",
        "primary_key": ["BRONZE_ATTENDANCE_ID"],
        "foreign_keys": [],
        "role": "raw_legacy",
    },
    ("BRONZE", "RAW_HR_EMPLOYEE"): {
        "purpose": "Landing raw HR employee columns as strings (legacy pipeline).",
        "primary_key": ["BATCH_ID", "SOURCE_ROW_NUMBER"],
        "foreign_keys": [],
        "role": "raw_legacy",
    },
    ("SILVER", "APP_CLEAN_RECORD"): {
        "purpose": "Cleaned, standardized, validated upload records with ROW_STATUS and REJECT_REASONS.",
        "primary_key": ["BATCH_ID", "SOURCE_ROW_NUMBER"],
        "foreign_keys": ["BATCH_ID -> CONTROL.APP_UPLOAD_BATCH.BATCH_ID"],
        "role": "silver_clean",
    },
    ("SILVER", "APP_QUALITY_METRIC"): {
        "purpose": "Column-level missing, invalid, spelling, special-char, case, and audit summary metrics.",
        "primary_key": ["BATCH_ID", "METRIC_NAME", "COLUMN_NAME"],
        "foreign_keys": ["BATCH_ID -> CONTROL.APP_UPLOAD_BATCH.BATCH_ID"],
        "role": "silver_quality",
    },
    ("SILVER", "APP_TRANSFORMATION_AUDIT"): {
        "purpose": "Field-level before/after cleaning and review audit log.",
        "primary_key": ["BATCH_ID", "SOURCE_ROW_NUMBER", "COLUMN_NAME", "TRANSFORMATION"],
        "foreign_keys": ["BATCH_ID -> CONTROL.APP_UPLOAD_BATCH.BATCH_ID"],
        "role": "silver_audit",
    },
    ("SILVER", "CLEAN_HR_EMPLOYEE"): {
        "purpose": "Typed, cleaned HR employee records (legacy pipeline).",
        "primary_key": ["BATCH_ID", "SOURCE_ROW_NUMBER"],
        "foreign_keys": [],
        "role": "silver_legacy",
    },
    ("SILVER", "CLEAN_HR_ATTENDANCE"): {
        "purpose": "Typed, cleaned HR attendance records (legacy pipeline).",
        "primary_key": ["BATCH_ID", "SOURCE_ROW_NUMBER"],
        "foreign_keys": [],
        "role": "silver_legacy",
    },
    ("GOLD", "APP_FACT_HR_RECORD"): {
        "purpose": "Upload analytics fact table containing verified Silver records and derived HR measures.",
        "primary_key": ["BATCH_ID", "SOURCE_ROW_NUMBER"],
        "foreign_keys": [
            "BATCH_ID -> CONTROL.APP_UPLOAD_BATCH.BATCH_ID",
            "DEPARTMENT_NAME -> GOLD.APP_DIM_DEPARTMENT.DEPARTMENT_NAME",
            "JOB_ROLE -> GOLD.APP_DIM_JOB.JOB_ROLE",
            "SNAPSHOT_DATE -> GOLD.APP_DIM_DATE.FULL_DATE",
        ],
        "role": "fact",
        "data_source": "SILVER.APP_CLEAN_RECORD",
    },
    ("GOLD", "APP_DIM_EMPLOYEE"): {
        "purpose": "Batch-scoped employee dimension for uploaded HR datasets.",
        "primary_key": ["BATCH_ID", "EMPLOYEE_NUMBER", "SOURCE_ROW_NUMBER"],
        "foreign_keys": ["BATCH_ID -> CONTROL.APP_UPLOAD_BATCH.BATCH_ID"],
        "role": "dimension",
        "data_source": "SILVER.APP_CLEAN_RECORD",
    },
    ("GOLD", "APP_DIM_DEPARTMENT"): {
        "purpose": "Conformed department dimension populated from standardized upload records.",
        "primary_key": ["DEPARTMENT_NAME"],
        "foreign_keys": [],
        "role": "dimension",
        "data_source": "SILVER.APP_CLEAN_RECORD",
    },
    ("GOLD", "APP_DIM_JOB"): {
        "purpose": "Conformed job role and job level dimension.",
        "primary_key": ["JOB_ROLE", "JOB_LEVEL"],
        "foreign_keys": [],
        "role": "dimension",
        "data_source": "SILVER.APP_CLEAN_RECORD",
    },
    ("GOLD", "APP_DIM_DATE"): {
        "purpose": "Date dimension populated from valid event/snapshot dates in uploads.",
        "primary_key": ["FULL_DATE"],
        "foreign_keys": [],
        "role": "dimension",
        "data_source": "SILVER.APP_CLEAN_RECORD",
    },
    ("GOLD", "FACT_EMPLOYEE"): {
        "purpose": "Star-schema employee snapshot fact table with surrogate keys.",
        "primary_key": ["FACT_EMPLOYEE_SK"],
        "foreign_keys": [
            "EMPLOYEE_SK -> GOLD.DIM_EMPLOYEE.EMPLOYEE_SK",
            "DEPARTMENT_SK -> GOLD.DIM_DEPARTMENT.DEPARTMENT_SK",
            "JOB_SK -> GOLD.DIM_JOB.JOB_SK",
            "DATE_KEY -> GOLD.DIM_DATE.DATE_KEY",
        ],
        "role": "fact",
        "data_source": "SILVER.CLEAN_HR_EMPLOYEE",
    },
    ("GOLD", "FACT_ATTENDANCE"): {
        "purpose": "Star-schema daily attendance fact table.",
        "primary_key": ["ATTENDANCE_SK"],
        "foreign_keys": [
            "EMPLOYEE_SK -> GOLD.DIM_EMPLOYEE.EMPLOYEE_SK",
            "DATE_KEY -> GOLD.DIM_DATE.DATE_KEY",
        ],
        "role": "fact",
        "data_source": "SILVER.CLEAN_HR_ATTENDANCE",
    },
    ("GOLD", "DIM_EMPLOYEE"): {
        "purpose": "SCD Type 2 employee dimension with effective dates, version, and IS_CURRENT flag.",
        "primary_key": ["EMPLOYEE_SK"],
        "foreign_keys": [],
        "role": "dimension",
        "data_source": "SILVER.CLEAN_HR_EMPLOYEE",
    },
    ("GOLD", "DIM_DEPARTMENT"): {
        "purpose": "Star-schema department dimension (SCD Type 1).",
        "primary_key": ["DEPARTMENT_SK"],
        "foreign_keys": [],
        "role": "dimension",
        "data_source": "SILVER.CLEAN_HR_EMPLOYEE",
    },
    ("GOLD", "DIM_JOB"): {
        "purpose": "Star-schema job role and level dimension (SCD Type 1).",
        "primary_key": ["JOB_SK"],
        "foreign_keys": [],
        "role": "dimension",
        "data_source": "SILVER.CLEAN_HR_EMPLOYEE",
    },
    ("GOLD", "DIM_DATE"): {
        "purpose": "Star-schema calendar date dimension.",
        "primary_key": ["DATE_KEY"],
        "foreign_keys": [],
        "role": "dimension",
        "data_source": "SILVER.CLEAN_HR_EMPLOYEE, SILVER.CLEAN_HR_ATTENDANCE",
    },
    ("GOLD", "HR_EMPLOYEE_CHANGE_STAGE"): {
        "purpose": "Staging table for SCD Type 2 employee change processing.",
        "primary_key": ["EMPLOYEE_NUMBER", "CHANGE_DATE"],
        "foreign_keys": [],
        "role": "staging",
        "data_source": "SILVER.CLEAN_HR_EMPLOYEE",
    },
}

_WAREHOUSE_SCHEMAS = ("CONTROL", "BRONZE", "SILVER", "GOLD")
_WAREHOUSE_RELATIONSHIPS = [
    {"from": "BRONZE.APP_UPLOAD_RECORD", "to": "SILVER.APP_CLEAN_RECORD", "key": "BATCH_ID, SOURCE_ROW_NUMBER", "type": "1:1 lineage"},
    {"from": "SILVER.APP_CLEAN_RECORD", "to": "GOLD.APP_FACT_HR_RECORD", "key": "BATCH_ID, SOURCE_ROW_NUMBER", "type": "valid rows"},
    {"from": "GOLD.APP_FACT_HR_RECORD", "to": "GOLD.APP_DIM_DEPARTMENT", "key": "DEPARTMENT_NAME", "type": "N:1"},
    {"from": "GOLD.APP_FACT_HR_RECORD", "to": "GOLD.APP_DIM_JOB", "key": "JOB_ROLE", "type": "N:1"},
    {"from": "GOLD.APP_FACT_HR_RECORD", "to": "GOLD.APP_DIM_DATE", "key": "SNAPSHOT_DATE = FULL_DATE", "type": "N:1"},
    {"from": "GOLD.FACT_EMPLOYEE", "to": "GOLD.DIM_EMPLOYEE", "key": "EMPLOYEE_SK", "type": "N:1 (SCD2)"},
    {"from": "GOLD.FACT_EMPLOYEE", "to": "GOLD.DIM_DEPARTMENT", "key": "DEPARTMENT_SK", "type": "N:1"},
    {"from": "GOLD.FACT_EMPLOYEE", "to": "GOLD.DIM_JOB", "key": "JOB_SK", "type": "N:1"},
    {"from": "GOLD.FACT_EMPLOYEE", "to": "GOLD.DIM_DATE", "key": "DATE_KEY", "type": "N:1"},
    {"from": "GOLD.FACT_ATTENDANCE", "to": "GOLD.DIM_EMPLOYEE", "key": "EMPLOYEE_SK", "type": "N:1"},
    {"from": "GOLD.FACT_ATTENDANCE", "to": "GOLD.DIM_DATE", "key": "DATE_KEY", "type": "N:1"},
]


_COLUMN_DESCRIPTIONS = {
    "BATCH_ID": "Unique upload batch identifier (UUID).",
    "SOURCE_FILE": "Original uploaded filename.",
    "FILE_FORMAT": "Source file format (CSV, XLSX, JSON, PARQUET).",
    "DATASET_TYPE": "Detected HR dataset domain (employee, attendance, leave).",
    "SOURCE_ROW_NUMBER": "1-based row number in the original source upload.",
    "EMPLOYEE_NUMBER": "Business employee identifier from source data.",
    "EMPLOYEE_SK": "Surrogate primary key for employee dimension (SCD Type 2).",
    "DEPARTMENT_SK": "Surrogate primary key for department dimension.",
    "JOB_SK": "Surrogate primary key for job role/level dimension.",
    "DATE_KEY": "Surrogate integer calendar date key (YYYYMMDD).",
    "FACT_EMPLOYEE_SK": "Surrogate primary key for employee snapshot fact.",
    "ATTENDANCE_SK": "Surrogate primary key for daily attendance fact.",
    "DEPARTMENT_NAME": "Standardized department name.",
    "JOB_ROLE": "Standardized job role / title.",
    "JOB_LEVEL": "Numeric job grade or level.",
    "GENDER": "Standardized employee gender category.",
    "SNAPSHOT_DATE": "Snapshot or event calendar date.",
    "FULL_DATE": "Calendar date value.",
    "YEAR_NUMBER": "4-digit calendar year.",
    "MONTH_NUMBER": "Calendar month number (1–12).",
    "MONTH_NAME": "Calendar month name.",
    "QUARTER_NUMBER": "Calendar quarter (1–4).",
    "DAY_NUMBER": "Day of month (1–31).",
    "DAY_OF_WEEK": "Day name (Monday–Sunday).",
    "WEEKEND_FLAG": "True when date falls on a weekend.",
    "MONTHLY_SALARY": "Validated monthly salary amount.",
    "MONTHLY_INCOME": "Validated monthly income measure.",
    "DAILY_RATE": "Daily compensation rate.",
    "HOURLY_RATE": "Hourly compensation rate.",
    "MONTHLY_RATE": "Monthly compensation rate.",
    "HEADCOUNT": "Employee headcount measure (1 per active snapshot row).",
    "ATTRITION_FLAG": "Attrition indicator (boolean or 0/1).",
    "OVERTIME_FLAG": "Overtime indicator (0/1).",
    "ATTENDANCE_STATUS": "Standardized attendance status.",
    "WORK_HOURS": "Recorded hours worked.",
    "WORKING_HOURS": "Recorded daily working hours.",
    "OVERTIME_HOURS": "Recorded overtime hours.",
    "CHECK_IN_TIME": "Daily attendance check-in time.",
    "CHECK_OUT_TIME": "Daily attendance check-out time.",
    "CLEAN_DATA": "Complete standardized Silver JSON payload (VARIANT).",
    "SOURCE_BATCH_ID": "Source batch identifier for lineage.",
    "IS_SYNTHETIC": "True when generated for synthetic/demo staging.",
    "EFFECTIVE_FROM": "SCD Type 2 effective start date.",
    "EFFECTIVE_TO": "SCD Type 2 effective end date (NULL if current).",
    "IS_CURRENT": "True for the current active SCD Type 2 version.",
    "VERSION": "SCD Type 2 record version number.",
    "AGE": "Employee age in years.",
    "MARITAL_STATUS": "Standardized marital status.",
    "EDUCATION": "Numeric education level.",
    "EDUCATION_FIELD": "Academic field of study.",
    "BUSINESS_TRAVEL": "Business travel frequency category.",
    "DISTANCE_FROM_HOME": "Commute distance from home.",
    "STOCK_OPTION_LEVEL": "Employee stock option level.",
    "TOTAL_WORKING_YEARS": "Total years of work experience.",
    "YEARS_AT_COMPANY": "Tenure at company in years.",
    "YEARS_IN_CURRENT_ROLE": "Years in current job role.",
    "YEARS_SINCE_LAST_PROMOTION": "Years since last promotion.",
    "YEARS_WITH_CURR_MANAGER": "Years with current manager.",
    "NUM_COMPANIES_WORKED": "Number of prior employers.",
    "CHANGE_DATE": "Effective date of staged employee change.",
    "CREATED_AT": "Warehouse record creation timestamp.",
    "UPDATED_AT": "Warehouse record last update timestamp.",
    "LOADED_AT": "Gold load timestamp.",
}


def _column_key_label(col_name: str, primary_key: list[str], foreign_keys: list[str]) -> str:
    cu = col_name.upper()
    is_pk = cu in {k.upper() for k in primary_key}
    is_fk = any(fk.split("->", 1)[0].strip().upper() == cu for fk in foreign_keys)
    if is_pk and is_fk:
        return "PK, FK"
    if is_pk:
        return "PK"
    if is_fk:
        return "FK"
    return ""


def _list_warehouse_tables(connection) -> dict[str, list[str]]:
    catalog: dict[str, list[str]] = {}
    with connection.cursor() as cursor:
        for schema in _WAREHOUSE_SCHEMAS:
            cursor.execute(f"SHOW TABLES IN SCHEMA WORKFORCE_HR_DW.{schema}")
            catalog[schema] = sorted(str(row[1]).upper() for row in cursor.fetchall())
    return catalog


@app.get("/api/warehouse/tables")
def warehouse_tables(request: Request, batch_id: str | None = None):
    """Discover real Snowflake schemas, tables, row counts, column counts, and star-schema keys."""
    user_id = _user_id(request)
    if batch_id:
        _assert_batch_owner(batch_id, user_id)
    connection = connect()
    try:
        catalog = _list_warehouse_tables(connection)
        items = []
        with connection.cursor() as cursor:
            for schema, tables in catalog.items():
                for table in tables:
                    fq = f"WORKFORCE_HR_DW.{schema}.{table}"
                    cursor.execute(f"DESCRIBE TABLE {fq}")
                    desc = cursor.fetchall()
                    col_names = [str(r[0]) for r in desc]
                    has_batch_id = "BATCH_ID" in {c.upper() for c in col_names}
                    if batch_id and has_batch_id and table.startswith("APP_"):
                        cursor.execute(f"SELECT COUNT(*) FROM {fq} WHERE BATCH_ID=%s", (batch_id,))
                        row_count = int(cursor.fetchone()[0] or 0)
                    else:
                        cursor.execute(f"SELECT COUNT(*) FROM {fq}")
                        row_count = int(cursor.fetchone()[0] or 0)
                    meta = _WAREHOUSE_TABLE_METADATA.get((schema, table), {})
                    pk_list = meta.get("primary_key", [])
                    fk_list = meta.get("foreign_keys", [])
                    default_src = (
                        "BRONZE.APP_UPLOAD_RECORD" if schema == "SILVER" and table.startswith("APP_")
                        else "SILVER.APP_CLEAN_RECORD" if schema == "GOLD" and table.startswith("APP_")
                        else f"Uploaded {schema} source"
                    )
                    items.append({
                        "schema": schema,
                        "table": table,
                        "full_name": fq,
                        "role": meta.get("role", "table"),
                        "data_source": meta.get("data_source", default_src),
                        "purpose": meta.get("purpose", f"Snowflake table in {schema} schema."),
                        "primary_key": pk_list,
                        "foreign_keys": fk_list,
                        "column_count": len(col_names),
                        "row_count": row_count,
                        "batch_scoped": bool(has_batch_id and table.startswith("APP_")),
                        "columns": [
                            {
                                "name": str(r[0]),
                                "type": str(r[1]),
                                "nullable": (str(r[3]).upper() == "Y") if len(r) > 3 else True,
                                "key": _column_key_label(str(r[0]), pk_list, fk_list),
                                "description": _COLUMN_DESCRIPTIONS.get(
                                    str(r[0]).upper(),
                                    str(r[0]).replace("_", " ").title(),
                                ),
                            }
                            for r in desc
                        ],
                    })
        return {
            "database": "WORKFORCE_HR_DW",
            "batch_id": batch_id,
            "tables": items,
            "relationships": _WAREHOUSE_RELATIONSHIPS,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Warehouse catalog query failed: error_type=%s", type(exc).__name__)
        raise HTTPException(503, f"Could not load Snowflake warehouse metadata ({type(exc).__name__}).") from exc
    finally:
        connection.close()


@app.get("/api/warehouse/gold-export/{table_name}")
def export_gold_table(table_name: str, batch_id: str, request: Request):
    """Stream the selected batch's actual Gold records without a preview limit."""
    user_id = _user_id(request)
    _assert_batch_owner(batch_id, user_id)
    table = table_name.strip().upper()
    connection = None
    cursor = None
    try:
        connection = connect()
        catalog = _list_warehouse_tables(connection)
        if table not in catalog.get("GOLD", []) or not table.startswith("APP_"):
            raise HTTPException(404, "Gold table not found.")
        cursor = connection.cursor()
        fq = f"WORKFORCE_HR_DW.GOLD.{table}"
        cursor.execute(f"DESCRIBE TABLE {fq}")
        columns = [str(row[0]).upper() for row in cursor.fetchall()]
        statement = gold_export_statement(table, columns)
        if statement is None:
            raise HTTPException(422, "This Gold table has no supported batch relationship for export.")
        cursor.execute(statement, (batch_id,))
        result_columns = [str(column[0]) for column in cursor.description]
        first_rows = cursor.fetchmany(1000)
        return StreamingResponse(
            csv_chunks(cursor, result_columns, first_rows, connection),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{table}.csv"'},
        )
    except Exception as exc:
        if cursor is not None:
            cursor.close()
        if connection is not None:
            connection.close()
        if isinstance(exc, HTTPException):
            raise
        logger.error("Gold export failed: table=%s error_type=%s", table, type(exc).__name__)
        raise HTTPException(503, "The Gold export could not be prepared.") from exc


@app.get("/api/warehouse/tables/{schema}/{table_name}")
def warehouse_table_preview(
    schema: str,
    table_name: str,
    request: Request,
    batch_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
):
    """Read-only, allowlist-validated preview of any table in WORKFORCE_HR_DW."""
    user_id = _user_id(request)
    if limit < 1 or limit > 200 or offset < 0:
        raise HTTPException(422, "limit must be 1–200 and offset must be non-negative.")
    schema_u = schema.strip().upper()
    table_u = table_name.strip().upper()
    if schema_u not in _WAREHOUSE_SCHEMAS:
        raise HTTPException(404, "Schema must be CONTROL, BRONZE, SILVER, or GOLD.")
    connection = connect()
    try:
        catalog = _list_warehouse_tables(connection)
        if table_u not in catalog.get(schema_u, []):
            raise HTTPException(404, f"Table {schema_u}.{table_u} was not found in WORKFORCE_HR_DW.")
        fq = f"WORKFORCE_HR_DW.{schema_u}.{table_u}"
        with connection.cursor() as cursor:
            cursor.execute(f"DESCRIBE TABLE {fq}")
            desc = cursor.fetchall()
            col_names = [str(r[0]) for r in desc]
            has_batch = "BATCH_ID" in {c.upper() for c in col_names}
            has_row_num = "SOURCE_ROW_NUMBER" in {c.upper() for c in col_names}
            where = ""
            params: list = []
            if has_batch and table_u.startswith("APP_"):
                if batch_id:
                    _assert_batch_owner(batch_id, user_id)
                    where = " WHERE BATCH_ID=%s"
                    params = [batch_id]
                else:
                    owned = ai_persistence.list_user_batch_ids(user_id)
                    if not owned:
                        return {
                            "schema": schema_u, "table": table_u, "full_name": fq,
                            "columns": [{"name": str(r[0]), "type": str(r[1])} for r in desc],
                            "total_rows": 0, "limit": limit, "offset": offset, "rows": [],
                            "metadata": _WAREHOUSE_TABLE_METADATA.get((schema_u, table_u), {}),
                        }
                    where = " WHERE BATCH_ID IN (" + ",".join("%s" for _ in owned) + ")"
                    params = list(owned)
            cursor.execute(f"SELECT COUNT(*) FROM {fq}{where}", tuple(params))
            total_rows = int(cursor.fetchone()[0] or 0)
            order_by = " ORDER BY BATCH_ID, SOURCE_ROW_NUMBER" if (has_batch and has_row_num) else ""
            cursor.execute(
                f"SELECT * FROM {fq}{where}{order_by} LIMIT %s OFFSET %s",
                tuple([*params, limit, offset]),
            )
            out_cols = [d[0].lower() for d in cursor.description]
            rows = [dict(zip(out_cols, (_json_value(v) for v in r))) for r in cursor.fetchall()]
        return {
            "schema": schema_u,
            "table": table_u,
            "full_name": fq,
            "columns": [{"name": str(r[0]), "type": str(r[1])} for r in desc],
            "total_rows": total_rows,
            "limit": limit,
            "offset": offset,
            "rows": rows,
            "metadata": _WAREHOUSE_TABLE_METADATA.get((schema_u, table_u), {}),
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Warehouse table preview failed: schema=%s table=%s error_type=%s",
                     schema_u, table_u, type(exc).__name__)
        raise HTTPException(503, f"Could not preview {schema_u}.{table_u} ({type(exc).__name__}).") from exc
    finally:
        connection.close()


@app.get("/api/warehouse/compare-bronze-silver")
def compare_bronze_silver(request: Request, batch_id: str | None = None, limit: int = 50, offset: int = 0):
    """Compare immutable raw Bronze rows with cleaned Silver rows side by side."""
    user_id = _user_id(request)
    if limit < 1 or limit > 200 or offset < 0:
        raise HTTPException(422, "limit must be 1–200 and offset must be non-negative.")
    connection = connect()
    try:
        selected_id, selected_status = _selected_batch(connection, batch_id, user_id)
        if not selected_id:
            return {"batch_id": None, "batch_status": None, "total": 0, "limit": limit, "offset": offset, "rows": []}
        with connection.cursor() as cursor:
            cursor.execute("SELECT COUNT(*) FROM WORKFORCE_HR_DW.BRONZE.APP_UPLOAD_RECORD WHERE BATCH_ID=%s", (selected_id,))
            total = int(cursor.fetchone()[0] or 0)
            cursor.execute(
                """SELECT B.SOURCE_ROW_NUMBER, B.RAW_DATA, S.ROW_STATUS, S.REJECT_REASONS, S.CLEAN_DATA
                   FROM WORKFORCE_HR_DW.BRONZE.APP_UPLOAD_RECORD B
                   LEFT JOIN WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD S
                     ON S.BATCH_ID = B.BATCH_ID AND S.SOURCE_ROW_NUMBER = B.SOURCE_ROW_NUMBER
                   WHERE B.BATCH_ID=%s
                   ORDER BY B.SOURCE_ROW_NUMBER
                   LIMIT %s OFFSET %s""",
                (selected_id, limit, offset),
            )
            comparison = []
            for row_num, raw_val, status_val, reasons_val, clean_val in cursor.fetchall():
                raw_obj = json.loads(raw_val) if isinstance(raw_val, str) else (dict(raw_val) if raw_val else {})
                clean_obj = json.loads(clean_val) if isinstance(clean_val, str) else (dict(clean_val) if clean_val else {})
                raw_norm = {
                    "".join(ch.lower() if ch.isalnum() else "_" for ch in str(k)).strip("_"): v
                    for k, v in raw_obj.items()
                }
                changed_fields = []
                for key, c_val in clean_obj.items():
                    if key in raw_norm and str(raw_norm[key]) != str(c_val):
                        changed_fields.append({"field": key, "raw": raw_norm[key], "cleaned": c_val})
                reasons = json.loads(reasons_val) if isinstance(reasons_val, str) else (list(reasons_val) if reasons_val else [])
                comparison.append({
                    "source_row_number": int(row_num),
                    "row_status": status_val or "PENDING",
                    "reject_reasons": reasons,
                    "changed_count": len(changed_fields),
                    "changed_fields": changed_fields,
                    "raw_data": raw_obj,
                    "clean_data": clean_obj,
                })
        return {
            "batch_id": selected_id,
            "batch_status": selected_status,
            "total": total,
            "limit": limit,
            "offset": offset,
            "rows": comparison,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Bronze-Silver comparison failed: error_type=%s", type(exc).__name__)
        raise HTTPException(503, f"Could not compare Bronze and Silver records ({type(exc).__name__}).") from exc
    finally:
        connection.close()
