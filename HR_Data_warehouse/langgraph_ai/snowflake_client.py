"""Read-only client adapter that reuses the project's Snowflake connection."""

from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
try:
    from snowflake_hr_app.processing.connection import connect
except ModuleNotFoundError:
    # The FastAPI deployment adds snowflake_hr_app to sys.path; root-level
    # pytest and package imports use the fully-qualified package path above.
    from processing.connection import connect
import sys
import re
import logging
import time
from pathlib import Path
from typing import Any, Callable

from .config import AnalystConfig
from .diagnostics import current_diagnostic_context, sanitize_error_message

logger = logging.getLogger(__name__)


class SQLValidationError(ValueError):
    """Raised when read-only SQL, batch-ID isolation, or bind-parameter validation fails."""


class SnowflakeClient:
    """Run a fixed set of read-only statements against the selected batch."""

    def __init__(self, connection_factory: Callable[[], Any] | None = None, config: AnalystConfig | None = None):
        self.config = config or AnalystConfig.from_env()
        self._connection_factory = connection_factory or self._existing_connection_factory
        self._request_session = ContextVar("analyst_snowflake_session", default=None)

    @contextmanager
    def request_session(self):
        """Reuse one connection within a single analysis and close it afterwards."""
        if self._request_session.get() is not None:
            yield
            return
        session = {}
        token = self._request_session.set(session)
        try:
            yield
        finally:
            self._request_session.reset(token)
            if session.get("connection") is not None:
                session["connection"].close()

    @staticmethod
    def _existing_connection_factory():
        repository_root = Path(__file__).resolve().parents[1]
        app_root = repository_root / "snowflake_hr_app"
        if not app_root.is_dir():
            raise RuntimeError("The existing Snowflake HR application was not found beside langgraph_ai.")
        if str(app_root) not in sys.path:
            sys.path.insert(0, str(app_root))


        return connect()

    def fetch_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        started = time.perf_counter()
        succeeded = False
        row_count = 0
        connection = None
        stage = "query_validation"
        context = current_diagnostic_context()
        table = "unknown"
        match = re.search(r"\b(?:FROM|JOIN)\s+([A-Z0-9_.]+)", sql, re.I)
        if match:
            table = match.group(1)
        try:
            validate_readonly_sql(sql)
            if not re.search(r"\bBATCH_ID\s*=\s*%s\b", sql, flags=re.IGNORECASE):
                raise SQLValidationError("Every analyst query must be scoped to the selected batch ID.")
            placeholder_count = len(re.findall(r"(?<!%)%s", sql))
            if placeholder_count != len(params):
                raise SQLValidationError(
                    f"Read-only query template has {placeholder_count} bind placeholders but {len(params)} parameters."
                )
            logger.info(
                "analyst_snowflake_query_started request_id=%s batch_id=%s intent=%s stage=sql_ready table=%s sql=%s",
                context.get("request_id", ""), context.get("batch_id", ""), context.get("intent", ""),
                table, sql,
            )
            stage = "snowflake_execution"
            session = self._request_session.get()
            if session is None:
                connection = self._connection_factory()
            else:
                if "connection" not in session:
                    session["connection"] = self._connection_factory()
                connection = session["connection"]
            with connection.cursor() as cursor:
                cursor.execute(sql, params, timeout=self.config.query_timeout_seconds)
                rows = list(cursor.fetchall())
                row_count = len(rows)
                succeeded = True
                return rows
        except Exception as exc:
            error_code = getattr(exc, "errno", None) or getattr(exc, "sqlstate", None) or type(exc).__name__
            logger.error(
                "analyst_snowflake_query_failed request_id=%s batch_id=%s intent=%s stage=%s table=%s sql=%s duration_ms=%d error_code=%s error_type=%s error=%s",
                context.get("request_id", ""), context.get("batch_id", ""), context.get("intent", ""),
                stage, table, sql, round((time.perf_counter() - started) * 1000), error_code,
                type(exc).__name__, sanitize_error_message(exc),
            )
            raise
        finally:
            if connection is not None and self._request_session.get() is None:
                connection.close()
            logger.info(
                "analyst_snowflake_query_complete request_id=%s batch_id=%s intent=%s stage=%s table=%s duration_ms=%d rows=%d succeeded=%s",
                context.get("request_id", ""), context.get("batch_id", ""), context.get("intent", ""),
                stage, table, round((time.perf_counter() - started) * 1000), row_count, succeeded,
            )


_FORBIDDEN_SQL = ("INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE", "MERGE", "CALL", "COPY", "PUT", "REMOVE", "CREATE", "GRANT", "REVOKE")
_ALLOWED_TABLES = {
    "WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH",
    "WORKFORCE_HR_DW.BRONZE.APP_UPLOAD_RECORD",
    "WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD",
    "WORKFORCE_HR_DW.SILVER.APP_QUALITY_METRIC",
    "WORKFORCE_HR_DW.SILVER.APP_TRANSFORMATION_AUDIT",
    "WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD",
    "WORKFORCE_HR_DW.GOLD.APP_DIM_DEPARTMENT",
    "WORKFORCE_HR_DW.GOLD.APP_DIM_JOB",
    "WORKFORCE_HR_DW.GOLD.APP_DIM_DATE",
    "WORKFORCE_HR_DW.GOLD.APP_DIM_EMPLOYEE",
}


def validate_readonly_sql(sql: str) -> None:
    """Accept one read-only SELECT, optionally with application-owned CTEs."""
    statement = sql.strip()
    upper_statement = statement.upper()
    if not (upper_statement.startswith("SELECT ") or upper_statement.startswith("WITH ")):
        raise SQLValidationError("Analyst SQL must be a SELECT statement, optionally preceded by read-only CTEs.")
    if ";" in statement:
        raise SQLValidationError("Multiple statements are not allowed.")
    tokens = {token.upper() for token in re.findall(r"[A-Z_][A-Z0-9_]*", upper_statement)}
    if tokens.intersection(_FORBIDDEN_SQL):
        raise SQLValidationError("Write or administrative SQL is not allowed.")
    # Require the outer statement to be SELECT. A SELECT nested inside a CTE
    # alone must not make a non-SELECT outer statement appear read-only.
    depth = 0
    top_level_select = False
    for match in re.finditer(r"\(|\)|\bSELECT\b", upper_statement):
        token = match.group(0)
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
            if depth < 0:
                raise SQLValidationError("Analyst SQL has unbalanced parentheses.")
        elif depth == 0:
            top_level_select = True
    if depth != 0 or not top_level_select:
        raise SQLValidationError("Analyst SQL must end in a top-level SELECT query.")

    cte_names = set(re.findall(r"(?:\bWITH\b|,)\s*([A-Z_][A-Z0-9_]*)\s+AS\s*\(", upper_statement))
    table_refs = re.findall(r"\b(?:FROM|JOIN)\s+([A-Z0-9_\.]+)", upper_statement)
    if not table_refs or any(ref not in _ALLOWED_TABLES and ref not in cte_names for ref in table_refs):
        raise ValueError("Analyst queries may read only the approved upload batch, Silver record, and quality tables.")
