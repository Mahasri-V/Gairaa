"""Bounded, batch-scoped analysis queries for Snowflake APP_ data."""

from __future__ import annotations

import math
import re
import threading
import time
import uuid
from copy import deepcopy
from typing import Any

from .config import AnalystConfig
from .observability import trace_stage
from .snowflake_client import SnowflakeClient

DB = "WORKFORCE_HR_DW"
CONTROL = f"{DB}.CONTROL.APP_UPLOAD_BATCH"
SILVER = f"{DB}.SILVER.APP_CLEAN_RECORD"
QUALITY = f"{DB}.SILVER.APP_QUALITY_METRIC"
FACT = f"{DB}.GOLD.APP_FACT_HR_RECORD"
GOLD_VALID_ROWS = f"(SELECT BATCH_ID, CLEAN_DATA, 'VALID' AS ROW_STATUS FROM {FACT})"
GOLD_PHYSICAL_COLUMNS = {
    "employee_number": "EMPLOYEE_NUMBER",
    "department_name": "DEPARTMENT_NAME",
    "job_role": "JOB_ROLE",
    "gender": "GENDER",
    "snapshot_date": "SNAPSHOT_DATE",
    "monthly_salary": "MONTHLY_SALARY",
    "attrition_flag": "ATTRITION_FLAG",
    "attendance_status": "ATTENDANCE_STATUS",
    "work_hours": "WORK_HOURS",
    "overtime_hours": "OVERTIME_HOURS",
}
EMPLOYEE_KEYS = ("employee_number", "employee_id", "employee_no")
DEPARTMENT_KEYS = ("department", "department_name")
SALARY_KEYS = (
    "salary", "monthly_salary", "monthly_income", "annual_salary", "base_salary",
    "salary_amount", "ctc", "annual_ctc", "monthly_ctc", "basic_pay", "gross_pay",
    "net_pay", "base_pay", "total_compensation", "compensation", "pay", "package",
    "remuneration", "take_home", "take_home_pay",
)
SALARY_CONCEPTS = {
    "salary", "salaries", "monthly salary", "annual salary", "base salary", "salary amount",
    "income", "monthly income", "pay", "basic pay", "gross pay", "net pay", "base pay",
    "take home", "take home pay", "compensation", "total compensation", "earnings",
    "wage", "wages", "ctc", "annual ctc", "monthly ctc", "package", "remuneration",
    "stipend",
}
_NUMERIC_STORED_TYPES = {"INTEGER", "DECIMAL", "DOUBLE", "FLOAT", "NUMBER", "FIXED", "REAL", "NUMERIC"}
_CURRENCY_COLUMN_TOKENS = (
    "salary", "income", "pay", "compensation", "revenue", "sales", "amount",
    "cost", "price", "wage", "ctc", "package", "remuneration", "stipend",
    "allowance", "bonus", "earning",
)


class AnalystDataError(RuntimeError):
    code = "ANALYSIS_ERROR"


class NoDatasetSelected(AnalystDataError):
    code = "NO_DATASET_SELECTED"


class DatasetNotFound(AnalystDataError):
    code = "DATASET_NOT_FOUND"


class PipelineNotComplete(AnalystDataError):
    code = "PIPELINE_NOT_COMPLETE"


class ColumnUnavailable(AnalystDataError):
    code = "COLUMN_UNAVAILABLE"


class UnsupportedAnalysis(AnalystDataError):
    code = "UNSUPPORTED_ANALYSIS"


def validate_batch_id(batch_id: str | None) -> str:
    if not batch_id:
        raise NoDatasetSelected("Upload a file or select a completed upload before asking a data question.")
    try:
        return str(uuid.UUID(str(batch_id)))
    except (ValueError, TypeError, AttributeError) as exc:
        raise DatasetNotFound("The selected upload ID is invalid.") from exc


def _boolean_filter_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"yes", "true", "1"}:
            return True
        if normalized in {"no", "false", "0"}:
            return False
    raise UnsupportedAnalysis("Boolean filters must use true/false or yes/no.")


def resolve_positive_outcome(values, stored_types=()):
    """Resolve only a unique, observed positive category; never default to 'Yes'."""
    affirmative = {"yes", "true", "1", "y", "left", "departed", "exited", "resigned", "attrited", "churned", "terminated", "positive", "failed", "defaulted"}
    matches = [value for value in (values or []) if str(value).strip().casefold() in affirmative]
    if len(matches) != 1:
        return None
    value = matches[0]
    types = {str(value).upper() for value in stored_types}
    if "BOOLEAN" in types:
        return str(value).strip().casefold() == "true"
    if types.intersection({"INTEGER", "NUMBER", "FIXED"}) and str(value).strip() in {"0", "1"}:
        return int(str(value).strip())
    return str(value)


class SnowflakeAnalystTools:
    """Query service; end-user text is never interpolated into SQL."""

    def __init__(self, client: SnowflakeClient | None = None, config: AnalystConfig | None = None):
        self.config = config or getattr(client, "config", None) or AnalystConfig.from_env()
        self.client = client or SnowflakeClient(config=self.config)
        self._context_cache: dict[str, tuple[float, dict[str, Any], bool]] = {}
        self._context_cache_lock = threading.RLock()

    def _one(self, sql: str, params: tuple[Any, ...]) -> tuple[Any, ...] | None:
        rows = self.client.fetch_all(sql, params)
        return rows[0] if rows else None

    def _rows(self, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        return self.client.fetch_all(sql, params)

    def _analysis_rows(self, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        # The template has been built from the validated plan at this point.
        with trace_stage("sql_generation"):
            pass
        with trace_stage("sql_execution"):
            return self._rows(sql, params)

    def get_dataset_context(self, batch_id: str) -> dict[str, Any]:
        return self._get_dataset_context(batch_id, include_outcome_values=True)

    def get_batch_metadata(self, batch_id: str) -> dict[str, Any]:
        """Lightweight batch metadata lookup without full LATERAL FLATTEN schema scan."""
        batch_id = validate_batch_id(batch_id)
        now = time.monotonic()
        with self._context_cache_lock:
            cached = self._context_cache.get(batch_id)
            if cached and now - cached[0] <= self.config.context_cache_ttl_seconds:
                return {
                    "batch_id": cached[1]["batch_id"],
                    "dataset_type": cached[1].get("dataset_type"),
                    "status": cached[1].get("status"),
                }
        row = self._one(
            f"SELECT BATCH_ID,DATASET_TYPE,STATUS FROM {CONTROL} WHERE BATCH_ID = %s",
            (batch_id,),
        )
        if not row:
            raise DatasetNotFound("No upload batch matches the selected batch ID.")
        status_value = str(row[2] or "")
        if status_value != "SUCCEEDED":
            raise PipelineNotComplete(
                f"This upload is {status_value}. Analysis is available after processing succeeds."
            )
        return {"batch_id": str(row[0]), "dataset_type": row[1], "status": status_value}

    def get_simple_dataset_context(self, batch_id: str) -> dict[str, Any]:
        """Discover batch/schema for simple plans without optional outcome profiling."""
        return self._get_dataset_context(batch_id, include_outcome_values=False)

    def _get_dataset_context(self, batch_id: str, include_outcome_values: bool) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        now = time.monotonic()
        stale_base_context = None
        with self._context_cache_lock:
            cached = self._context_cache.get(batch_id)
            if cached and now - cached[0] <= self.config.context_cache_ttl_seconds:
                if not include_outcome_values or cached[2]:
                    return deepcopy(cached[1])
                stale_base_context = deepcopy(cached[1])
            elif cached:
                self._context_cache.pop(batch_id, None)
        if stale_base_context is not None:
            context = self._enrich_context_values(batch_id, stale_base_context)
        else:
            context = self._discover_dataset_context(batch_id, include_outcome_values)
        self.cache_dataset_context(context)
        return deepcopy(context)

    def _enrich_context_values(self, batch_id: str, context: dict[str, Any]) -> dict[str, Any]:
        try:
            context["outcome_values"] = self.get_outcome_values(
                batch_id, context.get("columns", []), context.get("semantic_mappings", ()),
            )
        except Exception:
            context["outcome_values"] = {}
        try:
            context["categorical_values"] = self.get_categorical_values(
                batch_id, context.get("columns", []),
            )
        except Exception:
            context["categorical_values"] = {}
        context["outcome_values_complete"] = True
        return context

    def cache_dataset_context(self, context: dict[str, Any]) -> None:
        """Cache only a successful, already batch-validated context for a short TTL."""
        if not self.config.context_cache_ttl_seconds or not isinstance(context, dict):
            return
        batch_id = validate_batch_id(context.get("batch_id"))
        if context.get("status") != "SUCCEEDED":
            return
        with self._context_cache_lock:
            outcomes_complete = bool(context.get("outcome_values_complete", True))
            self._context_cache[batch_id] = (time.monotonic(), deepcopy(context), outcomes_complete)

    def invalidate_batch_cache(self, batch_id: str | None = None) -> None:
        """Invalidate cached context for one batch or all batches."""
        with self._context_cache_lock:
            if batch_id is None:
                self._context_cache.clear()
            else:
                self._context_cache.pop(validate_batch_id(batch_id), None)

    def _discover_dataset_context(self, batch_id: str, include_outcome_values: bool = True) -> dict[str, Any]:
        row = self._one(
            f"SELECT BATCH_ID,SOURCE_FILE,FILE_FORMAT,DATASET_TYPE,STATUS,TOTAL_RECORDS,BRONZE_RECORDS,SILVER_VALID_RECORDS,REJECTED_RECORDS,DUPLICATE_RECORDS,GOLD_RECORDS FROM {CONTROL} WHERE BATCH_ID = %s",
            (batch_id,),
        )
        if not row:
            raise DatasetNotFound("No upload batch matches the selected batch ID.")
        context = {
            "batch_id": str(row[0]), "file_name": row[1], "file_format": row[2],
            "dataset_type": row[3], "status": row[4], "total_rows": int(row[5] or 0),
            "bronze_rows": int(row[6] or 0), "valid_rows": int(row[7] or 0),
            "rejected_rows": int(row[8] or 0), "duplicate_rows": int(row[9] or 0),
            "gold_rows": int(row[10] or 0), "columns": [], "column_count": 0,
        }
        if context["status"] != "SUCCEEDED":
            raise PipelineNotComplete(f"This upload is {context['status']}. Analysis is available after processing succeeds.")
        schema = self._rows(
            f"SELECT F.KEY::STRING AS COLUMN_NAME,TYPEOF(F.VALUE) AS STORED_TYPE,COUNT(*) AS OCCURRENCES FROM {SILVER} C,LATERAL FLATTEN(INPUT=>C.CLEAN_DATA) F WHERE C.BATCH_ID = %s GROUP BY 1,2 ORDER BY 1,2 LIMIT %s",
            (batch_id, self.config.max_columns),
        )
        count_row = None
        if len(schema) >= self.config.max_columns:
            count_row = self._one(
                f"SELECT COUNT(DISTINCT F.KEY::STRING) FROM {SILVER} C,LATERAL FLATTEN(INPUT=>C.CLEAN_DATA) F WHERE C.BATCH_ID = %s",
                (batch_id,),
            )
        if not schema and context["gold_rows"] > 0:
            schema = self._rows(
                f"SELECT F.KEY::STRING AS COLUMN_NAME,TYPEOF(F.VALUE) AS STORED_TYPE,COUNT(*) AS OCCURRENCES FROM {FACT} C,LATERAL FLATTEN(INPUT=>C.CLEAN_DATA) F WHERE C.BATCH_ID = %s GROUP BY 1,2 ORDER BY 1,2 LIMIT %s",
                (batch_id, self.config.max_columns),
            )
            if len(schema) >= self.config.max_columns:
                count_row = self._one(
                    f"SELECT COUNT(DISTINCT F.KEY::STRING) FROM {FACT} C,LATERAL FLATTEN(INPUT=>C.CLEAN_DATA) F WHERE C.BATCH_ID = %s",
                    (batch_id,),
                )
        columns: dict[str, set[str]] = {}
        for name, data_type, _count in schema:
            columns.setdefault(str(name).lower(), set()).add(str(data_type).upper())
        context["columns"] = [
            {"name": name, "stored_types": sorted(types)}
            for name, types in sorted(columns.items())
        ]
        context["column_sources"] = {
            name: {
                "source": "json",
                **({"gold_physical_column": GOLD_PHYSICAL_COLUMNS[name]} if name in GOLD_PHYSICAL_COLUMNS else {}),
            }
            for name in sorted(columns)
        }
        context["gold_physical_columns"] = sorted(GOLD_PHYSICAL_COLUMNS.values())
        context["column_count"] = int(count_row[0] or 0) if count_row else len(columns)
        context["outcome_values_complete"] = include_outcome_values
        # Reuse only mappings attached to this exact batch and revalidate their
        # physical fields against the freshly observed Snowflake schema.
        try:
            from .persistence import load_mappings
            context["semantic_mappings"] = load_mappings(batch_id, context["columns"])
        except Exception:
            # PostgreSQL may be offline; schema-grounded planning remains safe.
            context["semantic_mappings"] = []
        if include_outcome_values:
            try:
                context["outcome_values"] = self.get_outcome_values(
                    batch_id, context["columns"], context["semantic_mappings"],
                )
            except Exception:
                # Outcome profiling is optional enrichment; all follow-up plans still
                # require actual schema validation and never assume a category value.
                context["outcome_values"] = {}
            try:
                context["categorical_values"] = self.get_categorical_values(
                    batch_id, context["columns"],
                )
            except Exception:
                context["categorical_values"] = {}
        else:
            context["outcome_values"] = {}
            context["categorical_values"] = {}
        return context

    def get_categorical_values(self, batch_id: str, columns: list[dict[str, Any]], max_values: int = 15) -> dict[str, list[str]]:
        """Profile observed distinct values for non-PII categorical columns so the planner uses exact filter literals."""
        batch_id = validate_batch_id(batch_id)
        blocked_tokens = (
            "name", "email", "phone", "mobile", "address", "ssn", "birth", "dob",
            "password", "token", "secret", "url", "website", "notes", "comment", "description",
            "salary", "pay", "compensation", "wage", "income", "earnings", "bonus",
            "benefit", "bank", "account", "routing", "tax", "gender", "sex", "race",
            "ethnic", "religion", "marital", "disab", "medical", "health", "age",
            "nationality", "citizenship", "visa", "immigration",
        )
        blocked_suffixes = ("_id", "_identifier", "_key", "_ref", "_uuid", "_number", "_no", "_code", "_zip", "_date", "_time", "_at", "_on")
        eligible = []
        for item in (columns or [])[:60]:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            name = str(item["name"]).lower()
            types = {str(t).upper() for t in (item.get("stored_types") or [])}
            if (not re.fullmatch(r"[a-z][a-z0-9_]{0,254}", name)
                    or name in {"id", "identifier", "key", "ref", "uuid", "guid"}
                    or name.endswith(blocked_suffixes)
                    or any(tok in name for tok in blocked_tokens)
                    or types.intersection(_NUMERIC_STORED_TYPES)
                    or self._is_date_like(name, types)):
                continue
            eligible.append(name)
        if not eligible:
            return {}
        placeholders = ",".join("%s" for _ in eligible)
        sql = (
            "SELECT COLUMN_NAME, VALUE_TEXT FROM ("
            "SELECT F.KEY::STRING AS COLUMN_NAME, TRIM(F.VALUE::STRING) AS VALUE_TEXT, "
            "COUNT(*) AS FREQ, ROW_NUMBER() OVER(PARTITION BY F.KEY::STRING ORDER BY COUNT(*) DESC, TRIM(F.VALUE::STRING) ASC) AS RN "
            f"FROM {SILVER} C, LATERAL FLATTEN(INPUT=>C.CLEAN_DATA) F "
            f"WHERE C.BATCH_ID = %s AND C.ROW_STATUS = %s AND F.KEY::STRING IN ({placeholders}) "
            "AND NULLIF(TRIM(F.VALUE::STRING), '') IS NOT NULL "
            "GROUP BY 1, 2"
            ") WHERE RN <= %s ORDER BY COLUMN_NAME, RN"
        )
        rows = self._rows(sql, (batch_id, "VALID", *eligible, max_values))
        result: dict[str, list[str]] = {}
        for col_name, val in rows:
            key = str(col_name).lower()
            bucket = result.setdefault(key, [])
            if len(bucket) < max_values:
                bucket.append(str(val)[:80])
        return result

    def get_outcome_values(self, batch_id, columns, semantic_mappings=()):
        """Profile a few likely outcome fields with bounded, batch-scoped SELECTs."""
        batch_id = validate_batch_id(batch_id)
        outcome_terms = ("outcome", "attrition", "turnover", "churn", "exit", "retention", "status")
        by_name = {str(item.get("name", "")).casefold(): item for item in columns}
        candidates = set()
        for mapping in semantic_mappings or ():
            labels = [mapping.get("semantic_name", ""), *mapping.get("aliases", [])]
            if any(any(term in str(label).casefold() for term in outcome_terms) for label in labels):
                candidates.add(str(mapping.get("column_name", "")).casefold())
        for name, item in by_name.items():
            types = {str(value).upper() for value in item.get("stored_types", [])}
            if (any(term in re.sub(r"[^a-z0-9]+", "_", name) for term in outcome_terms)
                    and types.intersection({"VARCHAR", "TEXT", "STRING", "BOOLEAN", "INTEGER", "NUMBER"})):
                candidates.add(name)
        profiles = {}
        for name in sorted(candidates.intersection(by_name))[:3]:
            rows = self._rows(
                f"SELECT LOWER(TRIM(GET(C.CLEAN_DATA, %s)::STRING)) AS CATEGORY, COUNT(*) AS ROWS_IN_CATEGORY, COUNT(*) OVER() AS CATEGORY_COUNT FROM {SILVER} C WHERE C.BATCH_ID = %s AND C.ROW_STATUS = %s AND NULLIF(TRIM(GET(C.CLEAN_DATA, %s)::STRING),'') IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT %s",
                (name, batch_id, "VALID", name, 12),
            )
            if rows:
                profiles[name] = {
                    "values": [str(row[0]) for row in rows],
                    "category_count": int(rows[0][2] or 0),
                    "profiled_values": len(rows),
                }
        return profiles

    def _automatic_insight_steps(self, context):
        """Build comprehensive schema-grounded report sections for HR/generic insights requests."""
        schema = context.get("columns", [])
        by_name = {str(item.get("name", "")).casefold(): item for item in schema if isinstance(item, dict) and item.get("name")}
        numeric_types = _NUMERIC_STORED_TYPES

        def _find_first(predicate):
            return next((name for name in sorted(by_name) if predicate(name, {str(v).upper() for v in by_name[name].get("stored_types", [])})), None)

        id_col = self._identifier_column(context)
        dept_col = _find_first(lambda n, _t: n in {"department", "department_name", "dept"} or "department" in n)
        loc_col = _find_first(lambda n, _t: n in {"location", "city", "work_location", "office_location", "office", "site"})
        salary_col = _find_first(lambda n, t: (
            any(tok in n for tok in ("salary", "monthly_income", "annual_salary", "base_salary", "compensation", "ctc", "pay"))
            and not re.search(r"(?:^|_)(?:hike|percent|pct|rate|ratio|flag|date|id|code)$", n)
            and (bool(t.intersection(numeric_types)) or bool(context.get("batch_id")))
        ))
        att_col = _find_first(lambda n, t: (
            any(tok in n for tok in ("attendance_days", "days_attended", "days_present", "present_days", "attendance"))
            and not n.endswith(("status", "period", "date", "flag", "id", "code"))
            and (bool(t.intersection(numeric_types)) or bool(context.get("batch_id")))
        ))
        work_col = _find_first(lambda n, t: (
            any(tok in n for tok in ("working_days", "scheduled_days", "work_days"))
            and bool(t.intersection(numeric_types))
        ))
        hire_col = _find_first(lambda n, t: (
            any(tok in n for tok in ("hire_date", "joining_date", "date_of_joining", "date_of_hire", "start_date"))
            and (self._is_date_like(n, t) or "date" in n)
        ))

        # Verify textual salary/attendance columns are actually numeric when batch_id is supplied.
        if salary_col and context.get("batch_id"):
            s_types = {str(v).upper() for v in by_name[salary_col].get("stored_types", [])}
            if not s_types.intersection(numeric_types):
                try:
                    self._require_numeric_values(context["batch_id"], salary_col, s_types)
                except UnsupportedAnalysis:
                    salary_col = None
        if att_col and context.get("batch_id"):
            a_types = {str(v).upper() for v in by_name[att_col].get("stored_types", [])}
            if not a_types.intersection(numeric_types):
                try:
                    self._require_numeric_values(context["batch_id"], att_col, a_types)
                except UnsupportedAnalysis:
                    att_col = None

        is_hr_dataset = bool(dept_col and loc_col and salary_col)
        if is_hr_dataset:
            steps = [{"operation": "summary", "label": "Data quality & dataset summary"}]
            if id_col:
                steps.append({
                    "operation": "aggregate",
                    "label": "Total employee headcount",
                    "metrics": [{"function": "count_distinct", "column": id_col, "alias": "total_employees"}],
                })
            if dept_col:
                m = ([{"function": "count_distinct", "column": id_col, "alias": "employee_count"}]
                     if id_col else [{"function": "count", "alias": "records"}])
                steps.append({
                    "operation": "group_by",
                    "label": f"Headcount by {dept_col}",
                    "group_by": [dept_col],
                    "metrics": m,
                    "sort_by": "metric_1",
                    "sort_direction": "desc",
                    "chart_type": "bar",
                })
            if loc_col:
                m = ([{"function": "count_distinct", "column": id_col, "alias": "employee_count"}]
                     if id_col else [{"function": "count", "alias": "records"}])
                steps.append({
                    "operation": "group_by",
                    "label": f"Headcount by {loc_col}",
                    "group_by": [loc_col],
                    "metrics": m,
                    "sort_by": "metric_1",
                    "sort_direction": "desc",
                    "chart_type": "bar",
                })
            if salary_col:
                steps.append({
                    "operation": "aggregate",
                    "label": f"Salary summary (avg, min, max) for {salary_col}",
                    "metrics": [
                        {"function": "avg", "column": salary_col, "alias": "average_salary"},
                        {"function": "min", "column": salary_col, "alias": "min_salary"},
                        {"function": "max", "column": salary_col, "alias": "max_salary"},
                    ],
                })
                steps.append({
                    "operation": "aggregate",
                    "label": f"Total salary expenditure ({salary_col})",
                    "metrics": [{"function": "sum", "column": salary_col, "alias": "total_salary_expenditure"}],
                })
            if att_col:
                att_metrics = [{"function": "avg", "column": att_col, "alias": "avg_attendance_days"}]
                if work_col:
                    att_metrics.append({"function": "avg", "column": work_col, "alias": "avg_working_days"})
                steps.append({
                    "operation": "aggregate",
                    "label": f"Attendance statistics ({att_col})",
                    "metrics": att_metrics,
                })
            if hire_col:
                m = ([{"function": "count_distinct", "column": id_col, "alias": "hires"}]
                     if id_col else [{"function": "count", "alias": "hires"}])
                steps.append({
                    "operation": "date_trend",
                    "label": f"Year-wise hiring trends ({hire_col})",
                    "columns": [hire_col],
                    "date_granularity": "year",
                    "metrics": m,
                    "sort_by": hire_col,
                    "sort_direction": "asc",
                    "chart_type": "line",
                })
            return steps[:8]

        # Generic non-HR dataset fallback (existing behavior)
        numeric_candidates = []
        for item in schema:
            name = str(item.get("name", ""))
            types = {str(value).upper() for value in item.get("stored_types", [])}
            if (not name or re.search(r"(?:^|_)(?:id|identifier|key|code|number|no)$", name, re.I)
                    or self._is_date_like(name, types)):
                continue
            measure_name = bool(re.search(
                r"(?:^|_)(?:salary|income|pay|compensation|ctc|remuneration|package|revenue|amount|cost|sales)(?:_|$)",
                name, re.I,
            ))
            if not types.intersection(numeric_types):
                if not measure_name or not context.get("batch_id"):
                    continue
                try:
                    self._require_numeric_values(context["batch_id"], name, types)
                except UnsupportedAnalysis:
                    continue
            numeric_candidates.append((not measure_name, name))
        numeric = [name for _priority, name in sorted(numeric_candidates, key=lambda item: item[0])][:3]
        categorical = []
        sensitive_tokens = ("name", "email", "phone", "address", "identifier", "ssn", "birth")
        for item in schema:
            name = str(item.get("name", ""))
            types = {str(value).upper() for value in item.get("stored_types", [])}
            if (name and name not in numeric and not self._is_date_like(name, types)
                    and self._is_categorical_text(name, types)
                    and not any(token in name.casefold() for token in sensitive_tokens)
                    and not re.search(r"(?:^|_)(?:id|key|code|number|no)$", name, re.I)):
                categorical.append(name)
        categorical.sort(key=lambda name: not bool(re.search(
            r"(?:^|_)(?:department|location|office|site|region|category|role|status|team|group)(?:_|$)", name, re.I,
        )))

        steps = [{"operation": "summary", "label": "Dataset size and quality"}]
        if numeric:
            steps.append({
                "operation": "aggregate", "label": "Key numeric averages (" + ", ".join(numeric) + ")",
                "metrics": [{"function": "avg", "column": name,
                             "alias": f"average_{index + 1}_{re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')[:48]}"}
                            for index, name in enumerate(numeric)],
            })

        outcome = None
        for name, profile in (context.get("outcome_values") or {}).items():
            if name in {str(item.get("name", "")) for item in schema}:
                item = next(item for item in schema if item.get("name") == name)
                positive = resolve_positive_outcome(profile.get("values", []), item.get("stored_types", []))
                if positive is not None:
                    outcome = (name, positive)
                    break
        group_column = next((name for name in categorical if outcome and name != outcome[0]), None)
        if outcome and group_column:
            outcome_column, positive_value = outcome
            steps.append({
                "operation": "group_by", "label": f"Observed outcome rate by {group_column}",
                "group_by": [group_column], "sort_by": "metric_3", "sort_direction": "desc",
                "limit": 10,
                "metrics": [
                    {"function": "count", "alias": "group_records"},
                    {"function": "count", "condition": {
                        "column": outcome_column, "operator": "eq", "value": positive_value,
                    }, "alias": "positive_outcomes"},
                    {"function": "percentage", "numerator": "metric_2", "denominator": "metric_1",
                     "alias": "outcome_rate_percent"},
                ],
            })

        distribution_column = next((name for name in categorical if name != group_column), None)
        if distribution_column and len(steps) < 6:
            steps.append({
                "operation": "group_by", "label": f"Distribution by {distribution_column}",
                "group_by": [distribution_column], "metrics": [{"function": "count", "alias": "records"}],
                "sort_by": "metric_1", "sort_direction": "desc", "limit": 10,
            })
        if len(numeric) >= 2 and len(steps) < 6:
            steps.append({"operation": "correlation", "label": "Numeric association (correlation only)",
                          "columns": numeric[:2]})
        if numeric and len(steps) < 6:
            steps.append({"operation": "outliers", "label": f"Outliers / unusual values in {numeric[0]}",
                          "columns": [numeric[0]]})
        return steps[:6]

    def get_mapping_profile(self, batch_id, columns):
        """Read at most five non-identifying categorical examples per column in one query."""
        batch_id=validate_batch_id(batch_id)
        blocked=('name','email','phone','address','identifier','employee_id','employee_number','ssn','birth')
        eligible=[]
        for item in columns[:60]:
            name=item['name'].lower(); types={str(t).upper() for t in item.get('stored_types',[])}
            if (not re.fullmatch(r"[a-z][a-z0-9_]{0,254}", name)
                    or any(token in name for token in blocked)
                    or types.intersection({'INTEGER','NUMBER','DOUBLE','FLOAT','DECIMAL','FIXED','REAL'})):
                continue
            eligible.append(name)
        if not eligible:
            return []
        placeholders = ",".join("%s" for _ in eligible)
        sql = (
            "SELECT COLUMN_NAME,SAMPLE_VALUE FROM (SELECT F.KEY::STRING AS COLUMN_NAME, "
            "F.VALUE::STRING AS SAMPLE_VALUE,ROW_NUMBER() OVER(PARTITION BY F.KEY::STRING "
            "ORDER BY C.SOURCE_ROW_NUMBER) AS SAMPLE_INDEX "
            f"FROM (SELECT SOURCE_ROW_NUMBER,CLEAN_DATA FROM {SILVER} "
            "WHERE BATCH_ID = %s AND ROW_STATUS = %s ORDER BY SOURCE_ROW_NUMBER LIMIT 100) C, "
            "LATERAL FLATTEN(INPUT=>C.CLEAN_DATA) F "
            f"WHERE F.KEY::STRING IN ({placeholders}) AND F.VALUE IS NOT NULL) PROFILE_VALUES "
            "WHERE SAMPLE_INDEX <= 5"
        )
        rows=self._rows(sql,(batch_id,'VALID',*eligible))
        profile_by_column={name:[] for name in eligible}
        for name,value in rows:
            key=str(name).casefold()
            if key in profile_by_column and len(profile_by_column[key])<5:
                profile_by_column[key].append(str(value)[:80])
        profile=[{'column':name,'values':values} for name,values in profile_by_column.items() if values]
        return profile

    @staticmethod
    def _infer_semantic_mappings(columns):
        """Infer conservative, type-aware aliases from arbitrary observed headers."""
        concepts = {
            "income": ("salary", "earnings", "pay", "compensation", "ctc"),
            "salary": ("income", "earnings", "pay", "compensation", "ctc"),
            "ctc": ("salary", "compensation", "package", "annual salary", "pay"),
            "basic_pay": ("salary", "pay", "compensation", "base salary"),
            "gross_pay": ("salary", "pay", "compensation", "total pay"),
            "net_pay": ("salary", "pay", "take home pay", "compensation"),
            "base_pay": ("salary", "pay", "base salary", "compensation"),
            "package": ("salary", "ctc", "compensation"),
            "remuneration": ("salary", "pay", "compensation"),
            "revenue": ("sales amount", "total sales", "turnover"),
            "sales": ("revenue", "sales amount"),
            "employee": ("staff", "worker", "person"),
            "student": ("learner", "pupil"),
            "order_date": ("purchase date", "transaction date", "sale date"),
            "transaction_date": ("purchase date", "order date", "sale date"),
            "hire_date": ("joining date", "start date", "date of hire", "hire date"),
            "joining_date": ("hire date", "start date", "date of joining"),
            "termination_date": ("exit date", "resignation date", "end date"),
            "job_role": ("job title", "position", "designation"),
            "employee_number": ("employee id", "staff id", "employee identifier"),
            "department": ("division", "team", "business unit"),
            "location": ("office", "office location", "work location", "site", "workplace", "city"),
            "city": ("location", "office location", "site"),
            "region": ("territory", "sales region"),
            "experience": ("years worked", "tenure", "work experience"),
        }
        output=[]
        for item in columns:
            name=str(item.get('name','')).casefold()
            compact=re.sub(r'[^a-z0-9]+','_',name).strip('_')
            aliases=[]
            for token, synonyms in concepts.items():
                if compact==token or compact.endswith('_'+token) or compact.startswith(token+'_'):
                    aliases.extend(synonyms)
            # Avoid semantically unsafe collisions between similarly named measures.
            if 'monthly' in compact and any(x in compact for x in ('income','rate')):
                aliases=[a for a in aliases if a not in {'revenue','sales amount','total sales'}]
            if aliases:
                output.append({'column_name':name,'semantic_name':compact.replace('_',' '),'aliases':sorted(set(aliases)),'profile':{'stored_types':item.get('stored_types',[])}})
        return output

    def _ensure_column(self, batch_id: str, column: str) -> str:
        name = (column or "").strip().lower()
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,254}", name):
            raise ColumnUnavailable("Name a column from the selected upload to analyze it.")
        available = {item["name"] for item in self.get_dataset_context(batch_id)["columns"]}
        if name not in available:
            raise ColumnUnavailable(f"Column '{name}' is not present in the selected upload.")
        return name

    def get_dataset_summary(self, batch_id: str) -> dict[str, Any]:
        context = self.get_simple_dataset_context(batch_id)
        quality = self.get_dataset_quality_report(batch_id)
        return {"batch_id": context["batch_id"], "dataset": context, "quality": quality}

    def get_total_rows(self, batch_id: str) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        context = self.get_simple_dataset_context(batch_id)
        identifier = self._identifier_column(context)
        distinct_sql = (
            "COUNT(DISTINCT NULLIF(TRIM(GET(C.CLEAN_DATA, %s)::STRING),''))"
            if identifier else "NULL::NUMBER"
        )
        params = [batch_id]
        if identifier:
            params.append(identifier)
        params.append(batch_id)
        sql = (
            f"SELECT (SELECT COUNT(*) FROM {DB}.BRONZE.APP_UPLOAD_RECORD B WHERE B.BATCH_ID = %s) AS SOURCE_ROWS, "
            "COUNT_IF(C.ROW_STATUS = 'VALID') AS VALID_ROWS, "
            "COUNT_IF(C.ROW_STATUS = 'REJECTED') AS REJECTED_ROWS, "
            "COUNT_IF(C.ROW_STATUS = 'DUPLICATE') AS DUPLICATE_ROWS, "
            f"{distinct_sql} AS DISTINCT_IDENTIFIERS FROM {SILVER} C WHERE C.BATCH_ID = %s"
        )
        row = self._one(sql, tuple(params))
        if row is None:
            raise AnalystDataError("Snowflake returned no source-count result for this batch.")
        return {"batch_id": batch_id, "total_rows": int(row[0] or 0),
                "valid_rows": int(row[1] or 0), "rejected_rows": int(row[2] or 0),
                "duplicate_rows": int(row[3] or 0),
                "distinct_employee_ids": int(row[4]) if row[4] is not None else None,
                "identifier_column": identifier,
                "definition": "Bronze source row count; Silver status and distinct identifier metrics are reported separately.",
                "source": [f"{DB}.BRONZE.APP_UPLOAD_RECORD", SILVER],
                "query_evidence": {"sql_template": sql, "scope": "selected batch ID"}}

    def _get_record_quality_counts(self, batch_id: str) -> dict[str, Any]:
        ctx = self.get_dataset_context(batch_id)
        rows = self._rows(
            f"SELECT ROW_STATUS,COUNT(*) FROM {SILVER} WHERE BATCH_ID = %s GROUP BY ROW_STATUS",
            (ctx["batch_id"],),
        )
        counts = {str(status): int(count or 0) for status, count in rows}
        classified_rows = sum(counts.values())
        known_status_rows = sum(counts.get(status, 0) for status in ("VALID", "REJECTED", "DUPLICATE"))
        unclassified_rows = max(0, ctx["total_rows"] - known_status_rows)
        return {
            "batch_id": ctx["batch_id"], "total_rows": ctx["total_rows"],
            "valid_rows": counts.get("VALID", 0), "rejected_rows": counts.get("REJECTED", 0),
            "duplicate_rows": counts.get("DUPLICATE", 0), "classified_rows": classified_rows,
            "other_status_rows": classified_rows - known_status_rows,
            "unclassified_rows": unclassified_rows,
            "reconciled": ctx["total_rows"] == classified_rows and classified_rows == known_status_rows,
            "source": SILVER,
        }

    def get_valid_record_counts(self, batch_id: str) -> dict[str, Any]:
        return self._get_record_quality_counts(batch_id)

    def get_invalid_record_counts(self, batch_id: str) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        counts = self._get_record_quality_counts(batch_id)
        rows = self._rows(
            f"SELECT S.SOURCE_ROW_NUMBER,S.REJECT_REASONS,B.RAW_DATA "
            f"FROM {SILVER} S JOIN {DB}.BRONZE.APP_UPLOAD_RECORD B "
            "ON B.BATCH_ID = S.BATCH_ID AND B.SOURCE_ROW_NUMBER = S.SOURCE_ROW_NUMBER "
            "WHERE S.BATCH_ID = %s AND B.BATCH_ID = %s AND S.ROW_STATUS = %s "
            "ORDER BY S.SOURCE_ROW_NUMBER",
            (batch_id, batch_id, "REJECTED"),
        )
        records, source_columns = [], []
        for source_row, reasons, raw_data in rows:
            record = self._as_object(raw_data)
            for column in record:
                if column not in source_columns:
                    source_columns.append(column)
            records.append({**record, "_source_row_number": int(source_row),
                            "_rejection_reasons": self._as_reason_list(reasons)})
        return {**counts, "columns": [*source_columns, "_source_row_number", "_rejection_reasons"],
                "rows": records, "invalid_records": records,
                "source": [SILVER, f"{DB}.BRONZE.APP_UPLOAD_RECORD"],
                "detail_note": "Every rejected source record is shown with its original Bronze fields and Silver validation reasons. Duplicate rows are a separate status."}

    def get_total_columns(self, batch_id: str) -> dict[str, Any]:
        ctx = self.get_dataset_context(batch_id)
        return {"batch_id": ctx["batch_id"], "total_columns": ctx["column_count"], "columns": ctx["columns"], "source": f"{SILVER}.CLEAN_DATA"}

    def get_missing_values_by_column(self, batch_id: str) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        context = self.get_simple_dataset_context(batch_id)
        marker = self._one(
            f"SELECT COUNT(*) FROM {QUALITY} WHERE BATCH_ID = %s AND METRIC_NAME = %s",
            (batch_id, "STANDARDIZED_VALUES"),
        )
        if not marker or not int(marker[0] or 0):
            raise UnsupportedAnalysis(
                "Missing-value quality metadata is not recorded for this batch, so a missing-value count cannot be verified."
            )
        rows = self._rows(
            f"SELECT COLUMN_NAME,SUM(METRIC_VALUE) AS MISSING_COUNT FROM {QUALITY} WHERE BATCH_ID = %s AND METRIC_NAME = %s GROUP BY COLUMN_NAME ORDER BY MISSING_COUNT DESC,COLUMN_NAME LIMIT %s",
            (batch_id, "MISSING_VALUES", self.config.max_columns),
        )
        counts = {str(row[0]).casefold(): int(row[1] or 0) for row in rows}
        columns = [str(item["name"]).casefold() for item in context.get("columns", [])
                   if item.get("name") and str(item["name"]).casefold() in counts]
        optional = [name for name in columns if self._is_optional_manager_id(name)]
        by_column = []
        for name in columns:
            count = counts.get(name, 0)
            item = {"column": name, "count": count,
                    "percent_of_source_rows": round(count * 100.0 / context["total_rows"], 2)
                    if context["total_rows"] else None,
                    "optional": name in optional}
            by_column.append(item)
        by_column.sort(key=lambda item: (-item["count"], item["column"]))
        business_columns = [item for item in by_column if not item["optional"]]
        sample_records = self._missing_value_samples(batch_id, context, business_columns)
        for item in by_column:
            item["sample_records"] = sample_records.get(item["column"], [])
        return {"batch_id": batch_id, "by_column": by_column,
                "optional_column_missing_by_column": [item for item in by_column if item["optional"]],
                "optional_columns_excluded_from_total": optional,
                "total": sum(item["count"] for item in business_columns),
                "columns": ["column", "count", "percent_of_source_rows", "optional"],
                # Keep the table in sync with the complete by_column summary.
                # Optional fields remain visible and flagged, while `total`
                # continues to exclude optional manager identifiers.
                "rows": [{"column": item["column"], "count": item["count"],
                          "percent_of_source_rows": item["percent_of_source_rows"],
                          "optional": item["optional"]}
                         for item in by_column],
                "chart_type": "bar" if any(item["count"] for item in by_column) else None,
                "denominator": "all source rows in the selected batch",
                "source": [QUALITY, SILVER],
                "query_evidence": {
                    "metric_sql_template": f"SELECT COLUMN_NAME, SUM(METRIC_VALUE) FROM {QUALITY} WHERE BATCH_ID = %s AND METRIC_NAME = 'MISSING_VALUES' GROUP BY COLUMN_NAME",
                    "row_sample_sql_template": f"SELECT C.SOURCE_ROW_NUMBER, GET(C.CLEAN_DATA, %s)::STRING AS IDENTIFIER, GET(C.CLEAN_DATA, %s)::STRING AS VALUE FROM {SILVER} C WHERE C.BATCH_ID = %s AND (GET(C.CLEAN_DATA, %s) IS NULL OR TRIM(GET(C.CLEAN_DATA, %s)::STRING) = '')",
                    "scope": "selected batch ID; business fields present in discovered CLEAN_DATA schema",
                }}

    @staticmethod
    def _is_optional_manager_id(name: str) -> bool:
        canonical = re.sub(r"[^a-z0-9]+", "_", str(name).casefold()).strip("_")
        return "manager" in canonical and bool(re.search(r"(?:^|_)(?:id|identifier|number|no|key)$", canonical))

    def _identifier_column(self, context: dict[str, Any]) -> str | None:
        """Return one schema-backed person/record identifier, or None if ambiguous."""
        columns = [str(item.get("name", "")).casefold() for item in context.get("columns", [])]
        mappings = context.get("semantic_mappings", [])
        semantic = []
        for mapping in mappings:
            labels = [mapping.get("semantic_name", ""), *mapping.get("aliases", [])]
            if any(re.search(r"\b(employee|person|staff|worker|record)\s+(?:id|identifier|number|no)\b", str(label), re.I)
                   for label in labels):
                candidate = str(mapping.get("column_name", "")).casefold()
                if candidate in columns:
                    semantic.append(candidate)
        candidates = set(semantic)
        if not candidates:
            for name in columns:
                canonical = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
                if re.search(r"(?:^|_)(?:employee|person|staff|worker|record)_?(?:id|identifier|number|no|key|ref)$", canonical):
                    candidates.add(name)
        return next(iter(candidates)) if len(candidates) == 1 else None

    @staticmethod
    def _semantic_columns(context: dict[str, Any], concepts: set[str]) -> list[str]:
        """Match semantic labels to physical columns already observed in this batch."""
        schema = {str(item.get("name", "")).casefold() for item in context.get("columns", [])}
        labels_by_column = {name: {name.replace("_", " ")} for name in schema}
        for mapping in context.get("semantic_mappings", []) or []:
            column = str(mapping.get("column_name", "")).casefold()
            if column in schema:
                labels_by_column[column].update(
                    str(value).casefold() for value in
                    [mapping.get("semantic_name", ""), *mapping.get("aliases", [])] if value
                )
        matches = set()
        for column, labels in labels_by_column.items():
            for label in labels:
                normalized = re.sub(r"[^a-z0-9]+", " ", label).strip()
                if normalized in concepts or any(
                    re.search(rf"\b{re.escape(concept)}\b", normalized) for concept in concepts
                ):
                    matches.add(column)
                    break
        return sorted(matches)

    def _resolve_semantic_column(self, context, concepts, display_name):
        matches = self._semantic_columns(context, set(concepts))
        # Foreign keys and identifier attributes are not category dimensions.
        matches = [name for name in matches if not re.search(
            r"(?:^|_)(?:id|identifier|number|no|key|code|ref)$", name, re.I,
        )]
        if not matches:
            raise ColumnUnavailable(f"No {display_name} column or validated semantic mapping exists in this batch.")
        if len(matches) > 1:
            raise UnsupportedAnalysis(
                f"More than one column could mean {display_name} ({', '.join(matches)}); specify the intended column."
            )
        return matches[0]

    def _missing_value_samples(self, batch_id, context, columns):
        """Return a bounded source-row sample for columns with known missing cells."""
        selected = [item["column"] for item in columns if item.get("count", 0) > 0]
        if not selected:
            return {}
        identifier = self._identifier_column(context)
        pieces, params = [], []
        for column in selected:
            id_select = "GET(C.CLEAN_DATA, %s)::STRING" if identifier else "NULL::STRING"
            pieces.append(
                "SELECT %s AS COLUMN_NAME,C.SOURCE_ROW_NUMBER AS SOURCE_ROW_NUMBER, "
                f"{id_select} AS IDENTIFIER,GET(C.CLEAN_DATA, %s)::STRING AS VALUE "
                f"FROM {SILVER} C WHERE C.BATCH_ID = %s AND "
                "(GET(C.CLEAN_DATA, %s) IS NULL OR TRIM(GET(C.CLEAN_DATA, %s)::STRING) = '')"
            )
            params.append(column)
            if identifier:
                params.append(identifier)
            params.extend((column, batch_id, column, column))
        rows = self._rows("SELECT COLUMN_NAME,SOURCE_ROW_NUMBER,IDENTIFIER,VALUE FROM (" +
                          " UNION ALL ".join(pieces) + ") MISSING_SAMPLES "
                          "ORDER BY COLUMN_NAME,SOURCE_ROW_NUMBER LIMIT %s",
                          (*params, min(500, self.config.max_result_rows)))
        result = {}
        for column, row_number, identifier_value, value in rows:
            result.setdefault(str(column).casefold(), []).append({
                "source_row_number": int(row_number), "identifier": identifier_value, "value": value,
            })
        return result

    def get_missing_values(self, batch_id: str) -> dict[str, Any]:
        result = self.get_missing_values_by_column(batch_id)
        result["missing_values"] = result.pop("total")
        return result

    @staticmethod
    def _invalid_column(reason: str) -> str | None:
        for prefix in ("invalid_date:", "invalid_category:"):
            if reason.startswith(prefix):
                return reason[len(prefix):]
        return None

    def get_invalid_values_by_column(self, batch_id: str) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        rows = self._rows(
            f"SELECT COLUMN_NAME,SUM(METRIC_VALUE) AS ISSUE_COUNT FROM {QUALITY} WHERE BATCH_ID = %s AND METRIC_NAME = %s GROUP BY COLUMN_NAME ORDER BY ISSUE_COUNT DESC,COLUMN_NAME LIMIT %s",
            (batch_id, "INVALID_VALUES", self.config.max_columns),
        )
        rows_by_reason = self._rows(
            f"SELECT F.VALUE::STRING AS REASON,COUNT(DISTINCT C.SOURCE_ROW_NUMBER) AS ROW_COUNT "
            f"FROM {SILVER} C,LATERAL FLATTEN(INPUT=>C.REJECT_REASONS) F "
            "WHERE C.BATCH_ID = %s AND F.VALUE::STRING NOT IN (%s,%s) "
            "GROUP BY 1 ORDER BY 1 LIMIT %s",
            (batch_id, "duplicate_employee_id", "duplicate_record_in_batch", self.config.max_columns),
        )
        row_counts = {str(row[0]): int(row[1] or 0) for row in rows_by_reason if len(row) > 1}
        rows_with_issues_result = self._one(
            f"SELECT COUNT(DISTINCT C.SOURCE_ROW_NUMBER) FROM {SILVER} C,"
            "LATERAL FLATTEN(INPUT=>C.REJECT_REASONS) F WHERE C.BATCH_ID = %s "
            "AND F.VALUE::STRING NOT IN (%s,%s)",
            (batch_id, "duplicate_employee_id", "duplicate_record_in_batch"),
        )
        # Duplicate reasons are persisted alongside validation reasons by the ETL.
        # Keep them out of invalid issue counts; they have their own metrics.
        duplicate_reasons = {"duplicate_employee_id", "duplicate_record_in_batch"}
        data = [{"reason": str(r[0]), "column": self._invalid_column(str(r[0])),
                 "count": int(r[1] or 0), "rows_affected": row_counts.get(str(r[0]), 0)}
                for r in rows if str(r[0]) not in duplicate_reasons]
        return {"batch_id": batch_id, "by_reason": data,
                "by_column": [item for item in data if item["column"]],
                "unattributed_reasons": [item for item in data if item["column"] is None],
                "invalid_cell_count": None,
                "rows_with_validation_issues": int(rows_with_issues_result[0] or 0)
                if rows_with_issues_result else 0,
                "note": "These are validation issue occurrences and affected source rows, not a count of invalid cells. The current Silver schema does not attribute every validation reason to a specific cell. Duplicate reasons are excluded.",
                "source": QUALITY,
                "query_evidence": {
                    "reason_sql_template": f"SELECT COLUMN_NAME, SUM(METRIC_VALUE) FROM {QUALITY} WHERE BATCH_ID = %s AND METRIC_NAME = 'INVALID_VALUES' GROUP BY COLUMN_NAME",
                    "row_sql_template": f"SELECT COUNT(DISTINCT C.SOURCE_ROW_NUMBER) FROM {SILVER} C, LATERAL FLATTEN(INPUT=>C.REJECT_REASONS) F WHERE C.BATCH_ID = %s AND F.VALUE::STRING NOT IN ('duplicate_employee_id','duplicate_record_in_batch')",
                    "scope": "selected batch ID; persisted validation reason occurrences",
                }}

    def get_invalid_values(self, batch_id: str) -> dict[str, Any]:
        data = self.get_invalid_values_by_column(batch_id)
        data["validation_issue_count"] = sum(item["count"] for item in data["by_reason"])
        return data

    def get_duplicate_records(self, batch_id: str) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        context = self.get_simple_dataset_context(batch_id)
        counts = self._one(
            f"SELECT COUNT(*) FROM {SILVER} WHERE BATCH_ID = %s AND ROW_STATUS = %s", (batch_id, "DUPLICATE")
        )
        identifier_column = self._identifier_column(context)
        id_groups = id_rows = id_extras = 0
        if identifier_column:
            grouped = self._one(
                f"SELECT COUNT(*),COALESCE(SUM(G.ROW_COUNT),0),COALESCE(SUM(G.ROW_COUNT-1),0) FROM ("
                f"SELECT NULLIF(TRIM(GET(C.CLEAN_DATA, %s)::STRING),'') AS IDENTIFIER,COUNT(*) AS ROW_COUNT "
                f"FROM {SILVER} C WHERE C.BATCH_ID = %s GROUP BY 1 HAVING IDENTIFIER IS NOT NULL AND COUNT(*) > 1) G",
                (identifier_column, batch_id),
            )
            if grouped:
                id_groups, id_rows, id_extras = (int(value or 0) for value in grouped)
        exact = self._one(
            f"SELECT COUNT(*),COALESCE(SUM(G.ROW_COUNT),0),COALESCE(SUM(G.ROW_COUNT-1),0) FROM ("
            f"SELECT ROW_HASH,COUNT(*) AS ROW_COUNT FROM {SILVER} C WHERE C.BATCH_ID = %s "
            "GROUP BY ROW_HASH HAVING COUNT(*) > 1) G", (batch_id,),
        )
        exact_groups, exact_rows, exact_extras = (int(value or 0) for value in (exact or (0, 0, 0)))

        # Silver classifies duplicate membership and records its reasons, while
        # Bronze retains the complete original source row. Join on the selected
        # batch and source row so this report can include fields removed during
        # transformation. There is intentionally no row LIMIT: every member of
        # every duplicate group is required for a complete duplicate report.
        identifier_expression = (
            "NULLIF(TRIM(GET(S.CLEAN_DATA, %s)::STRING),'')" if identifier_column else "NULL::VARCHAR"
        )
        detail_params: list[Any] = ([identifier_column] if identifier_column else []) + [batch_id]
        detail_sql = (
            "SELECT G.SOURCE_ROW_NUMBER,G.IDENTIFIER,G.REJECT_REASONS,G.ROW_STATUS,"
            "G.IDENTIFIER_GROUP_SIZE,G.IDENTIFIER_ORDER,G.EXACT_GROUP_SIZE,G.EXACT_ORDER,G.ROW_HASH,B.RAW_DATA "
            "FROM (SELECT BASE.*,"
            "COUNT(*) OVER (PARTITION BY IDENTIFIER) AS IDENTIFIER_GROUP_SIZE,"
            "ROW_NUMBER() OVER (PARTITION BY IDENTIFIER ORDER BY SOURCE_ROW_NUMBER) AS IDENTIFIER_ORDER "
            "FROM (SELECT S.BATCH_ID,S.SOURCE_ROW_NUMBER,S.ROW_HASH,S.ROW_STATUS,S.REJECT_REASONS,"
            f"{identifier_expression} AS IDENTIFIER,"
            "COUNT(*) OVER (PARTITION BY S.ROW_HASH) AS EXACT_GROUP_SIZE,"
            "ROW_NUMBER() OVER (PARTITION BY S.ROW_HASH ORDER BY S.SOURCE_ROW_NUMBER) AS EXACT_ORDER "
            f"FROM {SILVER} S WHERE S.BATCH_ID = %s) BASE) G "
            f"JOIN {DB}.BRONZE.APP_UPLOAD_RECORD B "
            "ON B.BATCH_ID=G.BATCH_ID AND B.SOURCE_ROW_NUMBER=G.SOURCE_ROW_NUMBER "
            "WHERE (G.IDENTIFIER IS NOT NULL AND G.IDENTIFIER_GROUP_SIZE > 1) OR G.EXACT_GROUP_SIZE > 1 "
            "ORDER BY G.SOURCE_ROW_NUMBER"
        )
        detail_rows = self._rows(detail_sql, tuple(detail_params))
        complete_rows: list[dict[str, Any]] = []
        id_details: list[dict[str, Any]] = []
        exact_details: list[dict[str, Any]] = []
        raw_columns: list[str] = []
        for row in detail_rows:
            (source_row, identifier, reasons, row_status, id_group_size, id_order,
             exact_group_size, exact_order, row_hash, raw_data) = row
            record = self._as_object(raw_data)
            for key in record:
                if key not in raw_columns:
                    raw_columns.append(key)
            reason_list = self._as_reason_list(reasons)
            source_number = int(source_row)
            id_member = identifier is not None and int(id_group_size or 0) > 1
            exact_member = int(exact_group_size or 0) > 1
            item = {
                **record,
                "_source_row_number": source_number,
                "_row_status": str(row_status),
                "_duplicate_reasons": reason_list,
                "_duplicate_identifier": identifier,
                "_identifier_group_role": ("original" if int(id_order or 0) == 1 else "repeated") if id_member else None,
                "_exact_duplicate_role": ("original" if int(exact_order or 0) == 1 else "exact duplicate") if exact_member else None,
                "_row_hash": str(row_hash),
            }
            complete_rows.append(item)
            if id_member:
                id_details.append({"identifier": identifier, "source_row_number": source_number,
                                   "role": item["_identifier_group_role"], "reasons": reason_list,
                                   "record": record})
            if exact_member:
                exact_details.append({"row_hash": str(row_hash), "source_row_number": source_number,
                                      "role": item["_exact_duplicate_role"], "reasons": reason_list,
                                      "record": record})

        display_columns = [*raw_columns, "_source_row_number", "_row_status", "_duplicate_reasons",
                           "_duplicate_identifier", "_identifier_group_role", "_exact_duplicate_role", "_row_hash"]
        return {"batch_id": batch_id, "duplicate_records": int(counts[0] or 0) if counts else 0,
                "pipeline_duplicate_extra_rows": int(counts[0] or 0) if counts else 0,
                "duplicate_identifier_column": identifier_column,
                "duplicate_identifier_groups": id_groups,
                "rows_in_duplicate_identifier_groups": id_rows,
                "duplicate_identifier_extra_occurrences": id_extras,
                "duplicate_identifier_details": id_details,
                "exact_duplicate_groups": exact_groups,
                "rows_in_exact_duplicate_groups": exact_rows,
                "exact_duplicate_extra_occurrences": exact_extras,
                "exact_duplicate_details": exact_details,
                "pipeline_duplicate_sample": [{"source_row_number": row["_source_row_number"],
                                                "reasons": row["_duplicate_reasons"]}
                                               for row in complete_rows if row["_row_status"] == "DUPLICATE"],
                "columns": display_columns,
                "rows": complete_rows,
                "chart_type": None,
                "sample_limit": None,
                "source": [SILVER, f"{DB}.BRONZE.APP_UPLOAD_RECORD"],
                "row_source": f"{DB}.BRONZE.APP_UPLOAD_RECORD",
                "note": "Complete RAW_DATA source rows are joined by selected batch and source row number. Original/repeated roles use ascending source row number within each duplicate group; reasons are the recorded Silver validation reasons.",
                "query_evidence": {
                    "identifier_duplicate_sql_template": f"SELECT identifier, COUNT(*) FROM {SILVER} WHERE BATCH_ID = %s GROUP BY identifier HAVING COUNT(*) > 1",
                    "exact_duplicate_sql_template": f"SELECT ROW_HASH, COUNT(*) FROM {SILVER} WHERE BATCH_ID = %s GROUP BY ROW_HASH HAVING COUNT(*) > 1",
                    "scope": "all Silver duplicate groups and their complete Bronze source rows in the selected batch",
                }}

    @staticmethod
    def _as_object(value: Any) -> dict[str, Any]:
        """Decode a Snowflake VARIANT object without inventing absent fields."""
        if isinstance(value, dict):
            return value
        if isinstance(value, str):
            try:
                import json
                parsed = json.loads(value)
                if isinstance(parsed, dict):
                    return parsed
            except (TypeError, ValueError):
                pass
        return {}

    @staticmethod
    def _as_reason_list(value):
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return [str(item) for item in value]
        try:
            import json
            parsed = json.loads(value) if isinstance(value, str) else value
            return [str(item) for item in parsed] if isinstance(parsed, (list, tuple)) else [str(parsed)]
        except (TypeError, ValueError):
            return [str(value)]

    def get_unique_values(self, batch_id: str, column: str, limit: int = 50) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        column, types = self._plan_column(column, self.get_simple_dataset_context(batch_id))
        limit = max(1, min(int(limit), self.config.max_result_rows))
        value_expression = ("NULLIF(LOWER(TRIM(F.VALUE::STRING)), '')"
                            if self._is_categorical_text(column, types) else "F.VALUE::STRING")
        rows = self._rows(
            f"SELECT {value_expression} AS VALUE,COUNT(*) AS RECORDS FROM {SILVER} C,LATERAL FLATTEN(INPUT=>C.CLEAN_DATA) F WHERE C.BATCH_ID = %s AND LOWER(F.KEY::STRING) = %s AND F.VALUE IS NOT NULL GROUP BY 1 ORDER BY RECORDS DESC,VALUE LIMIT %s",
            (batch_id, column, limit),
        )
        return {"batch_id": batch_id, "column": column, "values": [{"value": r[0], "records": int(r[1])} for r in rows],
                "limit": limit, "source": SILVER}

    def get_column_data_types(self, batch_id: str) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        rows = self._rows(
            f"SELECT F.KEY::STRING AS COLUMN_NAME,TYPEOF(F.VALUE) AS STORED_TYPE,COUNT(*) AS OCCURRENCES FROM {SILVER} C,LATERAL FLATTEN(INPUT=>C.CLEAN_DATA) F WHERE C.BATCH_ID = %s GROUP BY 1,2 ORDER BY 1,2 LIMIT %s",
            (batch_id, self.config.max_columns),
        )
        grouped: dict[str, dict[str, int]] = {}
        for name, data_type, count in rows:
            grouped.setdefault(str(name), {})[str(data_type).upper()] = int(count or 0)
        return {"batch_id": batch_id, "columns": [{"column": n, "stored_types": types} for n, types in grouped.items()],
                "note": "Types describe normalized values persisted in Snowflake, not a separately stored source schema.", "source": SILVER}

    def get_numeric_statistics(self, batch_id: str, column: str) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id); column = self._ensure_column(batch_id, column)
        resolved_column, stored_types = self._plan_column(column, self.get_dataset_context(batch_id))
        if self._is_date_like(resolved_column, stored_types):
            raise UnsupportedAnalysis(
                f"Column '{resolved_column}' is date/time data. Use a date range or trend analysis instead of numeric statistics."
            )
        row = self._one(
            f"SELECT COUNT(TRY_TO_DOUBLE(F.VALUE::STRING)),MIN(TRY_TO_DOUBLE(F.VALUE::STRING)),MAX(TRY_TO_DOUBLE(F.VALUE::STRING)),AVG(TRY_TO_DOUBLE(F.VALUE::STRING)),MEDIAN(TRY_TO_DOUBLE(F.VALUE::STRING)) FROM {SILVER} C,LATERAL FLATTEN(INPUT=>C.CLEAN_DATA) F WHERE C.BATCH_ID = %s AND LOWER(F.KEY::STRING) = %s",
            (batch_id, column),
        )
        if not row or not row[0]:
            return {"batch_id": batch_id, "column": column, "available": False, "reason": "No numeric values are stored for this column."}
        return {"batch_id": batch_id, "column": column, "available": True,
                "count": int(row[0]), "minimum": row[1], "maximum": row[2], "average": row[3], "median": row[4], "source": SILVER}

    def get_categorical_summary(self, batch_id: str, column: str, limit: int = 20) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        column, types = self._plan_column(column, self.get_simple_dataset_context(batch_id))
        limit = max(1, min(int(limit), self.config.max_result_rows))
        value_expression = ("NULLIF(LOWER(TRIM(F.VALUE::STRING)), '')"
                            if self._is_categorical_text(column, types) else "F.VALUE::STRING")
        rows = self._rows(
            f"SELECT {value_expression},COUNT(*) FROM {SILVER} C,LATERAL FLATTEN(INPUT=>C.CLEAN_DATA) F WHERE C.BATCH_ID = %s AND LOWER(F.KEY::STRING) = %s AND F.VALUE IS NOT NULL GROUP BY 1 ORDER BY 2 DESC,1 LIMIT %s",
            (batch_id, column, limit),
        )
        return {"batch_id": batch_id, "column": column, "values": [{"value": r[0], "records": int(r[1])} for r in rows], "limit": limit, "source": SILVER}

    def get_employee_count(self, batch_id: str) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        # Employee counting needs only the already discovered physical schema.
        # Reuse the lightweight graph context so this fast path does not repeat
        # metadata queries or profile outcome categories for the same batch.
        context = self.get_simple_dataset_context(batch_id)
        identifier_column = self._identifier_column(context)
        if not identifier_column:
            raise UnsupportedAnalysis(
                "This dataset has no single unambiguous employee/person identifier, so a distinct employee count cannot be verified. "
                f"It contains {context['total_rows']} source rows; ask for a record count if that is what you need."
            )
        row = self._one(
            f"SELECT COUNT(DISTINCT NULLIF(TRIM(GET(C.CLEAN_DATA, %s)::STRING),'')), "
            f"COUNT(DISTINCT IFF(C.ROW_STATUS = %s,NULLIF(TRIM(GET(C.CLEAN_DATA, %s)::STRING),''),NULL)), "
            f"COUNT_IF(C.ROW_STATUS = %s),COUNT_IF(C.ROW_STATUS = %s),COUNT_IF(C.ROW_STATUS = %s) "
            f"FROM {SILVER} C WHERE C.BATCH_ID = %s",
            (identifier_column, "VALID", identifier_column, "VALID", "REJECTED", "DUPLICATE", batch_id),
        )
        return {"batch_id": batch_id, "employee_count": int(row[0] or 0) if row else 0,
                "distinct_employee_ids": int(row[0] or 0) if row else 0,
                "valid_distinct_employee_ids": int(row[1] or 0) if row else 0,
                "total_source_rows": context["total_rows"],
                "valid_rows": int(row[2] or 0) if row else 0,
                "rejected_rows": int(row[3] or 0) if row else 0,
                "pipeline_duplicate_extra_rows": int(row[4] or 0) if row else 0,
                "identifier_column": identifier_column, "source": [CONTROL, SILVER],
                "definition": "Distinct nonblank identifier values across all Silver rows; valid-only IDs and pipeline status counts are reported separately.",
                "query_evidence": {
                    "sql_template": f"SELECT COUNT(DISTINCT NULLIF(TRIM(GET(CLEAN_DATA, %s)::STRING),'')), COUNT(DISTINCT IFF(ROW_STATUS='VALID',NULLIF(TRIM(GET(CLEAN_DATA, %s)::STRING),''),NULL)), COUNT_IF(ROW_STATUS='VALID'), COUNT_IF(ROW_STATUS='REJECTED'), COUNT_IF(ROW_STATUS='DUPLICATE') FROM {SILVER} WHERE BATCH_ID = %s",
                    "identifier_column": identifier_column,
                    "scope": "selected batch ID",
                }}

    def get_employees_missing_department(self, batch_id: str) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        condition = "C.BATCH_ID = %s AND R.VALUE::STRING = %s"
        count = self._one(
            f"SELECT COUNT(DISTINCT C.SOURCE_ROW_NUMBER) FROM {SILVER} C,LATERAL FLATTEN(INPUT=>C.REJECT_REASONS) R WHERE {condition}",
            (batch_id, "missing_department"),
        )
        rows = self._rows(
            f"SELECT C.SOURCE_ROW_NUMBER,COALESCE(C.CLEAN_DATA:\"employee_number\"::STRING,C.CLEAN_DATA:\"employee_id\"::STRING,C.CLEAN_DATA:\"employee_no\"::STRING) AS EMPLOYEE_NUMBER FROM {SILVER} C,LATERAL FLATTEN(INPUT=>C.REJECT_REASONS) R WHERE {condition} ORDER BY C.SOURCE_ROW_NUMBER LIMIT %s",
            (batch_id, "missing_department", min(50, self.config.max_result_rows)),
        )
        return {"batch_id": batch_id, "employee_records": int(count[0] or 0) if count else 0,
                "sample": [{"source_row_number": r[0], "employee_number": r[1]} for r in rows],
                "source": SILVER, "note": "Only employee identifiers retained in Silver are returned; the sample is capped."}

    def get_department_summary(self, batch_id: str) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        context = self.get_simple_dataset_context(batch_id)
        department_column = self._resolve_semantic_column(
            context, {"department", "division", "team", "business unit", "organizational unit"}, "department",
        )
        identifier = self._identifier_column(context)
        employee_expression = f"COUNT(DISTINCT NULLIF(TRIM(GET(C.CLEAN_DATA, %s)::STRING),''))" if identifier else "NULL"
        percentage_expression = (
            "100.0 * COUNT(DISTINCT NULLIF(TRIM(GET(C.CLEAN_DATA, %s)::STRING),'')) / "
            f"NULLIF((SELECT COUNT(DISTINCT NULLIF(TRIM(GET(T.CLEAN_DATA, %s)::STRING),'')) FROM {GOLD_VALID_ROWS} T "
            "WHERE T.BATCH_ID = %s AND T.ROW_STATUS = %s),0)"
            if identifier else "NULL"
        )
        params = [department_column]
        if identifier:
            params.append(identifier)
            # The identifier appears in both the grouped count and percentage
            # numerator, then again in the denominator subquery.
            params.extend((identifier, identifier, batch_id, "VALID"))
        params.extend((batch_id, "VALID"))
        rows = self._rows(
            f"SELECT COALESCE(NULLIF(LOWER(TRIM(GET(C.CLEAN_DATA, %s)::STRING)),''),'(Missing department)') AS GROUP_VALUE,"
            f"{employee_expression} AS DISTINCT_PEOPLE,"
            f"{percentage_expression} AS PERCENT_OF_EMPLOYEES,COUNT(*) AS RECORDS "
            f"FROM {GOLD_VALID_ROWS} C WHERE C.BATCH_ID = %s AND C.ROW_STATUS = %s "
            "GROUP BY 1 ORDER BY DISTINCT_PEOPLE DESC NULLS LAST,RECORDS DESC,GROUP_VALUE",
            tuple(params),
        )
        groups = [{"department": r[0], "employees": int(r[1]) if r[1] is not None else None,
                   "percent_of_employees": float(r[2]) if r[2] is not None else None,
                   "records": int(r[3] or 0)} for r in rows]
        missing_group = next((item for item in groups if item["department"] == "(Missing department)"), None)
        departments = [item for item in groups if item["department"] != "(Missing department)"]
        return {"batch_id": batch_id, "group_column": department_column,
                "identifier_column": identifier,
                "departments": departments,
                "missing_department_employees": (missing_group.get("employees")
                                                   if missing_group and identifier else None),
                "missing_department_records": missing_group.get("records") if missing_group else 0,
                "missing_department_count_type": "distinct valid identifiers" if identifier else "valid records",
                "columns": ["department", "employees", "percent_of_employees", "records"],
                "rows": groups, "chart_type": "bar" if groups else None,
                "source": FACT, "population": "valid Gold rows",
                "note": ("Null or blank department values are grouped separately as '(Missing department)' among valid Gold rows. "
                         "Pipeline missing-value metrics can include rejected or duplicate rows, so their totals may differ. "
                         "Department labels are trimmed and lowercased for grouping; identifier values retain their original spelling.")}

    def get_location_summary(self, batch_id: str) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        context = self.get_simple_dataset_context(batch_id)
        location_column = self._resolve_semantic_column(
            context, {"location", "office location", "work location", "site", "workplace", "office", "city"},
            "location",
        )
        identifier = self._identifier_column(context)
        people_expression = f"COUNT(DISTINCT NULLIF(TRIM(GET(C.CLEAN_DATA, %s)::STRING),''))" if identifier else "NULL"
        percentage_expression = (
            "100.0 * COUNT(DISTINCT NULLIF(TRIM(GET(C.CLEAN_DATA, %s)::STRING),'')) / "
            f"NULLIF((SELECT COUNT(DISTINCT NULLIF(TRIM(GET(T.CLEAN_DATA, %s)::STRING),'')) FROM {GOLD_VALID_ROWS} T "
            "WHERE T.BATCH_ID = %s AND T.ROW_STATUS = %s),0)"
            if identifier else "NULL"
        )
        params = [location_column]
        if identifier:
            params.append(identifier)
            # Bind both identifiers used by the percentage expression before
            # the denominator batch/status parameters.
            params.extend((identifier, identifier, batch_id, "VALID"))
        params.extend((batch_id, "VALID"))
        rows = self._rows(
            f"SELECT COALESCE(NULLIF(LOWER(TRIM(GET(C.CLEAN_DATA, %s)::STRING)),''),'(Missing location)') AS GROUP_VALUE,{people_expression} AS DISTINCT_PEOPLE,"
            f"{percentage_expression} AS PERCENT_OF_EMPLOYEES,COUNT(*) AS RECORDS "
            f"FROM {GOLD_VALID_ROWS} C WHERE C.BATCH_ID = %s AND C.ROW_STATUS = %s "
            "GROUP BY 1 ORDER BY DISTINCT_PEOPLE DESC NULLS LAST,RECORDS DESC,GROUP_VALUE",
            tuple(params),
        )
        groups = [{"value": row[0], "employees": int(row[1]) if row[1] is not None else None,
                   "percent_of_employees": float(row[2]) if row[2] is not None else None,
                   "records": int(row[3] or 0)} for row in rows]
        return {"batch_id": batch_id, "group_column": location_column,
                "identifier_column": identifier,
                "groups": groups,
                "columns": ["value", "employees", "percent_of_employees", "records"],
                "rows": groups, "chart_type": "bar" if groups else None,
                "source": FACT, "population": "valid Gold rows",
                "grouping_note": ("Location labels are trimmed and lowercased for grouping. "
                                  "Null or blank values are grouped as '(Missing location)'. Identifier values are unchanged."),
                "query_evidence": {"sql_template": f"SELECT COALESCE(NULLIF(LOWER(TRIM(GET(C.CLEAN_DATA, %s)::STRING)),''),'(Missing location)'), COUNT(DISTINCT NULLIF(TRIM(GET(C.CLEAN_DATA, %s)::STRING),'')), COUNT(*) FROM {GOLD_VALID_ROWS} C WHERE C.BATCH_ID = %s AND C.ROW_STATUS = %s GROUP BY 1",
                                   "location_column": location_column, "identifier_column": identifier}}

    def get_salary_statistics(self, batch_id: str) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        context = self.get_simple_dataset_context(batch_id)
        candidate_columns = self._semantic_columns(context, SALARY_CONCEPTS)
        type_by_name = {
            str(item.get("name", "")).casefold(): {str(v).upper() for v in item.get("stored_types", [])}
            for item in context.get("columns", [])
        }
        # Prefer natively numeric compensation columns; when stored as text
        # (e.g., formatted currency strings like "₹75,000" or "75000 INR", or
        # mixed dirty rows), validate whether Snowflake can parse numeric values.
        numeric_salary_columns = [
            col for col in candidate_columns
            if type_by_name.get(col, set()).intersection(_NUMERIC_STORED_TYPES)
        ]
        textual_salary_columns = [
            col for col in candidate_columns
            if col not in numeric_salary_columns
            and type_by_name.get(col, set()).intersection({"VARCHAR", "TEXT", "STRING"})
            and not self._is_date_like(col, type_by_name.get(col, set()))
            and not re.search(r"(?:^|_)(?:id|identifier|key|code|number|no|hike|percent|pct|rate|ratio|flag)$", col, re.I)
        ]
        salary_columns = list(numeric_salary_columns)
        if not salary_columns and textual_salary_columns:
            for col in textual_salary_columns:
                num_expr = self._numeric_sql_expr("GET(C.CLEAN_DATA, %s)::STRING", col, type_by_name.get(col, set()), clean_currency=True)
                check = self._one(
                    f"SELECT COUNT_IF({num_expr} IS NOT NULL) FROM {GOLD_VALID_ROWS} C WHERE C.BATCH_ID = %s AND C.ROW_STATUS = %s",
                    (col, batch_id, "VALID"),
                )
                if check and int(check[0] or 0) > 0:
                    salary_columns.append(col)
        if not salary_columns:
            raise ColumnUnavailable(
                "No unambiguous numeric salary, pay, CTC, or compensation column was found in this batch. "
                f"Available columns: {', '.join(sorted(type_by_name))}."
            )
        uses_currency_cleaning = any(col in textual_salary_columns for col in salary_columns)
        val_expr = (
            self._numeric_sql_expr("F.VALUE::STRING", salary_columns[0], set(), clean_currency=True)
            if uses_currency_cleaning else "TRY_TO_DOUBLE(F.VALUE::STRING)"
        )
        column_placeholders = ",".join("%s" for _ in salary_columns)
        rows = self._rows(
            f"SELECT F.KEY::STRING AS SOURCE_COLUMN,COUNT({val_expr}),"
            f"MIN({val_expr}),MAX({val_expr}),"
            f"AVG({val_expr}),MEDIAN({val_expr}) "
            f"FROM {GOLD_VALID_ROWS} C,LATERAL FLATTEN(INPUT=>C.CLEAN_DATA) F WHERE C.BATCH_ID = %s "
            f"AND LOWER(F.KEY::STRING) IN ({column_placeholders}) GROUP BY 1 ORDER BY 1 LIMIT %s",
            (batch_id, *salary_columns, min(len(salary_columns), self.config.max_result_rows)),
        )
        return {"batch_id": batch_id, "by_source_column": [{"column": r[0], "count": int(r[1] or 0), "minimum": r[2], "maximum": r[3], "average": r[4], "median": r[5]} for r in rows],
                "analyzed_columns": salary_columns,
                "note": "Validated numeric compensation columns are reported separately because source units may differ; units are not inferred.", "source": FACT}

    def get_attendance_summary(self, batch_id: str) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        context = self.get_simple_dataset_context(batch_id)
        numeric_types = {"INTEGER", "DECIMAL", "DOUBLE", "FLOAT", "NUMBER", "FIXED", "REAL", "NUMERIC"}
        available = {
            str(item.get("name", "")).casefold(): item
            for item in context.get("columns", [])
            if isinstance(item, dict) and item.get("name")
        }
        # Prefer an exact, numeric attendance-days field over similarly named
        # categorical fields such as attendance_period or attendance_status.
        column = None
        for candidate in ("attendance_days", "attendance_count", "days_attended",
                          "days_present", "days_worked"):
            item = available.get(candidate)
            if item:
                column = candidate
                break
        if column is None:
            column = self._resolve_semantic_column(
                context, {"attendance", "attendance days", "days attended", "days present",
                          "days worked", "attendance count"}, "attendance measure",
            )
        row = self._one(
            f"SELECT COUNT(TRY_TO_DOUBLE(GET(C.CLEAN_DATA, %s)::STRING)),"
            f"AVG(TRY_TO_DOUBLE(GET(C.CLEAN_DATA, %s)::STRING)),"
            f"MEDIAN(TRY_TO_DOUBLE(GET(C.CLEAN_DATA, %s)::STRING)),"
            f"MIN(TRY_TO_DOUBLE(GET(C.CLEAN_DATA, %s)::STRING)),"
            f"MAX(TRY_TO_DOUBLE(GET(C.CLEAN_DATA, %s)::STRING)),"
            f"SUM(TRY_TO_DOUBLE(GET(C.CLEAN_DATA, %s)::STRING)),"
            f"COUNT_IF(GET(C.CLEAN_DATA, %s) IS NULL OR TRIM(GET(C.CLEAN_DATA, %s)::STRING) = ''),"
            f"COUNT_IF(GET(C.CLEAN_DATA, %s) IS NOT NULL AND TRY_TO_DOUBLE(GET(C.CLEAN_DATA, %s)::STRING) IS NULL) "
            f"FROM {GOLD_VALID_ROWS} C WHERE C.BATCH_ID = %s AND C.ROW_STATUS = %s",
            (column, column, column, column, column, column, column, column, column, column, batch_id, "VALID"),
        )
        count = int(row[0] or 0) if row else 0
        if not count:
            raise UnsupportedAnalysis(f"The discovered attendance field '{column}' has no numeric values in valid records.")
        item = {"column": column, "observations": count, "average": row[1], "median": row[2],
                "minimum": row[3], "maximum": row[4], "total_attendance_days": row[5],
                "missing_values": int(row[6] or 0), "invalid_values": int(row[7] or 0)}
        return {"batch_id": batch_id, "column": column, "analyzed_columns": [column],
                **{key: value for key, value in item.items() if key != "column"},
                "columns": list(item), "rows": [item], "available": True, "source": FACT,
                "population": "valid Gold rows"}

    def get_employee_status_analysis(self, batch_id: str) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        context = self.get_simple_dataset_context(batch_id)
        status_column = self._resolve_semantic_column(
            context, {"employment status", "employee status", "work status", "employment state"},
            "employment status",
        )
        identifier = self._identifier_column(context)
        people_count = (f"COUNT(DISTINCT NULLIF(TRIM(GET(C.CLEAN_DATA, %s)::STRING),''))"
                        if identifier else "COUNT(*)")
        params = [status_column]
        if identifier:
            params.append(identifier)
        params.extend((batch_id, "VALID"))
        rows = self._rows(
            f"SELECT COALESCE(NULLIF(LOWER(TRIM(GET(C.CLEAN_DATA, %s)::STRING)),''),'(Missing status)') AS STATUS,"
            f"{people_count} AS PEOPLE,COUNT(*) AS RECORDS FROM {GOLD_VALID_ROWS} C "
            "WHERE C.BATCH_ID = %s AND C.ROW_STATUS = %s GROUP BY 1 ORDER BY PEOPLE DESC,STATUS",
            tuple(params),
        )
        groups = [{"status": str(r[0]), "employees": int(r[1] or 0), "records": int(r[2] or 0)} for r in rows]
        active_count = sum(item["employees"] for item in groups if item["status"].strip().casefold() == "active")
        inactive_count = sum(item["employees"] for item in groups if item["status"].strip().casefold() == "inactive")
        unclassified = [
            item["status"] for item in groups
            if item["status"].strip().casefold() not in {"active", "inactive", "(missing status)"}
        ]
        note = (
            "Status categories are trimmed and compared case-insensitively. "
            "Only exact 'active' and 'inactive' values are counted as active/inactive."
        )
        if unclassified:
            note += (
                f" Other observed categories needing explicit classification rule before inclusion: "
                f"{', '.join(unclassified)}."
            )
        return {"batch_id": batch_id, "status_column": status_column, "identifier_column": identifier,
                "active_employees": active_count, "inactive_employees": inactive_count,
                "unclassified_statuses": unclassified, "rows": groups,
                "columns": ["status", "employees", "records"], "chart_type": "bar" if groups else None,
                "source": FACT, "population": "valid Gold rows", "note": note}

    def get_employee_records_by_id(self, batch_id: str, value: str) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        context = self.get_simple_dataset_context(batch_id)
        identifier = self._identifier_column(context)
        if not identifier:
            raise UnsupportedAnalysis("This batch has no unambiguous employee or person identifier column.")
        if not isinstance(value, str) or not value.strip() or len(value.strip()) > 200:
            raise UnsupportedAnalysis("Provide one employee identifier value to look up.")
        rows = self._rows(
            f"SELECT B.SOURCE_ROW_NUMBER,B.RAW_DATA,S.ROW_STATUS,S.REJECT_REASONS "
            f"FROM {DB}.BRONZE.APP_UPLOAD_RECORD B LEFT JOIN {SILVER} S "
            "ON S.BATCH_ID = B.BATCH_ID AND S.SOURCE_ROW_NUMBER = B.SOURCE_ROW_NUMBER "
            "WHERE B.BATCH_ID = %s AND TRIM(GET(B.RAW_DATA, %s)::STRING) = %s "
            "ORDER BY B.SOURCE_ROW_NUMBER",
            (batch_id, identifier, value.strip()),
        )
        records, columns = [], []
        for source_row, raw_data, row_status, reasons in rows:
            record = self._as_object(raw_data)
            for key in record:
                if key not in columns:
                    columns.append(key)
            records.append({**record, "_source_row_number": int(source_row), "_row_status": row_status,
                            "_validation_reasons": self._as_reason_list(reasons)})
        if not records:
            raise UnsupportedAnalysis(f"No source record with {identifier}={value.strip()} exists in this batch.")
        return {"batch_id": batch_id, "identifier_column": identifier, "identifier_value": value.strip(),
                "columns": [*columns, "_source_row_number", "_row_status", "_validation_reasons"],
                "rows": records, "source": [f"{DB}.BRONZE.APP_UPLOAD_RECORD", SILVER],
                "note": "All matching source rows are returned, including duplicates or rejected records, with pipeline status where available."}

    def get_date_range(self, batch_id: str) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        rows = self._rows(
            f"SELECT F.KEY::STRING AS DATE_COLUMN,MIN(COALESCE(TRY_TO_DATE(F.VALUE::STRING,'YYYY-MM-DD'),TRY_TO_DATE(F.VALUE::STRING,'MM/DD/YYYY'),TRY_TO_DATE(F.VALUE::STRING,'DD/MM/YYYY'),TRY_TO_DATE(F.VALUE::STRING,'YYYY/MM/DD'),TRY_TO_DATE(F.VALUE::STRING,'DD-MM-YYYY'),TRY_TO_DATE(F.VALUE::STRING,'MM-DD-YYYY'))),MAX(COALESCE(TRY_TO_DATE(F.VALUE::STRING,'YYYY-MM-DD'),TRY_TO_DATE(F.VALUE::STRING,'MM/DD/YYYY'),TRY_TO_DATE(F.VALUE::STRING,'DD/MM/YYYY'),TRY_TO_DATE(F.VALUE::STRING,'YYYY/MM/DD'),TRY_TO_DATE(F.VALUE::STRING,'DD-MM-YYYY'),TRY_TO_DATE(F.VALUE::STRING,'MM-DD-YYYY'))),COUNT(COALESCE(TRY_TO_DATE(F.VALUE::STRING,'YYYY-MM-DD'),TRY_TO_DATE(F.VALUE::STRING,'MM/DD/YYYY'),TRY_TO_DATE(F.VALUE::STRING,'DD/MM/YYYY'),TRY_TO_DATE(F.VALUE::STRING,'YYYY/MM/DD'),TRY_TO_DATE(F.VALUE::STRING,'DD-MM-YYYY'),TRY_TO_DATE(F.VALUE::STRING,'MM-DD-YYYY'))) FROM {SILVER} C,LATERAL FLATTEN(INPUT=>C.CLEAN_DATA) F WHERE C.BATCH_ID = %s AND REGEXP_LIKE(LOWER(F.KEY::STRING),'(^date$|date$|_date$|_at$|_on$|^dob$|^birthdate$|^hiredate$|^startdate$|^terminationdate$)') GROUP BY 1 ORDER BY 1 LIMIT %s",
            (batch_id, min(50, self.config.max_result_rows)),
        )
        return {"batch_id": batch_id, "date_columns": [{"column": r[0], "earliest": r[1], "latest": r[2], "dated_values": int(r[3] or 0)} for r in rows],
                "available": bool(rows), "source": SILVER}

    def get_dataset_quality_report(self, batch_id: str) -> dict[str, Any]:
        batch_id = validate_batch_id(batch_id)
        ctx = self.get_dataset_context(batch_id)
        status_rows = self._rows(
            f"SELECT ROW_STATUS,COUNT(*) FROM {SILVER} WHERE BATCH_ID = %s GROUP BY ROW_STATUS ORDER BY ROW_STATUS", (batch_id,)
        )
        missing = self.get_missing_values_by_column(batch_id)
        invalid = self.get_invalid_values_by_column(batch_id)
        valid = sum(int(r[1]) for r in status_rows if r[0] == "VALID")
        rejected = sum(int(r[1]) for r in status_rows if r[0] == "REJECTED")
        duplicate = sum(int(r[1]) for r in status_rows if r[0] == "DUPLICATE")
        total = ctx["total_rows"]
        return {"batch_id": batch_id, "total_rows": total, "valid_rows": valid, "rejected_rows": rejected,
                "duplicate_rows": duplicate, "missing_values": missing["total"],
                "missing_by_column": missing["by_column"], "validation_issue_count": sum(x["count"] for x in invalid["by_reason"]),
                "validation_issues_by_reason": invalid["by_reason"],
                "quality_percent": round(valid * 100.0 / total, 2) if total else None,
                "reconciled": total == valid + rejected + duplicate,
                "source": [CONTROL, SILVER, QUALITY]}

    @staticmethod
    def _plan_column(name: str, context: dict[str, Any]) -> tuple[str, set[str]]:
        if not isinstance(name, str):
            raise ColumnUnavailable("Name a column from the selected upload to analyze it.")
        key = name.strip().lower()
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,254}", key):
            raise ColumnUnavailable("The requested column name is invalid; use a column from the selected upload.")
        for item in context["columns"]:
            if item["name"].lower() == key:
                types = item.get("stored_types") or []
                return key, {str(value).upper() for value in types}
        alias_matches=[]
        for mapping in context.get("semantic_mappings", []):
            aliases=[mapping.get("semantic_name", ""), *mapping.get("aliases", [])]
            if key.casefold() in {str(alias).casefold() for alias in aliases}:
                alias_matches.append(mapping.get("column_name", ""))
        alias_matches=set(alias_matches)
        if len(alias_matches)==1:
            return SnowflakeAnalystTools._lookup_type(next(iter(alias_matches)),context)
        if len(alias_matches)>1:
            raise ColumnUnavailable(f"'{name}' matches multiple mapped fields; use the exact column name.")
        canonical = re.sub(r"[^a-z0-9]", "", key)
        matches = [item for item in context["columns"]
                   if re.sub(r"[^a-z0-9]", "", str(item.get("name", "")).lower()) == canonical]
        if len(matches) == 1:
            item = matches[0]
            types = item.get("stored_types") or []
            return str(item["name"]).lower(), {str(value).upper() for value in types}
        if len(matches) > 1:
            raise ColumnUnavailable(
                f"Column name '{name}' matches more than one field in the selected upload; use the exact schema name."
            )
        raise ColumnUnavailable(f"Column '{name}' is not present in the selected upload.")

    @staticmethod
    def _lookup_type(name,context):
        item=next((c for c in context["columns"] if c["name"].casefold()==str(name).casefold()),None)
        if not item: raise ColumnUnavailable("The mapped column is no longer present in the selected upload.")
        return item["name"].lower(),{str(v).upper() for v in item.get("stored_types",[])}

    @staticmethod
    def _variant_value(column: str) -> str:
        # Column keys are always bound values; no user/model text becomes SQL.
        return "GET(C.CLEAN_DATA, %s)::STRING"

    @staticmethod
    def _is_textual(types: set[str]) -> bool:
        return bool(types.intersection({"VARCHAR", "TEXT", "STRING", "CHAR", "CHARACTER"}))

    @staticmethod
    def _is_categorical_text(column: str, types: set[str]) -> bool:
        if not SnowflakeAnalystTools._is_textual(types):
            return False
        name = re.sub(r"[^a-z0-9]+", "_", str(column).casefold()).strip("_")
        if name in {"id", "identifier", "key", "ref", "uuid", "guid"}:
            return False
        protected_suffixes = ("_id", "_identifier", "_key", "_ref", "_uuid", "_number", "_no", "_code", "_zip", "_phone")
        protected_tokens = ("first_name", "last_name", "full_name", "employee_name", "person_name",
                            "customer_name", "student_name", "email", "phone", "mobile", "address",
                            "description", "comment", "notes", "message", "free_text", "url", "website",
                            "birth_date", "hire_date")
        return (not name.endswith(protected_suffixes)
                and not any(token in name for token in protected_tokens)
                and name not in {"name", "employee", "person", "customer", "student"}
                and not name.endswith(("_date", "_time", "_at", "_on"))
                and "timestamp" not in name)

    @staticmethod
    def _category_expression(column: str, types: set[str], alias: str = "C") -> str:
        value = f"GET({alias}.CLEAN_DATA, %s)::STRING"
        if SnowflakeAnalystTools._is_categorical_text(column, types):
            return f"COALESCE(NULLIF(LOWER(TRIM({value})), ''), '(missing)')"
        return f"COALESCE({value}, '(missing)')"

    @staticmethod
    def _is_date_like(column: str, types: set[str]) -> bool:
        date_types = {"DATE", "TIME", "TIMESTAMP", "TIMESTAMP_NTZ", "TIMESTAMP_LTZ", "TIMESTAMP_TZ"}
        canonical = re.sub(r"[^a-z0-9]+", "", (column or "").lower())
        name_looks_date_like = (
            canonical.startswith(("date", "dob", "birthdate", "hiredate", "startdate", "terminationdate"))
            or canonical.endswith(("date", "time", "timestamp"))
            or "timestamp" in canonical
        )
        return bool(types.intersection(date_types)) or name_looks_date_like

    @staticmethod
    def _numeric_sql_expr(value_sql: str, column: str | None = None, types: set[str] | None = None,
                          clean_currency: bool = False) -> str:
        """Return a safe Snowflake TRY_TO_DOUBLE expression.

        For natively numeric columns, emits TRY_TO_DOUBLE(<value_sql>) directly.
        For textual currency/salary columns, strips currency symbols, commas,
        and ISO currency codes inside TRY_TO_DOUBLE so formatted strings like
        "₹75,000", "$1,234.50", or "75000 INR" parse accurately.
        """
        upper_types = {str(v).upper() for v in (types or set())}
        if upper_types.intersection(_NUMERIC_STORED_TYPES) and not clean_currency:
            return f"TRY_TO_DOUBLE({value_sql})"
        col_norm = re.sub(r"[^a-z0-9]+", "_", str(column or "").casefold())
        is_currency_like = clean_currency or any(token in col_norm for token in _CURRENCY_COLUMN_TOKENS)
        if not is_currency_like:
            return f"TRY_TO_DOUBLE({value_sql})"
        stripped = (
            f"NULLIF(TRIM(REGEXP_REPLACE(REGEXP_REPLACE({value_sql}, '[$,₹€£¥]', ''), "
            r"'^(INR|USD|EUR|GBP|JPY|AUD|CAD|SGD|AED|CHF|RS\\.?)\\s+|\\s+(INR|USD|EUR|GBP|JPY|AUD|CAD|SGD|AED|CHF|RS\\.?)$', '', 1, 0, 'i')), '')"
        )
        return f"TRY_TO_DOUBLE({stripped})"

    def _require_numeric_values(self, batch_id: str, column: str, types: set[str]) -> None:
        if self._is_date_like(column, types):
            raise UnsupportedAnalysis(
                f"Column '{column}' is date/time data. Numeric aggregations cannot be applied to it."
            )
        if {str(v).upper() for v in (types or set())}.intersection(_NUMERIC_STORED_TYPES):
            return
        num_expr = self._numeric_sql_expr("GET(C.CLEAN_DATA, %s)::STRING", column, types)
        row = self._one(
            f"SELECT COUNT_IF({num_expr} IS NOT NULL) FROM {SILVER} C WHERE C.BATCH_ID = %s AND C.ROW_STATUS = %s",
            (column, batch_id, "VALID"),
        )
        if not row or not int(row[0] or 0):
            raise UnsupportedAnalysis(f"Column '{column}' has no values Snowflake can interpret as numeric.")

    def _build_filter_where(
        self,
        batch_id: str,
        filters: list[Any],
        filter_logic: str,
        context: dict[str, Any],
        sf_date_sql: str,
        sf_date_param_count: int,
    ) -> tuple[list[str], list[Any]]:
        where_parts = ["C.BATCH_ID = %s", "C.ROW_STATUS = %s"]
        where_params: list[Any] = [batch_id, "VALID"]
        if not filters:
            return where_parts, where_params
        if len(filters) > 3:
            raise UnsupportedAnalysis("At most three filter conditions can be applied at once.")
        if filter_logic not in {"and", "or"}:
            raise UnsupportedAnalysis("Filter logic must be AND or OR.")
        filter_ops = {
            "eq": "=", "ne": "<>", "gt": ">", "gte": ">=", "lt": "<", "lte": "<=",
            "date_gt": ">", "date_gte": ">=", "date_lt": "<", "date_lte": "<=", "contains": "ILIKE",
        }
        filter_clauses = []
        for item in filters:
            if not isinstance(item, dict):
                raise UnsupportedAnalysis("A filter condition is invalid.")
            column, types = self._plan_column(item.get("column"), context)
            operator = item.get("operator")
            value = item.get("value")
            if operator == "is_null":
                filter_clauses.append("NULLIF(TRIM(GET(C.CLEAN_DATA, %s)::STRING),'') IS NULL")
                where_params.append(column)
            elif operator == "not_null":
                filter_clauses.append("NULLIF(TRIM(GET(C.CLEAN_DATA, %s)::STRING),'') IS NOT NULL")
                where_params.append(column)
            elif operator in filter_ops:
                if value is None:
                    raise UnsupportedAnalysis("Each comparison filter needs a value.")
                if operator in {"date_gt", "date_gte", "date_lt", "date_lte"}:
                    if not self._is_date_like(column, types):
                        raise UnsupportedAnalysis(f"Column '{column}' is not a discovered date/time field.")
                    left = sf_date_sql
                    where_params.extend([column] * sf_date_param_count)
                elif operator in {"gt", "gte", "lt", "lte"}:
                    self._require_numeric_values(batch_id, column, types)
                    left = self._numeric_sql_expr("GET(C.CLEAN_DATA, %s)::STRING", column, types)
                    where_params.append(column)
                elif "BOOLEAN" in types:
                    if operator not in {"eq", "ne"}:
                        raise UnsupportedAnalysis("Boolean filters support only equality or null checks.")
                    left = "TRY_TO_BOOLEAN(GET(C.CLEAN_DATA, %s)::STRING)"
                    where_params.append(column)
                    value = _boolean_filter_value(value)
                elif self._is_categorical_text(column, types):
                    left = "LOWER(TRIM(GET(C.CLEAN_DATA, %s)::STRING))"
                    where_params.append(column)
                    value = str(value).strip().lower()
                else:
                    left = "GET(C.CLEAN_DATA, %s)::STRING"
                    where_params.append(column)
                filter_clauses.append(f"{left} {filter_ops[operator]} %s")
                where_params.append(f"%{value}%" if operator == "contains" else str(value))
            else:
                raise UnsupportedAnalysis("That filter operator is not supported.")
        if filter_clauses:
            where_parts.append(f"({' {} '.format(filter_logic.upper()).join(filter_clauses)})")
        return where_parts, where_params

    @staticmethod
    def _default_record_columns(context: dict[str, Any], limit: int = 8) -> list[str]:
        cols = [str(item.get("name")) for item in (context.get("columns") or [])
                if isinstance(item, dict) and item.get("name")]
        priority_tokens = (
            "employee", "person", "staff", "worker", "name", "department",
            "location", "city", "role", "title", "salary", "income", "pay", "status", "hire",
        )
        ranked = sorted(
            cols,
            key=lambda c: (0 if any(tok in c.lower() for tok in priority_tokens) else 1, cols.index(c)),
        )
        return ranked[:limit]

    def execute_analysis_plan(self, batch_id: str, plan: dict[str, Any]) -> dict[str, Any]:
        """Execute a bounded plan through fixed query templates, never model SQL."""
        batch_id = validate_batch_id(batch_id)
        # Gold contains only validated records; retain the template's status predicate.
        gold_source = GOLD_VALID_ROWS
        context = self.get_simple_dataset_context(batch_id)
        if not isinstance(plan, dict):
            raise UnsupportedAnalysis("The requested analysis plan is invalid.")
        operation = plan.get("operation")
        allowed = {"summary", "row_count", "schema", "quality", "distinct", "aggregate",
                   "group_by", "top_n", "top_n_per_group", "compare_to_group_avg",
                   "extrema_records", "above_global_avg", "filter",
                   "date_trend", "correlation", "outliers", "range_bands", "records",
                   "multi_step", "insights"}
        if operation not in allowed:
            raise UnsupportedAnalysis("That analysis operation is not supported.")
        if operation not in {"multi_step", "insights"} and plan.get("steps"):
            raise UnsupportedAnalysis("A single analysis cannot contain additional steps.")
        if plan.get("chart_type", "auto") not in {"auto", "bar", "line", "pie", "table"}:
            raise UnsupportedAnalysis("The requested chart type is not supported.")
        if plan.get("sort_direction", "desc") not in {"asc", "desc"}:
            raise UnsupportedAnalysis("Sort direction must be ascending or descending.")
        requested_limit = plan.get("limit")
        include_ties = plan.get("include_ties", False)
        if include_ties and not (
            (operation == "date_trend" and plan.get("sort_by") == "metric_1"
             and plan.get("sort_direction") == "desc" and requested_limit is None)
            or (operation == "top_n" and requested_limit == 1
                and re.fullmatch(r"metric_[1-9][0-9]*", str(plan.get("sort_by") or "")))
            or (operation == "extrema_records")
        ):
            raise UnsupportedAnalysis("Tied results require a single ranked metric or date trend.")
        if requested_limit is not None and (
            not isinstance(requested_limit, int) or isinstance(requested_limit, bool)
            or not 1 <= requested_limit <= 100
        ):
            raise UnsupportedAnalysis("A result limit must be between 1 and 100.")
        if operation == "summary":
            return self.get_dataset_summary(batch_id)
        if operation == "row_count":
            return self.get_total_rows(batch_id)
        if operation == "schema":
            return self.get_column_data_types(batch_id)
        if operation == "quality":
            return self.get_dataset_quality_report(batch_id)
        if operation in {"multi_step", "insights"}:
            steps = plan.get("steps") or []
            if operation == "insights" and not steps:
                steps = self._automatic_insight_steps(context)
            max_steps = 8 if operation == "insights" else 4
            if not 1 <= len(steps) <= max_steps:
                raise UnsupportedAnalysis(f"A {operation} analysis must contain between one and {max_steps} steps.")
            results = []
            for index, step in enumerate(steps, start=1):
                if not isinstance(step, dict) or step.get("operation") in {"multi_step", "insights", "clarify", "unrelated"}:
                    raise UnsupportedAnalysis("Each analysis step must be one supported single operation.")
                step_result = self.execute_analysis_plan(batch_id, step)
                results.append({"label": step.get("label") or f"Analysis {index}", "plan": step, "result": step_result})
            return {"batch_id": batch_id, "operation": operation, "steps": results, "chart_type": None,
                    "source": FACT}
        if operation == "filter" and not (plan.get("metrics") or []):
            operation = "records"
        # Expand Snowflake date parsing consistently across common numeric & month-name formats.
        _sf_date_sql = (
            "COALESCE("
            "TRY_TO_DATE(GET(C.CLEAN_DATA, %s)::STRING), "
            "TRY_TO_DATE(GET(C.CLEAN_DATA, %s)::STRING,'MM/DD/YYYY'), "
            "TRY_TO_DATE(GET(C.CLEAN_DATA, %s)::STRING,'DD/MM/YYYY'), "
            "TRY_TO_DATE(GET(C.CLEAN_DATA, %s)::STRING,'YYYY/MM/DD'), "
            "TRY_TO_DATE(GET(C.CLEAN_DATA, %s)::STRING,'DD-MM-YYYY'), "
            "TRY_TO_DATE(GET(C.CLEAN_DATA, %s)::STRING,'MM-DD-YYYY'), "
            "TRY_TO_DATE(GET(C.CLEAN_DATA, %s)::STRING,'DD Mon YYYY')"
            ")"
        )
        _sf_date_param_count = 7
        where_parts, where_params = self._build_filter_where(
            batch_id,
            plan.get("filters") or [],
            plan.get("filter_logic", "and"),
            context,
            _sf_date_sql,
            _sf_date_param_count,
        )
        if operation == "extrema_records":
            sort_by = plan.get("sort_by") or ((plan.get("columns") or [None])[-1])
            if not sort_by:
                raise ColumnUnavailable("Name the numeric column to find highest or lowest records.")
            sort_col, sort_types = self._plan_column(sort_by, context)
            self._require_numeric_values(batch_id, sort_col, sort_types)
            direction = "ASC" if plan.get("sort_direction") == "asc" else "DESC"
            raw_cols = plan.get("columns") or []
            selected_cols = []
            for col in [*raw_cols, sort_col]:
                resolved, _ = self._plan_column(col, context)
                if resolved not in selected_cols:
                    selected_cols.append(resolved)
            num_expr = self._numeric_sql_expr("GET(C.CLEAN_DATA, %s)::STRING", sort_col, sort_types)
            select_items = [f"GET(C.CLEAN_DATA, %s)::STRING AS FIELD_{i + 1}" for i in range(len(selected_cols))]
            sql = (
                f"WITH RANKED AS ("
                f"SELECT {', '.join(select_items)}, {num_expr} AS SORT_VALUE, "
                f"RANK() OVER (ORDER BY {num_expr} {direction} NULLS LAST) AS EXTREMA_RANK "
                f"FROM {gold_source} C WHERE {' AND '.join(where_parts)} AND {num_expr} IS NOT NULL) "
                f"SELECT {', '.join(f'FIELD_{i + 1}' for i in range(len(selected_cols)))} "
                f"FROM RANKED WHERE EXTREMA_RANK = 1 LIMIT %s"
            )
            params = [*selected_cols, sort_col, sort_col, *where_params, sort_col, 100]
            rows = self._analysis_rows(sql, tuple(params))
            output_rows = [dict(zip(selected_cols, row)) for row in rows]
            return {
                "batch_id": batch_id, "operation": operation,
                "columns": selected_cols, "rows": output_rows,
                "sort_by": sort_col, "sort_direction": "asc" if direction == "ASC" else "desc",
                "include_ties": True, "chart_type": None,
                "source": FACT, "population": "valid Gold records",
                "query_template": sql, "query_parameter_count": len(params),
            }
        if operation == "above_global_avg":
            target_col = plan.get("sort_by") or ((plan.get("columns") or [None])[-1])
            if not target_col:
                raise ColumnUnavailable("Name the numeric column to compare against the company-wide average.")
            metric_col, metric_types = self._plan_column(target_col, context)
            self._require_numeric_values(batch_id, metric_col, metric_types)
            raw_cols = plan.get("columns") or []
            selected_cols = []
            for col in [*raw_cols, metric_col]:
                resolved, _ = self._plan_column(col, context)
                if resolved not in selected_cols:
                    selected_cols.append(resolved)
            num_expr = self._numeric_sql_expr("GET(C.CLEAN_DATA, %s)::STRING", metric_col, metric_types)
            select_items = [f"GET(C.CLEAN_DATA, %s)::STRING AS FIELD_{i + 1}" for i in range(len(selected_cols))]
            row_limit = max(1, min(int(requested_limit or 100), 100))
            sql = (
                f"WITH BASE AS ("
                f"SELECT {', '.join(select_items)}, {num_expr} AS METRIC_VALUE "
                f"FROM {gold_source} C WHERE {' AND '.join(where_parts)} AND {num_expr} IS NOT NULL), "
                f"STATS AS (SELECT AVG(METRIC_VALUE) AS GLOBAL_AVG FROM BASE) "
                f"SELECT {', '.join(f'B.FIELD_{i + 1}' for i in range(len(selected_cols)))}, "
                f"ROUND(S.GLOBAL_AVG, 2) AS COMPANY_AVG, "
                f"ROUND(B.METRIC_VALUE - S.GLOBAL_AVG, 2) AS DIFF_FROM_AVG "
                f"FROM BASE B CROSS JOIN STATS S "
                f"WHERE B.METRIC_VALUE > S.GLOBAL_AVG "
                f"ORDER BY B.METRIC_VALUE DESC LIMIT %s"
            )
            params = [*selected_cols, metric_col, *where_params, metric_col, row_limit]
            rows = self._analysis_rows(sql, tuple(params))
            output_cols = [*selected_cols, f"company_avg_{metric_col}", "diff_from_avg"]
            output_rows = [dict(zip(output_cols, row)) for row in rows]
            return {
                "batch_id": batch_id, "operation": operation,
                "columns": output_cols, "rows": output_rows,
                "metric_column": metric_col, "limit": row_limit,
                "chart_type": None, "source": FACT, "population": "valid Gold records",
                "query_template": sql, "query_parameter_count": len(params),
            }
        if operation == "top_n_per_group":
            group_by = plan.get("group_by") or []
            if not 1 <= len(group_by) <= 2:
                raise ColumnUnavailable("Name one or two columns to partition top-N results by.")
            checked_groups = [self._plan_column(item, context) for item in group_by]
            group_names = [item[0] for item in checked_groups]
            sort_by = plan.get("sort_by")
            if not sort_by:
                raise ColumnUnavailable("Name the numeric metric column to rank within each group.")
            sort_col, sort_types = self._plan_column(sort_by, context)
            self._require_numeric_values(batch_id, sort_col, sort_types)
            per_group_limit = max(1, min(int(requested_limit or 3), 25))
            direction = "ASC" if plan.get("sort_direction") == "asc" else "DESC"
            raw_cols = plan.get("columns") or []
            selected_cols = []
            for col in [*group_names, *raw_cols, sort_col]:
                resolved, _ = self._plan_column(col, context)
                if resolved not in selected_cols:
                    selected_cols.append(resolved)
            num_expr = self._numeric_sql_expr("GET(C.CLEAN_DATA, %s)::STRING", sort_col, sort_types)
            select_items = [f"GET(C.CLEAN_DATA, %s)::STRING AS FIELD_{i + 1}" for i in range(len(selected_cols))]
            partition_items = [self._category_expression(col, checked_groups[i][1]) for i, col in enumerate(group_names)]
            order_group_positions = ", ".join(str(i + 1) for i in range(len(group_names)))
            sql = (
                f"SELECT {', '.join(select_items)}, "
                f"ROW_NUMBER() OVER (PARTITION BY {', '.join(partition_items)} ORDER BY {num_expr} {direction} NULLS LAST) AS GROUP_RANK "
                f"FROM {gold_source} C WHERE {' AND '.join(where_parts)} AND {num_expr} IS NOT NULL "
                f"QUALIFY GROUP_RANK <= %s "
                f"ORDER BY {order_group_positions}, GROUP_RANK"
            )
            params = [*selected_cols, *group_names, sort_col, *where_params, sort_col, per_group_limit]
            rows = self._analysis_rows(sql, tuple(params))
            output_cols = [*selected_cols, "group_rank"]
            output_rows = [dict(zip(output_cols, row)) for row in rows]
            return {
                "batch_id": batch_id, "operation": operation, "group_by": group_names,
                "columns": output_cols, "rows": output_rows, "limit": per_group_limit,
                "sort_by": sort_col, "sort_direction": plan.get("sort_direction", "desc"),
                "chart_type": None, "source": FACT, "population": "valid Gold records",
                "query_template": sql, "query_parameter_count": len(params),
            }
        if operation == "compare_to_group_avg":
            group_by = plan.get("group_by") or []
            if len(group_by) != 1:
                raise ColumnUnavailable("Name one grouping column to compare each record against its group average.")
            group_col, group_types = self._plan_column(group_by[0], context)
            target_cols = plan.get("columns") or []
            metric_col = plan.get("sort_by") or (
                (plan.get("metrics") or [{}])[0].get("column") if plan.get("metrics") else None
            ) or (target_cols[-1] if target_cols else None)
            if not metric_col:
                raise ColumnUnavailable("Name the numeric metric column to compare against the group average.")
            metric_col, metric_types = self._plan_column(metric_col, context)
            self._require_numeric_values(batch_id, metric_col, metric_types)
            id_cols = [col for col in target_cols if col != metric_col and col != group_col]
            identifier = self._identifier_column(context)
            id_col = self._plan_column(id_cols[0], context)[0] if id_cols else identifier
            num_expr = self._numeric_sql_expr("GET(C.CLEAN_DATA, %s)::STRING", metric_col, metric_types)
            group_expr = self._category_expression(group_col, group_types)
            row_limit = max(1, min(int(requested_limit or 100), 100))
            direction = "ASC" if plan.get("sort_direction") == "asc" else "DESC"
            id_select = "GET(C.CLEAN_DATA, %s)::STRING AS RECORD_ID, " if id_col else ""
            id_param = [id_col] if id_col else []
            sql = (
                f"WITH BASE AS (SELECT {id_select}{group_expr} AS GROUP_VALUE, {num_expr} AS METRIC_VALUE "
                f"FROM {gold_source} C WHERE {' AND '.join(where_parts)} AND {num_expr} IS NOT NULL) "
                f"SELECT {'RECORD_ID, ' if id_col else ''}GROUP_VALUE, METRIC_VALUE, "
                "ROUND(AVG(METRIC_VALUE) OVER (PARTITION BY GROUP_VALUE), 2) AS GROUP_AVG, "
                "ROUND(METRIC_VALUE - AVG(METRIC_VALUE) OVER (PARTITION BY GROUP_VALUE), 2) AS DIFF_FROM_GROUP_AVG, "
                "ROUND(100.0 * (METRIC_VALUE - AVG(METRIC_VALUE) OVER (PARTITION BY GROUP_VALUE)) "
                "/ NULLIF(AVG(METRIC_VALUE) OVER (PARTITION BY GROUP_VALUE), 0), 2) AS PCT_DIFF_FROM_GROUP_AVG "
                f"FROM BASE ORDER BY DIFF_FROM_GROUP_AVG {direction} NULLS LAST LIMIT %s"
            )
            params = [*id_param, group_col, metric_col, *where_params, metric_col, row_limit]
            rows = self._analysis_rows(sql, tuple(params))
            output_cols = (
                ([id_col] if id_col else [])
                + [group_col, metric_col, f"{group_col}_avg_{metric_col}", "diff_from_group_avg", "pct_diff_from_group_avg"]
            )
            output_rows = [dict(zip(output_cols, row)) for row in rows]
            return {
                "batch_id": batch_id, "operation": operation, "group_by": [group_col],
                "columns": output_cols, "rows": output_rows, "limit": row_limit,
                "chart_type": None, "source": FACT, "population": "valid Gold records",
                "query_template": sql, "query_parameter_count": len(params),
            }
        if operation == "range_bands":
            band_column = plan.get("columns") or []
            if len(band_column) != 1:
                raise ColumnUnavailable("Select one numeric column for range banding.")
            column, types = self._plan_column(band_column[0], context)
            self._require_numeric_values(batch_id, column, types)
            raw_bands = plan.get("bands") or []
            band_method = plan.get("band_method", "configured")
            if band_method == "quartile":
                if raw_bands:
                    raise UnsupportedAnalysis("Quartile banding derives its ranges from the selected batch; do not mix it with manual bands.")
                count_column = plan.get("count_column")
                if count_column:
                    count_column, _ = self._plan_column(count_column, context)
                    person_expression = f"NULLIF(TRIM(GET(C.CLEAN_DATA, %s)::STRING),'')"
                    person_parameter = [count_column]
                else:
                    person_expression = "NULL::VARCHAR"
                    person_parameter = []
                band_num = self._numeric_sql_expr("GET(C.CLEAN_DATA, %s)::STRING", column, types)
                quartile_where = "C.BATCH_ID=%s AND C.ROW_STATUS=%s"
                if len(where_parts) > 2:
                    quartile_where += " AND " + " AND ".join(where_parts[2:])
                sql = f"""
                    WITH SOURCE AS (
                      SELECT GET(C.CLEAN_DATA, %s)::STRING AS RAW_VALUE,
                             {band_num} AS NUMERIC_VALUE,
                             {person_expression} AS PERSON_ID
                      FROM {gold_source} C
                      WHERE {quartile_where}
                    ), NUMBERED AS (
                      SELECT NUMERIC_VALUE,PERSON_ID,
                             NTILE(4) OVER (ORDER BY NUMERIC_VALUE) AS QUARTILE
                      FROM SOURCE WHERE NUMERIC_VALUE IS NOT NULL
                    ), NUMERIC_BANDS AS (
                      SELECT 'Quartile '||QUARTILE::VARCHAR AS BAND,COUNT(*) AS RECORD_COUNT,
                             COUNT(DISTINCT PERSON_ID) AS EMPLOYEE_COUNT,
                             MIN(NUMERIC_VALUE) AS LOWER_OBSERVED,MAX(NUMERIC_VALUE) AS UPPER_OBSERVED,
                             QUARTILE AS BAND_ORDER
                      FROM NUMBERED GROUP BY QUARTILE
                    ), NONNUMERIC_BANDS AS (
                      SELECT CASE WHEN RAW_VALUE IS NULL OR TRIM(RAW_VALUE)='' THEN 'Missing values'
                                  ELSE 'Invalid numeric values' END AS BAND,
                             COUNT(*) AS RECORD_COUNT,COUNT(DISTINCT PERSON_ID) AS EMPLOYEE_COUNT,
                             NULL::FLOAT AS LOWER_OBSERVED,NULL::FLOAT AS UPPER_OBSERVED,
                             CASE WHEN RAW_VALUE IS NULL OR TRIM(RAW_VALUE)='' THEN 5 ELSE 6 END AS BAND_ORDER
                      FROM SOURCE WHERE NUMERIC_VALUE IS NULL
                      GROUP BY 1, 6
                    )
                    SELECT BAND,RECORD_COUNT,EMPLOYEE_COUNT,LOWER_OBSERVED,UPPER_OBSERVED,BAND_ORDER
                    FROM NUMERIC_BANDS UNION ALL
                    SELECT BAND,RECORD_COUNT,EMPLOYEE_COUNT,LOWER_OBSERVED,UPPER_OBSERVED,BAND_ORDER
                    FROM NONNUMERIC_BANDS ORDER BY BAND_ORDER
                """
                rows = self._analysis_rows(sql, tuple([column, column, *person_parameter, *where_params]))
                records = [{
                    "band": str(row[0]), "record_count": int(row[1] or 0),
                    **({"employee_count": int(row[2] or 0)} if count_column else {}),
                    "lower_observed": row[3], "upper_observed": row[4],
                } for row in rows]
                accounted = sum(item["record_count"] for item in records)
                output_columns = ["band"] + (["employee_count"] if count_column else []) + [
                    "record_count", "lower_observed", "upper_observed",
                ]
                return {"batch_id": batch_id, "operation": operation, "band_method": "quartile",
                        "analyzed_columns": [column], "count_column": count_column,
                        "columns": output_columns,
                        "rows": records, "total_accounted_rows": accounted,
                        "chart_type": "bar" if plan.get("chart_type", "auto") != "table" else None,
                        "source": FACT, "population": "valid Gold records",
                        "note": "Quartile labels are rank bins derived from this batch's observed values; reported bounds are observed minima and maxima. Missing and nonnumeric values are separate buckets."}
            if band_method != "configured":
                raise UnsupportedAnalysis("The requested range-banding method is not supported.")
            if not 1 <= len(raw_bands) <= 20:
                raise UnsupportedAnalysis("Range banding requires between one and twenty configured ranges.")
            bands = []
            labels = set()
            for raw in raw_bands:
                if not isinstance(raw, dict):
                    raise UnsupportedAnalysis("Each range must have a label and numeric lower/upper bounds.")
                label = raw.get("label")
                lower, upper = raw.get("lower"), raw.get("upper")
                if not isinstance(label, str) or not label.strip() or len(label) > 80:
                    raise UnsupportedAnalysis("Each range needs a unique label of at most 80 characters.")
                if label.casefold() in labels:
                    raise UnsupportedAnalysis("Range labels must be unique.")
                labels.add(label.casefold())
                if ((lower is not None and (isinstance(lower, bool) or not isinstance(lower, (int, float))))
                        or (upper is not None and (isinstance(upper, bool) or not isinstance(upper, (int, float))))):
                    raise UnsupportedAnalysis("Range bounds must be numeric or null for an open end.")
                if ((lower is not None and not math.isfinite(lower))
                        or (upper is not None and not math.isfinite(upper))):
                    raise UnsupportedAnalysis("Range bounds must be finite numbers.")
                if lower is not None and upper is not None and lower >= upper:
                    raise UnsupportedAnalysis("Each range must have a lower bound smaller than its upper bound.")
                bands.append({"label": label.strip(), "lower": lower, "upper": upper})
            bands.sort(key=lambda item: float("-inf") if item["lower"] is None else float(item["lower"]))
            for previous, current in zip(bands, bands[1:]):
                if previous["upper"] is None or current["lower"] is None or previous["upper"] > current["lower"]:
                    raise UnsupportedAnalysis("Configured ranges overlap; use adjacent non-overlapping half-open ranges.")
            if any(band["lower"] is None and band["upper"] is None for band in bands) and len(bands) > 1:
                raise UnsupportedAnalysis("An unbounded range cannot overlap another configured range.")

            number = self._numeric_sql_expr("GET(C.CLEAN_DATA, %s)::STRING", column, types)
            case_parts = ["CASE WHEN GET(C.CLEAN_DATA, %s) IS NULL THEN %s",
                          f"WHEN {number} IS NULL THEN %s"]
            params = [column, "Missing values", column, "Invalid numeric values"]
            for band in bands:
                comparisons = []
                if band["lower"] is not None:
                    comparisons.append(f"{number} >= %s")
                    params.extend([column, band["lower"]])
                if band["upper"] is not None:
                    comparisons.append(f"{number} < %s")
                    params.extend([column, band["upper"]])
                if not comparisons:
                    comparisons.append("TRUE")
                if comparisons:
                    case_parts.append("WHEN " + " AND ".join(comparisons) + " THEN %s")
                    params.append(band["label"])
            case_parts.append("ELSE %s END")
            params.extend(["Outside configured ranges", *where_params])
            sql = ("SELECT " + " ".join(case_parts) + " AS VALUE_BAND, COUNT(*) AS RECORD_COUNT "
                   f"FROM {gold_source} C WHERE {' AND '.join(where_parts)} GROUP BY 1")
            rows = self._analysis_rows(sql, tuple(params))
            order = {band["label"]: index for index, band in enumerate(bands)}
            order.update({"Missing values": len(order), "Invalid numeric values": len(order) + 1,
                          "Outside configured ranges": len(order) + 2})
            records = [{"band": str(row[0]), "record_count": int(row[1] or 0)} for row in rows]
            records.sort(key=lambda row: order.get(row["band"], len(order) + 3))
            accounted = sum(row["record_count"] for row in records)
            chart_choice = plan.get("chart_type", "auto")
            chart_type = None if chart_choice == "table" else ("bar" if chart_choice == "auto" else chart_choice)
            return {"batch_id": batch_id, "operation": operation, "analyzed_columns": [column],
                    "columns": ["band", "record_count"], "rows": records,
                    "total_accounted_rows": accounted, "null_bucket": "Missing values",
                    "invalid_bucket": "Invalid numeric values", "chart_type": chart_type,
                    "source": FACT, "population": "valid Gold records"}
        if operation == "outliers":
            columns = plan.get("columns") or []
            if len(columns) != 1:
                raise ColumnUnavailable("Name the numeric column to check for unusual values.")
            column, types = self._plan_column(columns[0], context)
            self._require_numeric_values(batch_id, column, types)
            outlier_num = self._numeric_sql_expr("GET(C.CLEAN_DATA, %s)::STRING", column, types)
            rows = self._analysis_rows(
                f"SELECT COUNT_IF(V.VALUE < B.Q1 - 1.5 * (B.Q3 - B.Q1) OR V.VALUE > B.Q3 + 1.5 * (B.Q3 - B.Q1)), B.Q1, B.Q3, B.Q1 - 1.5 * (B.Q3 - B.Q1), B.Q3 + 1.5 * (B.Q3 - B.Q1) FROM (SELECT {outlier_num} AS VALUE FROM {gold_source} C WHERE {' AND '.join(where_parts)}) V CROSS JOIN (SELECT PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY {outlier_num}) AS Q1, PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY {outlier_num}) AS Q3 FROM {gold_source} C WHERE {' AND '.join(where_parts)} AND {outlier_num} IS NOT NULL) B GROUP BY B.Q1, B.Q3",
                (column, *where_params, column, column, *where_params, column),
            )
            row = rows[0] if rows else (0, None, None, None, None)
            return {"batch_id": batch_id, "operation": operation,
                    "columns": ["column", "outlier_count", "q1", "q3", "lower_bound", "upper_bound"],
                    "rows": [{"column": column, "outlier_count": int(row[0] or 0), "q1": row[1], "q3": row[2],
                              "lower_bound": row[3], "upper_bound": row[4]}],
                    "source": FACT, "chart_type": None}

        columns = plan.get("columns") or []
        group_by = plan.get("group_by") or []
        if operation == "distinct":
            if len(columns) != 1:
                raise ColumnUnavailable("Name one column from this upload to list its distinct values.")
            column, col_types = self._plan_column(columns[0], context)
            limit_val = min(100, self.config.max_result_rows)
            if plan.get("filters"):
                cat_expr = self._category_expression(column, col_types)
                distinct_sql = (
                    f"SELECT {cat_expr} AS VALUE, COUNT(*) AS RECORDS "
                    f"FROM {gold_source} C WHERE {' AND '.join(where_parts)} "
                    "GROUP BY 1 ORDER BY 2 DESC, 1 ASC LIMIT %s"
                )
                distinct_rows = self._analysis_rows(distinct_sql, tuple([column, *where_params, limit_val]))
                rows = [{"value": r[0], "records": int(r[1])} for r in distinct_rows]
                result = {"batch_id": batch_id, "column": column, "values": rows, "limit": limit_val, "source": FACT}
            else:
                result = self.get_unique_values(batch_id, column, limit_val)
                rows = result.get("values", [])
            chart_choice = plan.get("chart_type", "auto")
            chart = "pie" if chart_choice == "pie" else (None if chart_choice == "table" else "bar")
            return {**result, "columns": ["value", "records"], "rows": rows, "chart_type": chart,
                    "batch_id": batch_id}
        if operation == "correlation":
            if len(columns) != 2:
                raise ColumnUnavailable("Name two numeric columns from this upload to calculate a correlation.")
            checked = [self._plan_column(item, context) for item in columns]
            for name, types in checked:
                self._require_numeric_values(batch_id, name, types)
            left, right = (item[0] for item in checked)
            left_num = self._numeric_sql_expr("GET(C.CLEAN_DATA, %s)::STRING", left, checked[0][1])
            right_num = self._numeric_sql_expr("GET(C.CLEAN_DATA, %s)::STRING", right, checked[1][1])
            rows = self._analysis_rows(
                f"SELECT COUNT_IF({left_num} IS NOT NULL AND {right_num} IS NOT NULL), CORR({left_num},{right_num}) FROM {gold_source} C WHERE {' AND '.join(where_parts)}",
                (left, right, left, right, *where_params),
            )
            row = rows[0] if rows else (0, None)
            return {"batch_id": batch_id, "operation": operation,
                    "analyzed_columns": [left, right],
                    "columns": ["column_1", "column_2", "paired_records", "correlation"],
                    "rows": [{"column_1": left, "column_2": right, "paired_records": int(row[0] or 0), "correlation": row[1]}],
                    "source": FACT, "chart_type": None}

        allowed_functions = {"count": "COUNT", "count_distinct": "COUNT_DISTINCT", "sum": "SUM",
                             "avg": "AVG", "min": "MIN", "max": "MAX", "median": "MEDIAN", "stddev": "STDDEV"}
        raw_metrics = plan.get("metrics") or []
        metrics = []
        numeric_types = {"INTEGER", "DECIMAL", "DOUBLE", "FLOAT", "NUMBER", "FIXED", "REAL"}
        if len(raw_metrics) > 4:
            raise UnsupportedAnalysis("At most four aggregation metrics can be requested at once.")
        used_aliases: set[str] = set()
        percentage_scopes = {}
        for index, raw in enumerate(raw_metrics, start=1):
            if not isinstance(raw, dict) or raw.get("function") not in {*allowed_functions, "percentage"}:
                raise UnsupportedAnalysis("One of the requested summary functions is not supported.")
            function = raw["function"]
            column = raw.get("column")
            condition = raw.get("condition")
            types: set[str] = set()
            if column:
                column, types = self._plan_column(column, context)
            elif function == "count_distinct" and condition is not None:
                raise UnsupportedAnalysis("A conditional distinct count requires a discovered identifier column.")
            elif function not in {"count", "percentage"}:
                raise ColumnUnavailable(f"The {function} calculation requires a column name from this upload.")
            if function in {"min", "max"} and self._is_date_like(column, types):
                pass
            elif function in {"sum", "avg", "min", "max", "median", "stddev"}:
                self._require_numeric_values(batch_id, column, types)
            if condition is not None and function not in {"count", "count_distinct"}:
                raise UnsupportedAnalysis("Only COUNT metrics can use a conditional row filter.")
            if function == "percentage":
                if column or condition or not raw.get("numerator") or not raw.get("denominator"):
                    raise UnsupportedAnalysis("A percentage requires numerator and denominator metric_N references.")
                for reference in (raw["numerator"], raw["denominator"]):
                    match = re.fullmatch(r"metric_([1-9][0-9]*)", str(reference))
                    if not match or int(match.group(1)) >= index:
                        raise UnsupportedAnalysis(
                            "A percentage must reference earlier metrics in this analysis."
                        )
                    referenced = int(match.group(1)) - 1
                    if raw_metrics[referenced].get("function") == "percentage":
                        raise UnsupportedAnalysis("Percentages can reference only base aggregation metrics.")
                scope = raw.get("denominator_scope", "group")
                if scope not in {"group", "selected_batch"}:
                    raise UnsupportedAnalysis("A percentage denominator must use the current group or selected batch.")
                percentage_scopes[index] = scope
            elif raw.get("numerator") or raw.get("denominator"):
                raise UnsupportedAnalysis("Numerator and denominator are only valid for a percentage metric.")
            alias = raw.get("alias")
            if alias is not None:
                if not isinstance(alias, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", alias):
                    raise UnsupportedAnalysis("A metric output label is invalid.")
                if alias in used_aliases:
                    raise UnsupportedAnalysis("Metric output labels must be unique.")
                used_aliases.add(alias)
            metrics.append((
                function, column, condition, raw.get("numerator"), raw.get("denominator"), alias,
            ))
        if not metrics and operation in {"aggregate", "group_by", "top_n", "filter", "date_trend"}:
            raise UnsupportedAnalysis(
                "The analysis plan does not specify a metric. It cannot be replaced with a record count."
            )

        if operation in {"group_by", "top_n"} and not group_by:
            group_by = columns[:1]
        if operation in {"group_by", "top_n"} and not group_by:
            raise ColumnUnavailable("Name a selected-upload column to group the result by.")
        if operation == "date_trend":
            date_column = (columns or group_by or [None])[0]
            if not date_column:
                raise ColumnUnavailable("Name the date column to analyze its trend.")
            group_by = [date_column]
        if len(group_by) > 2:
            raise UnsupportedAnalysis("Group analysis supports up to two columns at a time.")
        checked_groups = [self._plan_column(item, context) for item in group_by]
        group_names = [item[0] for item in checked_groups]

        select_parts = []
        params: list[Any] = []
        group_param_counts = []
        for index, column in enumerate(group_names):
            if operation == "date_trend":
                granularity = plan.get("date_granularity", "month")
                date_parts = {"day": "DAY", "week": "WEEK", "month": "MONTH", "quarter": "QUARTER", "year": "YEAR"}
                if granularity not in date_parts:
                    granularity = "month"
                select_parts.append(
                    f"DATE_TRUNC('{date_parts[granularity]}', {_sf_date_sql}) AS GROUP_{index + 1}"
                )
                params.extend([column] * _sf_date_param_count)
                group_param_counts.append(_sf_date_param_count)
            else:
                select_parts.append(
                    f"{self._category_expression(column, checked_groups[index][1])} AS GROUP_{index + 1}"
                )
                params.append(column)
                group_param_counts.append(1)

        def condition_expression(condition: dict[str, Any]) -> tuple[str, list[Any]]:
            if not isinstance(condition, dict):
                raise UnsupportedAnalysis("A conditional count filter is invalid.")
            condition_column, condition_types = self._plan_column(condition.get("column"), context)
            operator = condition.get("operator")
            value = condition.get("value")
            if operator in {"is_null", "not_null"}:
                clause = (
                    f"NULLIF(TRIM(GET(C.CLEAN_DATA, %s)::STRING),'') "
                    f"IS {'NOT ' if operator == 'not_null' else ''}NULL"
                )
                return clause, [condition_column]
            condition_ops = {
                "eq": "=", "ne": "<>", "gt": ">", "gte": ">=", "lt": "<", "lte": "<=",
                "date_gt": ">", "date_gte": ">=", "date_lt": "<", "date_lte": "<=",
                "contains": "ILIKE",
            }
            if operator not in condition_ops or value is None:
                raise UnsupportedAnalysis("A conditional count needs a supported comparison and value.")
            if operator in {"date_gt", "date_gte", "date_lt", "date_lte"}:
                if not self._is_date_like(condition_column, condition_types):
                    raise UnsupportedAnalysis(f"Column '{condition_column}' is not a discovered date/time field.")
                clause = f"{_sf_date_sql} {condition_ops[operator]} %s"
                return clause, [*([condition_column] * _sf_date_param_count), str(value)]
            if operator in {"gt", "gte", "lt", "lte"}:
                self._require_numeric_values(batch_id, condition_column, condition_types)
                left = self._numeric_sql_expr("GET(C.CLEAN_DATA, %s)::STRING", condition_column, condition_types)
                bound_value = str(value)
            elif "BOOLEAN" in condition_types:
                if operator not in {"eq", "ne"}:
                    raise UnsupportedAnalysis("Boolean filters support only equality or null checks.")
                left = "TRY_TO_BOOLEAN(GET(C.CLEAN_DATA, %s)::STRING)"
                bound_value = _boolean_filter_value(value)
            elif self._is_categorical_text(condition_column, condition_types):
                left = "LOWER(TRIM(GET(C.CLEAN_DATA, %s)::STRING))"
                normalized_value = str(value).strip().lower()
                bound_value = f"%{normalized_value}%" if operator == "contains" else normalized_value
            else:
                left = "GET(C.CLEAN_DATA, %s)::STRING"
                bound_value = f"%{value}%" if operator == "contains" else str(value)
            clause = f"{left} {condition_ops[operator]} %s"
            return clause, [condition_column, bound_value]

        percentage_metrics = []
        metric_sql = {}
        metric_parameters = {}
        for index, (function, column, condition, numerator, denominator, _alias) in enumerate(metrics, start=1):
            if function == "percentage":
                numerator_index = int(str(numerator).split("_", 1)[1])
                denominator_index = int(str(denominator).split("_", 1)[1])
                percentage_metrics.append((index, numerator_index, denominator_index))
                continue
            parameter_start = len(params)
            if function in {"count", "count_distinct"} and condition:
                clause, condition_params = condition_expression(condition)
                if column:
                    metric_value = self._variant_value(column)
                    if function == "count_distinct":
                        _, metric_types = self._plan_column(column, context)
                        if self._is_categorical_text(column, metric_types):
                            metric_value = f"NULLIF(LOWER(TRIM({metric_value})), '')"
                        expression = f"COALESCE(COUNT(DISTINCT IFF(({clause}), {metric_value}, NULL)), 0)"
                    else:
                        expression = f"COALESCE(COUNT_IF(({clause}) AND {metric_value} IS NOT NULL), 0)"
                    # Snowflake parameter order follows placeholders in the
                    # conditional expression: condition values, then metric key.
                    params.extend(condition_params)
                    params.append(column)
                elif function == "count":
                    expression = f"COALESCE(COUNT_IF({clause}), 0)"
                    params.extend(condition_params)
                else:
                    raise UnsupportedAnalysis("A conditional distinct count requires a discovered identifier column.")
            elif function == "count" and not column:
                expression = "COUNT(*)"
            else:
                _, metric_types = self._plan_column(column, context)
                expression = self._variant_value(column)
                params.append(column)
                if function == "count":
                    if self._is_categorical_text(column, metric_types):
                        expression = f"COUNT(NULLIF(TRIM({expression}),''))"
                    else:
                        expression = f"COUNT({expression})"
                elif function == "count_distinct":
                    if self._is_categorical_text(column, metric_types):
                        expression = f"COUNT(DISTINCT NULLIF(LOWER(TRIM({expression})),''))"
                    else:
                        expression = f"COUNT(DISTINCT {expression})"
                elif function in {"min", "max"} and self._is_date_like(column, metric_types):
                    params.extend([column] * (_sf_date_param_count - 1))
                    expression = f"{allowed_functions[function]}({_sf_date_sql})"
                else:
                    expression = f"{allowed_functions[function]}({self._numeric_sql_expr(expression, column, metric_types)})"
            select_parts.append(f"{expression} AS METRIC_{index}")
            metric_sql[index] = expression
            metric_parameters[index] = params[parameter_start:]

        if operation == "records":
            target_columns = columns or self._default_record_columns(context)
            record_columns = [self._plan_column(value, context)[0] for value in target_columns]
            if not record_columns:
                raise ColumnUnavailable("Name the fields you want returned from the selected upload.")
            sort_by = plan.get("sort_by")
            selected = [f"GET(C.CLEAN_DATA, %s)::STRING AS FIELD_{index + 1}" for index, _column in enumerate(record_columns)]
            record_params: list[Any] = list(record_columns) + where_params
            requested_record_limit = plan.get("limit")
            if requested_record_limit is not None and (
                not isinstance(requested_record_limit, int) or isinstance(requested_record_limit, bool)
                or not 1 <= requested_record_limit <= 100
            ):
                raise UnsupportedAnalysis("An explicit record limit must be between 1 and 100.")
            record_sql = f"SELECT {', '.join(selected)} FROM {gold_source} C WHERE {' AND '.join(where_parts)}"
            if sort_by:
                sort_column, sort_types = self._plan_column(sort_by, context)
                sort_kind = plan.get("sort_kind", "auto")
                numeric_types = {"INTEGER", "DECIMAL", "DOUBLE", "FLOAT", "NUMBER", "FIXED", "REAL"}
                if sort_kind == "auto":
                    if sort_types.intersection(numeric_types):
                        sort_kind = "numeric"
                    elif self._is_date_like(sort_column, sort_types):
                        sort_kind = "date"
                    else:
                        sort_kind = "text"
                if sort_kind == "numeric":
                    self._require_numeric_values(batch_id, sort_column, sort_types)
                sort_expressions = {
                    "numeric": (self._numeric_sql_expr("GET(C.CLEAN_DATA, %s)::STRING", sort_column, sort_types), 1),
                    "text": ("GET(C.CLEAN_DATA, %s)::STRING", 1),
                    "date": (_sf_date_sql, _sf_date_param_count),
                }
                if sort_kind not in sort_expressions:
                    raise UnsupportedAnalysis("That record sort type is not supported.")
                sort_expression, sort_key_count = sort_expressions[sort_kind]
                direction = "ASC" if plan.get("sort_direction") == "asc" else "DESC"
                record_sql += f" ORDER BY {sort_expression} {direction} NULLS LAST"
                record_params.extend([sort_column] * sort_key_count)
            if requested_record_limit is not None:
                record_sql += " LIMIT %s"
                record_params.append(requested_record_limit)
            record_rows = self._analysis_rows(record_sql, tuple(record_params))
            output_rows = [dict(zip(record_columns, row)) for row in record_rows]
            return {"batch_id": batch_id, "operation": operation, "columns": record_columns,
                    "rows": output_rows, "limit": requested_record_limit, "population": "valid Gold records",
                    "source": FACT, "chart_type": None,
                    "query_template": record_sql, "query_parameter_count": len(record_params)}

        sql = f"SELECT {', '.join(select_parts)} FROM {gold_source} C WHERE {' AND '.join(where_parts)}"
        if group_names:
            sql += " GROUP BY " + ", ".join(str(index + 1) for index in range(len(group_names)))
        having_clauses_raw = plan.get("having") or []
        having_params: list[Any] = []
        if having_clauses_raw:
            if not group_names:
                raise UnsupportedAnalysis("HAVING filters require a GROUP BY column.")
            if len(having_clauses_raw) > 3:
                raise UnsupportedAnalysis("At most three HAVING conditions can be applied at once.")
            having_ops = {"eq": "=", "ne": "<>", "gt": ">", "gte": ">=", "lt": "<", "lte": "<="}
            having_sql_parts = []
            for h_item in having_clauses_raw:
                if not isinstance(h_item, dict):
                    raise UnsupportedAnalysis("A HAVING condition is invalid.")
                h_metric = str(h_item.get("metric") or "")
                h_op = h_item.get("operator")
                h_val = h_item.get("value")
                h_match = re.fullmatch(r"metric_([1-9][0-9]*)", h_metric)
                if not h_match or h_op not in having_ops or isinstance(h_val, bool) or not isinstance(h_val, (int, float)):
                    raise UnsupportedAnalysis("A HAVING condition must reference metric_N with a numeric comparison.")
                h_idx = int(h_match.group(1))
                if h_idx not in metric_sql:
                    raise UnsupportedAnalysis("HAVING condition references a metric not in this query.")
                having_sql_parts.append(f"({metric_sql[h_idx]}) {having_ops[h_op]} %s")
                having_params.extend(metric_parameters[h_idx])
                having_params.append(float(h_val))
            sql += " HAVING " + " AND ".join(having_sql_parts)
        if percentage_metrics:
            # Calculate selected-batch denominators over the actual filtered
            # population. Summing group counts can double-count distinct people.
            batch_denominators = {}
            for index, _numerator, denominator in percentage_metrics:
                if percentage_scopes.get(index) == "selected_batch" and denominator not in batch_denominators:
                    denominator_sql = (
                        f"SELECT {metric_sql[denominator]} FROM {gold_source} C "
                        f"WHERE {' AND '.join(where_parts)}"
                    )
                    denominator_rows = self._analysis_rows(
                        denominator_sql, tuple(metric_parameters[denominator] + where_params),
                    )
                    batch_denominators[denominator] = denominator_rows[0][0] if denominator_rows else None
            projection_params = []
            output_expressions = [
                f"BASE.GROUP_{index + 1}" for index in range(len(group_names))
            ]
            for index, (function, _column, _condition, numerator, denominator, _alias) in enumerate(metrics, start=1):
                if function == "percentage":
                    numerator_index = int(str(numerator).split("_", 1)[1])
                    denominator_index = int(str(denominator).split("_", 1)[1])
                    if percentage_scopes.get(index) == "selected_batch":
                        denominator_expression = "%s"
                        projection_params.append(batch_denominators[denominator_index])
                    else:
                        denominator_expression = f"BASE.METRIC_{denominator_index}"
                    expression = (f"100.0 * BASE.METRIC_{numerator_index} "
                                  f"/ NULLIF({denominator_expression}, 0)")
                else:
                    if index in batch_denominators:
                        expression = "%s"
                        projection_params.append(batch_denominators[index])
                    else:
                        expression = f"BASE.METRIC_{index}"
                output_expressions.append(f"{expression} AS METRIC_{index}")
            sql = f"SELECT {', '.join(output_expressions)} FROM ({sql}) BASE"
            params = projection_params + params
        sort_by = plan.get("sort_by")
        order_index = None
        if sort_by:
            normalized_sort = str(sort_by).lower()
            if normalized_sort in group_names:
                order_index = group_names.index(normalized_sort) + 1
            elif normalized_sort.startswith("metric_") and normalized_sort[7:].isdigit():
                candidate = int(normalized_sort[7:])
                if 1 <= candidate <= len(metrics):
                    order_index = len(group_names) + candidate
            else:
                for index, (_function, metric_column, _condition, _numerator, _denominator, _alias) in enumerate(metrics):
                    if metric_column == normalized_sort or (_alias and _alias.lower() == normalized_sort):
                        order_index = len(group_names) + index + 1
                        break
            if order_index is None:
                raise UnsupportedAnalysis("The requested sort field is not part of this analysis result.")
        elif operation == "top_n" and metrics:
            order_index = len(group_names) + 1
        if order_index:
            direction = "ASC" if plan.get("sort_direction") == "asc" else "DESC"
            sql += f" ORDER BY {order_index} {direction}"
            if group_names:
                sql += ", " + ", ".join(str(index + 1) for index in range(len(group_names)))
        limit = (
            min(requested_limit, 100, self.config.max_result_rows)
            if requested_limit is not None and not include_ties else None
        )
        params.extend(where_params)
        params.extend(having_params)
        if limit is not None:
            sql += " LIMIT %s"
            params.append(limit)
        result_rows = self._analysis_rows(sql, tuple(params))
        if include_ties and result_rows:
            # The query orders by the first metric. Keep every month tied at
            # the observed maximum instead of arbitrarily selecting one.
            metric_index = int(str(plan.get("sort_by", "metric_1")).split("_")[1]) - 1
            if metric_index >= len(metrics):
                raise UnsupportedAnalysis("The tied ranking metric is not part of the result.")
            value_index = len(group_names) + metric_index
            leading_value = result_rows[0][value_index]
            result_rows = [row for row in result_rows if row[value_index] == leading_value]
        metric_columns = [
            alias or (
                "percentage_metric_" + str(index)
                if function == "percentage" else f"{function}_{column or 'records'}"
            )
            for index, (function, column, _condition, _numerator, _denominator, alias) in enumerate(metrics, start=1)
        ]
        chart_choice = plan.get("chart_type", "auto")
        if chart_choice == "table":
            chart_type = None
        elif chart_choice == "pie":
            chart_type = "pie" if group_names and len(group_names) == 1 and len(metrics) == 1 else None
        elif chart_choice in {"bar", "line"}:
            chart_type = chart_choice if group_names else None
        else:
            chart_type = "line" if operation == "date_trend" else ("bar" if group_names else None)
        metric_order = list(range(len(metrics)))
        if chart_type and percentage_metrics:
            percentage_index = next(
                index for index, metric in enumerate(metrics) if metric[0] == "percentage"
            )
            metric_order = [percentage_index] + [
                index for index in metric_order if index != percentage_index
            ]
        output_columns = [f"group_{index + 1}" for index in range(len(group_names))]
        output_columns.extend(metric_columns[index] for index in metric_order)
        rows = []
        for result_row in result_rows:
            group_values = list(result_row[:len(group_names)])
            metric_values = list(result_row[len(group_names):])
            rows.append(dict(zip(output_columns, group_values + [metric_values[index] for index in metric_order])))
        note = None
        if not rows:
            if operation == "date_trend":
                note = f"No date values in '{group_names[0]}' could be parsed for this batch."
            elif operation == "records":
                note = "No matching employee or records were found for the selected filters in this upload."
            else:
                note = "No valid rows matched this analysis and its filters."
        column_labels = {f"group_{index + 1}": name for index, name in enumerate(group_names)}
        return {"batch_id": batch_id, "operation": operation, "group_by": group_names,
                "column_labels": column_labels,
                "columns": output_columns, "rows": rows, "chart_type": chart_type,
                "limit": limit, "source": FACT, "population": "valid Gold records", "note": note,
                "excluded_unknown_department_groups": 0,
                "query_template": sql, "query_parameter_count": len(params)}


def _call(method: str, batch_id: str, *args, tools: SnowflakeAnalystTools | None = None, **kwargs):
    return getattr(tools or SnowflakeAnalystTools(), method)(batch_id, *args, **kwargs)


def get_dataset_summary(batch_id, tools=None): return _call("get_dataset_summary", batch_id, tools=tools)
def get_total_rows(batch_id, tools=None): return _call("get_total_rows", batch_id, tools=tools)
def get_total_columns(batch_id, tools=None): return _call("get_total_columns", batch_id, tools=tools)
def get_missing_values(batch_id, tools=None): return _call("get_missing_values", batch_id, tools=tools)
def get_missing_values_by_column(batch_id, tools=None): return _call("get_missing_values_by_column", batch_id, tools=tools)
def get_invalid_values(batch_id, tools=None): return _call("get_invalid_values", batch_id, tools=tools)
def get_invalid_values_by_column(batch_id, tools=None): return _call("get_invalid_values_by_column", batch_id, tools=tools)
def get_duplicate_records(batch_id, tools=None): return _call("get_duplicate_records", batch_id, tools=tools)
def get_unique_values(batch_id, column, tools=None): return _call("get_unique_values", batch_id, column, tools=tools)
def get_column_data_types(batch_id, tools=None): return _call("get_column_data_types", batch_id, tools=tools)
def get_numeric_statistics(batch_id, column, tools=None): return _call("get_numeric_statistics", batch_id, column, tools=tools)
def get_categorical_summary(batch_id, column, tools=None): return _call("get_categorical_summary", batch_id, column, tools=tools)
def get_employee_count(batch_id, tools=None): return _call("get_employee_count", batch_id, tools=tools)
def get_employees_missing_department(batch_id, tools=None): return _call("get_employees_missing_department", batch_id, tools=tools)
def get_department_summary(batch_id, tools=None): return _call("get_department_summary", batch_id, tools=tools)
def get_location_summary(batch_id, tools=None): return _call("get_location_summary", batch_id, tools=tools)
def get_salary_statistics(batch_id, tools=None): return _call("get_salary_statistics", batch_id, tools=tools)
def get_attendance_summary(batch_id, tools=None): return _call("get_attendance_summary", batch_id, tools=tools)
def get_date_range(batch_id, tools=None): return _call("get_date_range", batch_id, tools=tools)
def get_dataset_quality_report(batch_id, tools=None): return _call("get_dataset_quality_report", batch_id, tools=tools)
