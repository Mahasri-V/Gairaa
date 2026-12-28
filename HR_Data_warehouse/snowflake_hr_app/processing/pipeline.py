"""Idempotent multi-format Bronze → Silver → Gold Snowflake pipeline."""

import json
import logging
import math
import os
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .connection import connect
from .files import iter_record_batches
from .transform import (
    CleaningRuleConfig, SALARY_FIELDS, _is_empty, _numeric_token, build_cleaning_summary, detect_dataset,
    infer_schema, infer_schema_from_samples, normalize_column, normalized_record_with_audit, record_hash, validate_record,
)

APP_ROOT = Path(__file__).resolve().parents[1]
DDL_ROOT = APP_ROOT / "sql"
UPLOAD_ROOT = Path(os.getenv("HR_SNOWFLAKE_UPLOAD_ROOT", APP_ROOT / "storage" / "uploads")).resolve()
SQL_FILES = (
    DDL_ROOT / "control" / "01_app_upload_batch.sql",
    DDL_ROOT / "bronze" / "01_app_upload_records.sql",
    DDL_ROOT / "silver" / "01_app_clean_records.sql",
    DDL_ROOT / "gold" / "01_app_dimensions_and_fact.sql",
)
logger = logging.getLogger(__name__)


def _json(value):
    def clean(item):
        if isinstance(item, dict):
            return {str(key): clean(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(val) for val in item]
        if isinstance(item, datetime):
            return item.isoformat()
        if isinstance(item, date):
            return item.isoformat()
        if isinstance(item, Decimal):
            return float(item) if item.is_finite() else None
        if isinstance(item, float) and not math.isfinite(item):
            return None
        if isinstance(item, (str, int, float, bool)) or item is None:
            return item
        return str(item)

    return json.dumps(clean(value), ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def ensure_objects(connection):
    with connection.cursor() as cursor:
        for path in SQL_FILES:
            for statement in path.read_text(encoding="utf-8").split(";"):
                statement = statement.strip()
                if statement:
                    cursor.execute(statement)


def _update_batch(connection, batch_id, **fields):
    allowed = {
        "STATUS", "DATASET_TYPE", "TOTAL_RECORDS", "BRONZE_RECORDS",
        "SILVER_VALID_RECORDS", "REJECTED_RECORDS", "DUPLICATE_RECORDS",
        "GOLD_RECORDS", "ERROR_DETAILS", "STARTED_AT", "COMPLETED_AT",
    }
    fields = {key.upper(): value for key, value in fields.items()}
    if not fields or not set(fields).issubset(allowed):
        raise ValueError("Invalid batch status update.")
    assignments = [f"{key} = %s" for key in fields]
    assignments.append("UPDATED_AT = CURRENT_TIMESTAMP()")
    values = list(fields.values()) + [batch_id]
    with connection.cursor() as cursor:
        cursor.execute(
            "UPDATE WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH SET "
            + ", ".join(assignments)
            + " WHERE BATCH_ID = %s",
            values,
        )
    connection.commit()


def _safe_failure_detail(exc: BaseException) -> str:
    return f"Pipeline processing failed ({type(exc).__name__}). Check restricted service logs."


class BatchAlreadySucceededError(ValueError):
    """Raised when attempting to reprocess a batch that already succeeded."""


def register_batch(batch_id, source_file, file_format):
    connection = connect()
    try:
        ensure_objects(connection)
        with connection.cursor() as cursor:
            cursor.execute(
                """INSERT INTO WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH
                   (BATCH_ID, SOURCE_FILE, FILE_FORMAT, STATUS)
                   VALUES (%s, %s, %s, 'VALIDATED')""",
                (batch_id, source_file, file_format.upper()),
            )
        connection.commit()
    finally:
        connection.close()


def _merge_raw(connection, batch_id, source_file, file_format, rows):
    if not rows:
        return 0
    selects, params = [], []
    for row_number, row, digest in rows:
        selects.append(
            "SELECT %s::VARCHAR AS BATCH_ID, %s::VARCHAR AS SOURCE_FILE, "
            "%s::VARCHAR AS FILE_FORMAT, %s::NUMBER AS SOURCE_ROW_NUMBER, "
            "%s::VARCHAR AS ROW_HASH, PARSE_JSON(%s) AS RAW_DATA"
        )
        params.extend((batch_id, source_file, file_format.upper(), row_number, digest, _json(row)))
    sql = f"""
        MERGE INTO WORKFORCE_HR_DW.BRONZE.APP_UPLOAD_RECORD T
        USING ({' UNION ALL '.join(selects)}) S
        ON T.BATCH_ID = S.BATCH_ID AND T.SOURCE_ROW_NUMBER = S.SOURCE_ROW_NUMBER
        WHEN NOT MATCHED THEN INSERT
          (BATCH_ID, SOURCE_FILE, FILE_FORMAT, SOURCE_ROW_NUMBER, ROW_HASH, RAW_DATA)
        VALUES (S.BATCH_ID, S.SOURCE_FILE, S.FILE_FORMAT, S.SOURCE_ROW_NUMBER, S.ROW_HASH, S.RAW_DATA)
    """
    with connection.cursor() as cursor:
        cursor.execute(sql, params)
    connection.commit()
    return len(rows)


def _merge_silver(connection, batch_id, source_file, file_format, dataset_type, rows):
    if not rows:
        return
    selects, params = [], []
    for row_number, digest, status, reasons, clean in rows:
        selects.append(
            "SELECT %s::VARCHAR AS BATCH_ID, %s::VARCHAR AS SOURCE_FILE, "
            "%s::VARCHAR AS FILE_FORMAT, %s::VARCHAR AS DATASET_TYPE, "
            "%s::NUMBER AS SOURCE_ROW_NUMBER, %s::VARCHAR AS ROW_HASH, "
            "%s::VARCHAR AS ROW_STATUS, PARSE_JSON(%s)::ARRAY AS REJECT_REASONS, "
            "PARSE_JSON(%s) AS CLEAN_DATA"
        )
        params.extend((batch_id, source_file, file_format.upper(), dataset_type,
                       row_number, digest, status, _json(reasons), _json(clean)))
    sql = f"""
        MERGE INTO WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD T
        USING ({' UNION ALL '.join(selects)}) S
        ON T.BATCH_ID = S.BATCH_ID AND T.SOURCE_ROW_NUMBER = S.SOURCE_ROW_NUMBER
        WHEN MATCHED THEN UPDATE SET ROW_HASH=S.ROW_HASH, ROW_STATUS=S.ROW_STATUS,
             REJECT_REASONS=S.REJECT_REASONS, CLEAN_DATA=S.CLEAN_DATA,
             TRANSFORMED_AT=CURRENT_TIMESTAMP()
        WHEN NOT MATCHED THEN INSERT
          (BATCH_ID, SOURCE_FILE, FILE_FORMAT, DATASET_TYPE, SOURCE_ROW_NUMBER,
           ROW_HASH, ROW_STATUS, REJECT_REASONS, CLEAN_DATA)
        VALUES (S.BATCH_ID, S.SOURCE_FILE, S.FILE_FORMAT, S.DATASET_TYPE,
           S.SOURCE_ROW_NUMBER, S.ROW_HASH, S.ROW_STATUS, S.REJECT_REASONS, S.CLEAN_DATA)
    """
    with connection.cursor() as cursor:
        cursor.execute(sql, params)
    connection.commit()


def _merge_transformation_audit(connection, batch_id, rows):
    """Persist additive, row/field-level evidence without changing Bronze."""
    if not rows:
        return
    selects, params = [], []
    for row_number, item in rows:
        selects.append(
            "SELECT %s::VARCHAR AS BATCH_ID,%s::NUMBER AS SOURCE_ROW_NUMBER,"
            "%s::VARCHAR AS COLUMN_NAME,PARSE_JSON(%s) AS ORIGINAL_VALUE,"
            "PARSE_JSON(%s) AS STANDARDIZED_VALUE,%s::VARCHAR AS TRANSFORMATION,"
            "%s::VARCHAR AS VALIDATION_STATUS,%s::VARCHAR AS REASON"
        )
        params.extend((batch_id, row_number, item["column_name"], _json(item["original_value"]),
                       _json(item["standardized_value"]), item["transformation"],
                       item["validation_status"], item.get("reason")))
    sql = f"""
        MERGE INTO WORKFORCE_HR_DW.SILVER.APP_TRANSFORMATION_AUDIT T
        USING ({' UNION ALL '.join(selects)}) S
        ON T.BATCH_ID=S.BATCH_ID AND T.SOURCE_ROW_NUMBER=S.SOURCE_ROW_NUMBER
           AND T.COLUMN_NAME=S.COLUMN_NAME AND T.TRANSFORMATION=S.TRANSFORMATION
        WHEN MATCHED THEN UPDATE SET ORIGINAL_VALUE=S.ORIGINAL_VALUE,
          STANDARDIZED_VALUE=S.STANDARDIZED_VALUE,VALIDATION_STATUS=S.VALIDATION_STATUS,
          REASON=S.REASON,RECORDED_AT=CURRENT_TIMESTAMP()
        WHEN NOT MATCHED THEN INSERT
          (BATCH_ID,SOURCE_ROW_NUMBER,COLUMN_NAME,ORIGINAL_VALUE,STANDARDIZED_VALUE,
           TRANSFORMATION,VALIDATION_STATUS,REASON)
        VALUES (S.BATCH_ID,S.SOURCE_ROW_NUMBER,S.COLUMN_NAME,S.ORIGINAL_VALUE,
           S.STANDARDIZED_VALUE,S.TRANSFORMATION,S.VALIDATION_STATUS,S.REASON)
    """
    with connection.cursor() as cursor:
        cursor.execute(sql, params)
    connection.commit()


def _duplicate_key(record, dataset_type, digest):
    """Use employee identity only at employee-roster grain.

    Attendance and leave files are event datasets: multiple events per person
    are valid. For those and generic datasets, only an exact normalized row
    repeat is a duplicate unless a future, reviewed business key is supplied.
    """
    if dataset_type == "employee":
        employee_number = next((record.get(name) for name in
                                ("employee_number", "employee_id", "employee_no")
                                if record.get(name) is not None), None)
        if employee_number is not None and str(employee_number).strip():
            return ("employee", str(employee_number).strip().casefold())
    return ("record", digest)


def _value(record, *names):
    for name in names:
        value = record.get(name)
        if value is not None:
            return value
    return None


def _decimal(value, column_name="salary"):
    if value is None:
        return None
    try:
        token = _numeric_token(value, column_name)
        number = Decimal(token)
        return number if number.is_finite() else None
    except InvalidOperation:
        return None


def _date(value):
    if value is None:
        return None
    if isinstance(value, (date, datetime)):
        return value.date() if isinstance(value, datetime) else value
    token = str(value).strip()
    for pattern in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%d-%m-%Y", "%m-%d-%Y"):
        try:
            return datetime.strptime(token[:10], pattern).date()
        except ValueError:
            continue
    if re.fullmatch(r"\d{4}-\d{2}", token):
        try:
            return datetime.strptime(token, "%Y-%m").date()
        except ValueError:
            return None
    return None


def _boolean(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    token = str(value).strip().lower()
    if token in {"yes", "y", "true", "1", "active", "present"}:
        return True
    if token in {"no", "n", "false", "0", "inactive", "absent"}:
        return False
    return None


def _gold_values(record, dataset_type):
    employee = _value(record, "employee_number", "employee_id", "employee_no")
    department = _value(record, "department", "department_name")
    job = _value(record, "job_role", "job_title", "role")
    gender = _value(record, "gender")
    attrition = _boolean(_value(record, "attrition", "attrition_flag"))
    attendance_date = _date(_value(record, "attendance_date", "work_date", "leave_date"))
    if dataset_type == "attendance" and attendance_date is None:
        attendance_date = _date(record.get("date"))
    snapshot_date = _date(_value(record, "snapshot_date"))
    if dataset_type == "employee" and snapshot_date is None:
        snapshot_date = _date(_value(record, "attendance_period"))
    event_date = attendance_date if dataset_type in {"attendance", "leave"} else snapshot_date
    attendance_value = None if dataset_type == "leave" else _value(record, "attendance_status")
    if attendance_value is None and dataset_type == "attendance":
        attendance_value = record.get("status")
    return {
        "employee": str(employee) if employee is not None else None,
        "department": str(department) if department is not None else None,
        "job": str(job) if job is not None else None,
        "gender": str(gender) if gender is not None else None,
        "event_date": event_date,
        "salary": _decimal(_value(record, "monthly_income", *SALARY_FIELDS), "salary"),
        "attrition": attrition,
        "attendance": str(attendance_value) if attendance_value is not None else None,
        "work_hours": _decimal(_value(record, "work_hours", "working_hours"), "work_hours"),
        "overtime_hours": _decimal(_value(record, "overtime_hours"), "overtime_hours"),
        "record": record,
        "dataset_type": dataset_type,
    }


def _merge_gold(connection, batch_id, source_file, file_format, dataset_type, rows):
    if not rows:
        return
    enriched = [(row_number, record, _gold_values(record, dataset_type)) for row_number, record in rows]
    departments = sorted({fields["department"] for _, _, fields in enriched if fields["department"]})
    jobs = sorted({(fields["job"], _decimal(_value(record, "job_level", "job_grade")))
                   for _, record, fields in enriched if fields["job"]}, key=lambda item: (item[0], str(item[1])))
    dates = sorted({fields["event_date"] for _, _, fields in enriched if fields["event_date"]})

    def merge_values(sql, rows):
        if not rows:
            return
        # Keep bind counts bounded for multi-row MERGE statements.
        for start in range(0, len(rows), 200):
            batch = rows[start : start + 200]
            query = sql(len(batch))
            values = [value for row in batch for value in row]
            with connection.cursor() as cursor:
                cursor.execute(query, values)
        connection.commit()

    def department_sql(count):
        source = " UNION ALL ".join("SELECT %s::VARCHAR V" for _ in range(count))
        return f"""MERGE INTO WORKFORCE_HR_DW.GOLD.APP_DIM_DEPARTMENT T USING ({source}) S
            ON T.DEPARTMENT_NAME=S.V WHEN NOT MATCHED THEN INSERT (DEPARTMENT_NAME) VALUES (S.V)"""

    merge_values(department_sql, [(name,) for name in departments])

    def job_sql(count):
        source = " UNION ALL ".join("SELECT %s::VARCHAR ROLE,%s::NUMBER LVL" for _ in range(count))
        return f"""MERGE INTO WORKFORCE_HR_DW.GOLD.APP_DIM_JOB T USING ({source}) S
            ON T.JOB_ROLE=S.ROLE AND COALESCE(T.JOB_LEVEL,-1)=COALESCE(S.LVL,-1)
            WHEN NOT MATCHED THEN INSERT (JOB_ROLE,JOB_LEVEL) VALUES (S.ROLE,S.LVL)"""

    merge_values(job_sql, jobs)

    def date_sql(count):
        source = " UNION ALL ".join("SELECT %s::DATE D" for _ in range(count))
        return f"""MERGE INTO WORKFORCE_HR_DW.GOLD.APP_DIM_DATE T USING ({source}) S
            ON T.FULL_DATE=S.D WHEN NOT MATCHED THEN INSERT
            (FULL_DATE,YEAR_NUMBER,MONTH_NUMBER,DAY_NUMBER) VALUES (S.D,YEAR(S.D),MONTH(S.D),DAY(S.D))"""

    merge_values(date_sql, [(value,) for value in dates])

    employee_rows = [(batch_id, fields["employee"], fields["department"], fields["job"],
                      fields["gender"], fields["attrition"], row_number)
                     for row_number, _, fields in enriched if fields["employee"]]

    def employee_sql(count):
        source = " UNION ALL ".join(
            "SELECT %s::VARCHAR B,%s::VARCHAR E,%s::VARCHAR D,%s::VARCHAR J,%s::VARCHAR G,%s::BOOLEAN A,%s::NUMBER R"
            for _ in range(count))
        return f"""MERGE INTO WORKFORCE_HR_DW.GOLD.APP_DIM_EMPLOYEE T USING ({source}) S
            ON T.BATCH_ID=S.B AND T.EMPLOYEE_NUMBER=S.E AND T.SOURCE_ROW_NUMBER=S.R
            WHEN MATCHED THEN UPDATE SET DEPARTMENT_NAME=S.D,JOB_ROLE=S.J,GENDER=S.G,ATTRITION_FLAG=S.A
            WHEN NOT MATCHED THEN INSERT
            (BATCH_ID,EMPLOYEE_NUMBER,DEPARTMENT_NAME,JOB_ROLE,GENDER,ATTRITION_FLAG,SOURCE_ROW_NUMBER)
            VALUES (S.B,S.E,S.D,S.J,S.G,S.A,S.R)"""

    merge_values(employee_sql, employee_rows)

    fact_rows = []
    for row_number, record, fields in enriched:
        fact_rows.append((batch_id, source_file, file_format.upper(), dataset_type, row_number,
                          fields["employee"], fields["department"], fields["job"], fields["gender"],
                          fields["event_date"], fields["salary"], fields["attrition"],
                          fields["attendance"], fields["work_hours"], fields["overtime_hours"], _json(record)))

    def fact_sql(count):
        source_row = "SELECT " + ", ".join((
            "%s::VARCHAR B", "%s::VARCHAR SOURCE_FILE", "%s::VARCHAR FILE_FORMAT",
            "%s::VARCHAR DATASET_TYPE", "%s::NUMBER SOURCE_ROW_NUMBER", "%s::VARCHAR EMPLOYEE_NUMBER",
            "%s::VARCHAR DEPARTMENT_NAME", "%s::VARCHAR JOB_ROLE", "%s::VARCHAR GENDER",
            "%s::DATE SNAPSHOT_DATE", "%s::NUMBER(18,2) MONTHLY_SALARY", "%s::BOOLEAN ATTRITION_FLAG",
            "%s::VARCHAR ATTENDANCE_STATUS", "%s::NUMBER(18,4) WORK_HOURS",
            "%s::NUMBER(18,4) OVERTIME_HOURS", "PARSE_JSON(%s) CLEAN_DATA"))
        source = " UNION ALL ".join(source_row for _ in range(count))
        return f"""MERGE INTO WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD T USING ({source}) S
            ON T.BATCH_ID=S.B AND T.SOURCE_ROW_NUMBER=S.SOURCE_ROW_NUMBER
            WHEN MATCHED THEN UPDATE SET SOURCE_FILE=S.SOURCE_FILE,FILE_FORMAT=S.FILE_FORMAT,
              DATASET_TYPE=S.DATASET_TYPE,EMPLOYEE_NUMBER=S.EMPLOYEE_NUMBER,
              DEPARTMENT_NAME=S.DEPARTMENT_NAME,JOB_ROLE=S.JOB_ROLE,GENDER=S.GENDER,
              SNAPSHOT_DATE=S.SNAPSHOT_DATE,MONTHLY_SALARY=S.MONTHLY_SALARY,
              ATTRITION_FLAG=S.ATTRITION_FLAG,ATTENDANCE_STATUS=S.ATTENDANCE_STATUS,
              WORK_HOURS=S.WORK_HOURS,OVERTIME_HOURS=S.OVERTIME_HOURS,
              CLEAN_DATA=S.CLEAN_DATA,LOADED_AT=CURRENT_TIMESTAMP()
            WHEN NOT MATCHED THEN INSERT
              (BATCH_ID,SOURCE_FILE,FILE_FORMAT,DATASET_TYPE,SOURCE_ROW_NUMBER,
               EMPLOYEE_NUMBER,DEPARTMENT_NAME,JOB_ROLE,GENDER,SNAPSHOT_DATE,
               MONTHLY_SALARY,ATTRITION_FLAG,ATTENDANCE_STATUS,WORK_HOURS,OVERTIME_HOURS,CLEAN_DATA)
            VALUES (S.B,S.SOURCE_FILE,S.FILE_FORMAT,S.DATASET_TYPE,S.SOURCE_ROW_NUMBER,
               S.EMPLOYEE_NUMBER,S.DEPARTMENT_NAME,S.JOB_ROLE,S.GENDER,S.SNAPSHOT_DATE,
               S.MONTHLY_SALARY,S.ATTRITION_FLAG,S.ATTENDANCE_STATUS,S.WORK_HOURS,S.OVERTIME_HOURS,S.CLEAN_DATA)"""

    merge_values(fact_sql, fact_rows)


def _write_quality_metrics(connection, batch_id, missing_by_column, invalid_by_reason, cleaned_values,
                           corrected_values=0, review_values=0, cleaning_summary=None):
    metrics = [("MISSING_VALUES", column, count, None)
               for column, count in missing_by_column.items() if count]
    metrics.extend(("INVALID_VALUES", reason, count, None)
                   for reason, count in invalid_by_reason.items() if count)
    metrics.append(("STANDARDIZED_VALUES", None, cleaned_values, None))
    metrics.append(("TRANSFORM_CORRECTED", None, corrected_values, None))
    metrics.append(("TRANSFORM_REVIEW", None, review_values, None))
    if cleaning_summary:
        metrics.append(("SPECIAL_CHARS_CORRECTED", None, int(cleaning_summary.get("special_characters_corrected", 0)), None))
        metrics.append(("SPELLING_CORRECTED", None, int(cleaning_summary.get("spelling_corrections_applied", 0)), None))
        metrics.append(("CASE_STANDARDIZED", None, int(cleaning_summary.get("case_standardizations_applied", 0)), None))
        metrics.append(("CLEANING_AUDIT_SUMMARY", None, int(cleaning_summary.get("original_row_count", 0)), cleaning_summary))
    with connection.cursor() as cursor:
        for name, column, value, details in metrics:
            details_json = _json(details) if details is not None else None
            if details_json is not None:
                cursor.execute("""MERGE INTO WORKFORCE_HR_DW.SILVER.APP_QUALITY_METRIC T
                    USING (SELECT %s::VARCHAR B, %s::VARCHAR M, %s::VARCHAR C, PARSE_JSON(%s) D) S
                    ON T.BATCH_ID=S.B AND T.METRIC_NAME=S.M
                       AND COALESCE(T.COLUMN_NAME,'')=COALESCE(S.C,'')
                    WHEN MATCHED THEN UPDATE SET METRIC_VALUE=%s, DETAILS=S.D, RECORDED_AT=CURRENT_TIMESTAMP()
                    WHEN NOT MATCHED THEN INSERT (BATCH_ID,METRIC_NAME,COLUMN_NAME,METRIC_VALUE,DETAILS)
                    VALUES (S.B,S.M,S.C,%s,S.D)""",
                    (batch_id, name, column, details_json, value, value))
            else:
                cursor.execute("""MERGE INTO WORKFORCE_HR_DW.SILVER.APP_QUALITY_METRIC T
                    USING (SELECT %s::VARCHAR B, %s::VARCHAR M, %s::VARCHAR C) S
                    ON T.BATCH_ID=S.B AND T.METRIC_NAME=S.M
                       AND COALESCE(T.COLUMN_NAME,'')=COALESCE(S.C,'')
                    WHEN MATCHED THEN UPDATE SET METRIC_VALUE=%s, RECORDED_AT=CURRENT_TIMESTAMP()
                    WHEN NOT MATCHED THEN INSERT (BATCH_ID,METRIC_NAME,COLUMN_NAME,METRIC_VALUE)
                    VALUES (S.B,S.M,S.C,%s)""",
                    (batch_id, name, column, value, value))
    connection.commit()


def process_batch(batch_id: str, file_path: str, source_file: str, file_format: str, cleaning_config=None):
    path = Path(file_path).resolve()
    if UPLOAD_ROOT not in path.parents or not path.is_file():
        raise ValueError("Upload path is not inside the configured application upload directory.")
    fmt = file_format.lower().lstrip(".")
    if fmt not in {"csv", "xlsx", "xls", "json", "parquet"}:
        raise ValueError(f"Unsupported upload format: {fmt}")
    active_cleaning = (
        cleaning_config if isinstance(cleaning_config, CleaningRuleConfig)
        else CleaningRuleConfig.from_dict(cleaning_config) if isinstance(cleaning_config, dict)
        else None
    )

    logger.info("Batch processing started: batch_id=%s format=%s", batch_id, fmt)
    connection = connect()
    counts = {"total": 0, "bronze": 0, "valid": 0, "rejected": 0, "duplicates": 0, "gold": 0,
              "corrected_values": 0, "review_values": 0}
    missing_by_column = {}
    present_by_column = {}
    invalid_by_reason = {}
    cleaned_values = 0
    collected_audit_summary_rows = []
    try:
        ensure_objects(connection)
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT STATUS FROM WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH WHERE BATCH_ID = %s",
                (batch_id,),
            )
            existing_batch = cursor.fetchone()
        if existing_batch and str(existing_batch[0] or "").strip().upper() == "SUCCEEDED":
            raise BatchAlreadySucceededError(
                f"Batch {batch_id} has already succeeded; a new batch ID is required."
            )
        _update_batch(connection, batch_id, STATUS="PROCESSING", STARTED_AT=datetime.utcnow())

        # Discovery pass across the entire file so sparse columns and values
        # first appearing after row 5,000 are accurately discovered and typed.
        all_columns = []
        seen_columns = set()
        samples_by_column: dict[str, list] = {}
        row_seen = False
        per_column_sample_cap = 500
        for scan_batch in iter_record_batches(path, fmt):
            for raw in scan_batch:
                row_seen = True
                if not isinstance(raw, dict):
                    raw = {"value": raw}
                for key, value in raw.items():
                    if key not in seen_columns:
                        seen_columns.add(key)
                        all_columns.append(key)
                    norm_key = normalize_column(key)
                    bucket = samples_by_column.setdefault(norm_key, [])
                    if len(bucket) < per_column_sample_cap and not _is_empty(value):
                        bucket.append(value)
        if not row_seen:
            raise ValueError("The uploaded file contains no data rows.")
        dataset_type = detect_dataset(all_columns)
        schema = infer_schema_from_samples(samples_by_column)

        batches = iter_record_batches(path, fmt)
        first = next(batches, None)
        if not first:
            raise ValueError("The uploaded file contains no data rows.")
        _update_batch(connection, batch_id, STATUS="BRONZE_RUNNING", DATASET_TYPE=dataset_type)
        seen_duplicate_keys = set()
        source_row = 0

        def handle(rows):
            nonlocal source_row, cleaned_values
            bronze_rows, silver_rows, gold_rows, audit_rows = [], [], [], []
            for raw in rows:
                source_row += 1
                if not isinstance(raw, dict):
                    raw = {"value": raw}
                normalized, row_audit = normalized_record_with_audit(raw, schema, cleaning_config=active_cleaning)
                digest = record_hash(raw)
                reasons = validate_record(normalized, dataset_type, schema)
                normalized_raw = {normalize_column(key): value for key, value in raw.items()}
                for column in set(schema) | set(normalized):
                    value = normalized.get(column)
                    if value is not None:
                        present_by_column[column] = present_by_column.get(column, 0) + 1
                    source_value = normalized_raw.get(column)
                    if source_value is not None and str(source_value).strip() != str(value):
                        cleaned_values += 1
                normalized_digest = record_hash(normalized)
                duplicate_key = _duplicate_key(normalized, dataset_type, normalized_digest)
                duplicate = duplicate_key in seen_duplicate_keys
                duplicate_reason = ("duplicate_employee_id" if duplicate and duplicate_key[0] == "employee"
                                    else "duplicate_record_in_batch" if duplicate else None)
                seen_duplicate_keys.add(duplicate_key)
                if duplicate:
                    reasons.append(duplicate_reason)
                    counts["duplicates"] += 1
                for reason in reasons:
                    invalid_by_reason[reason] = invalid_by_reason.get(reason, 0) + 1
                if duplicate:
                    status = "DUPLICATE"
                elif reasons:
                    status = "REJECTED"
                    counts["rejected"] += 1
                else:
                    status = "VALID"
                    counts["valid"] += 1
                    gold_rows.append((source_row, normalized))
                for item in row_audit:
                    if status in {"REJECTED", "DUPLICATE"}:
                        item["validation_status"] = status
                        item["reason"] = ";".join(reasons) or item.get("reason")
                    elif item["validation_status"] == "REVIEW":
                        counts["review_values"] += 1
                    else:
                        counts["corrected_values"] += 1
                    audit_rows.append((source_row, item))
                    collected_audit_summary_rows.append({
                        "column_name": item["column_name"],
                        "original_value": item["original_value"],
                        "standardized_value": item["standardized_value"],
                        "transformation": item["transformation"],
                        "validation_status": item["validation_status"],
                    })
                bronze_rows.append((source_row, raw, digest))
                silver_rows.append((source_row, digest, status, reasons, normalized))
            _merge_raw(connection, batch_id, source_file, fmt, bronze_rows)
            logger.info("Pipeline stage completed: batch_id=%s stage=bronze chunk_rows=%s", batch_id, len(rows))
            _update_batch(connection, batch_id, STATUS="SILVER_RUNNING")
            _merge_silver(connection, batch_id, source_file, fmt, dataset_type, silver_rows)
            logger.info("Pipeline stage completed: batch_id=%s stage=silver chunk_rows=%s", batch_id, len(rows))
            _merge_transformation_audit(connection, batch_id, audit_rows)
            logger.info("Pipeline stage completed: batch_id=%s stage=transformation_audit entries=%s",
                        batch_id, len(audit_rows))
            _update_batch(connection, batch_id, STATUS="GOLD_RUNNING")
            _merge_gold(connection, batch_id, source_file, fmt, dataset_type, gold_rows)
            logger.info("Pipeline stage completed: batch_id=%s stage=gold chunk_rows=%s", batch_id, len(rows))
            counts["total"] += len(rows)
            counts["bronze"] += len(rows)
            counts["gold"] += len(gold_rows)
            _update_batch(connection, batch_id, STATUS="PROCESSING", TOTAL_RECORDS=counts["total"],
                          BRONZE_RECORDS=counts["bronze"], SILVER_VALID_RECORDS=counts["valid"],
                          REJECTED_RECORDS=counts["rejected"], DUPLICATE_RECORDS=counts["duplicates"],
                          GOLD_RECORDS=counts["gold"])

        handle(first)
        for batch in batches:
            handle(batch)
        for column in set(schema) | set(present_by_column):
            missing_by_column[column] = counts["total"] - present_by_column.get(column, 0)
        cleaning_summary = build_cleaning_summary(
            original_row_count=counts["total"],
            cleaned_row_count=counts["valid"],
            duplicate_records_detected=counts["duplicates"],
            invalid_records_detected=counts["rejected"],
            missing_by_column=missing_by_column,
            audit_entries=collected_audit_summary_rows,
        )
        _write_quality_metrics(connection, batch_id, missing_by_column, invalid_by_reason, cleaned_values,
                               counts["corrected_values"], counts["review_values"],
                               cleaning_summary=cleaning_summary)
        _update_batch(connection, batch_id, STATUS="SUCCEEDED", COMPLETED_AT=datetime.utcnow(),
                      TOTAL_RECORDS=counts["total"], BRONZE_RECORDS=counts["bronze"],
                      SILVER_VALID_RECORDS=counts["valid"], REJECTED_RECORDS=counts["rejected"],
                      DUPLICATE_RECORDS=counts["duplicates"], GOLD_RECORDS=counts["gold"])
        logger.info("Batch processing succeeded: batch_id=%s status=%s rows=%s valid=%s rejected=%s",
                    batch_id, "SUCCEEDED", counts["total"], counts["valid"], counts["rejected"])
        return counts | {"dataset_type": dataset_type, "status": "SUCCEEDED", "cleaning_summary": cleaning_summary}
    except BatchAlreadySucceededError:
        raise
    except Exception as exc:
        logger.error("Batch processing failed: batch_id=%s error_type=%s", batch_id, type(exc).__name__)
        try:
            _update_batch(connection, batch_id, STATUS="FAILED", ERROR_DETAILS=_safe_failure_detail(exc),
                          COMPLETED_AT=datetime.utcnow())
        except Exception as status_exc:
            logger.error(
                "Could not record batch failure status: batch_id=%s error_type=%s",
                batch_id, type(status_exc).__name__,
            )
        raise
    finally:
        connection.close()


def reclean_silver_batch(batch_id: str, cleaning_config=None, dry_run: bool = False):
    """Apply configurable cleaning rules to an existing batch's Silver layer
    without modifying immutable Bronze records.

    Returns a verifiable summary with before/after change counts by column and
    rule. When dry_run=False, updated CLEAN_DATA, ROW_STATUS, REJECT_REASONS,
    and APP_TRANSFORMATION_AUDIT rows are persisted to Snowflake Silver.
    """
    active_cleaning = (
        cleaning_config if isinstance(cleaning_config, CleaningRuleConfig)
        else CleaningRuleConfig.from_dict(cleaning_config)
    )
    connection = connect()
    try:
        ensure_objects(connection)
        with connection.cursor() as cursor:
            cursor.execute(
                """SELECT SOURCE_FILE, FILE_FORMAT, DATASET_TYPE
                   FROM WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH
                   WHERE BATCH_ID = %s""",
                (batch_id,),
            )
            batch_row = cursor.fetchone()
            if not batch_row:
                raise ValueError(f"Batch not found: {batch_id}")
            source_file, file_format, dataset_type = batch_row
            cursor.execute(
                """SELECT SOURCE_ROW_NUMBER, ROW_HASH, ROW_STATUS, REJECT_REASONS, CLEAN_DATA
                   FROM WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD
                   WHERE BATCH_ID = %s
                   ORDER BY SOURCE_ROW_NUMBER""",
                (batch_id,),
            )
            silver_existing = cursor.fetchall()
        if not silver_existing:
            raise ValueError(f"No Silver records found for batch {batch_id}.")

        parsed_rows = []
        for source_row_number, row_hash, status, reasons, clean_data in silver_existing:
            record = json.loads(clean_data) if isinstance(clean_data, str) else dict(clean_data or {})
            parsed_rows.append((int(source_row_number), row_hash, status, reasons, record))

        schema = infer_schema([item[4] for item in parsed_rows])
        updates = []
        audit_rows = []
        changes_by_column = {}
        changes_by_rule = {}
        for source_row_number, row_hash, status, reasons, current in parsed_rows:
            cleaned, row_audit = normalized_record_with_audit(current, schema, cleaning_config=active_cleaning)
            changed = cleaned != current
            if changed:
                reason_list = json.loads(reasons) if isinstance(reasons, str) else list(reasons or [])
                updates.append((source_row_number, row_hash, status, reason_list, cleaned))
                for item in row_audit:
                    if item["standardized_value"] != item["original_value"]:
                        col = item["column_name"]
                        changes_by_column[col] = changes_by_column.get(col, 0) + 1
                        for rule in str(item["transformation"]).split(";"):
                            if rule and rule != "review_only":
                                changes_by_rule[rule] = changes_by_rule.get(rule, 0) + 1
                        audit_rows.append((source_row_number, item))

        if not dry_run and updates:
            for start in range(0, len(updates), 200):
                _merge_silver(connection, batch_id, source_file, file_format, dataset_type, updates[start : start + 200])
            for start in range(0, len(audit_rows), 200):
                _merge_transformation_audit(connection, batch_id, audit_rows[start : start + 200])
            # Re-sync valid updated rows into Gold so analytics match the cleaned Silver layer.
            valid_gold_updates = [
                (row_number, cleaned)
                for row_number, _row_hash, status, _reasons, cleaned in updates
                if status == "VALID"
            ]
            for start in range(0, len(valid_gold_updates), 200):
                _merge_gold(connection, batch_id, source_file, file_format, dataset_type,
                            valid_gold_updates[start : start + 200])

        return {
            "batch_id": batch_id,
            "dry_run": bool(dry_run),
            "persisted": bool(not dry_run and updates),
            "gold_synced": bool(not dry_run and any(status == "VALID" for _, _, status, _, _ in updates)),
            "rows_scanned": len(parsed_rows),
            "rows_modified": len(updates),
            "values_modified": sum(changes_by_column.values()),
            "changes_by_column": changes_by_column,
            "changes_by_rule": changes_by_rule,
        }
    finally:
        connection.close()
