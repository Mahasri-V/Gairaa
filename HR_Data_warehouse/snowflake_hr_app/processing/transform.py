"""Schema-aware normalization and validation for the Snowflake Silver layer."""

import hashlib
import json
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation


EMPLOYEE_ID_FIELDS = ("employee_number", "employee_id", "employee_no")
SALARY_FIELDS = ("salary", "monthly_salary", "monthly_income", "annual_salary", "base_salary", "salary_amount")
DEPARTMENT_FIELDS = ("department", "department_name")
DATE_FIELD_SUFFIXES = ("_date", "_at", "_on")
PLACEHOLDER_CATEGORIES = {"", "-", "?", "n/a", "na", "none", "null", "unknown", "unspecified"}


def normalize_column(value):
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(value).strip())
    value = re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_").lower()
    return value or "unnamed_column"


def normalize_value(value, column_name=None):
    if value is None:
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bool):
        return value
    if isinstance(value, Decimal) and not value.is_finite():
        return None
    if isinstance(value, float):
        import math
        if not math.isfinite(value):
            return None
    if isinstance(value, (int, float, Decimal)):
        return value
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        if column_name and column_name.endswith(("_id", "_number", "_no", "_code")):
            return value
        lowered = value.lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
        try:
            number = Decimal(value.replace(",", ""))
            if number.is_finite():
                return int(number) if number == number.to_integral_value() else float(number)
        except InvalidOperation:
            pass
        return value
    return str(value).strip()


def infer_schema(records):
    """Infer stable field types from a bounded sample without guessing ID fields are numeric."""
    values_by_column = {}
    for row in records:
        if not isinstance(row, dict):
            continue
        for key, value in row.items():
            column = normalize_column(key)
            values_by_column.setdefault(column, []).append(value)
    schema = {}
    bool_fields = {"attrition", "overtime", "over_time", "is_active", "active", "weekend_flag"}
    id_fields = {"employee_number", "employee_id", "employee_no", "department_id", "job_id"}
    for column, values in values_by_column.items():
        if column in id_fields or column.endswith(("_id", "_number", "_no", "_code", "_zip", "_phone")):
            schema[column] = "STRING"
            continue
        observed = [value for value in values if not _is_empty(value)]
        if not observed:
            schema[column] = "UNKNOWN"
            continue
        tokens = [str(value).strip().lower() for value in observed]
        if all(token in {"true", "false"} for token in tokens) or (
            column in bool_fields and all(token in {"yes", "no", "y", "n", "1", "0", "true", "false"} for token in tokens)
        ):
            schema[column] = "BOOLEAN"
            continue
        if all(isinstance(value, bool) for value in observed):
            schema[column] = "BOOLEAN"
            continue
        try:
            numbers = [Decimal(str(value).replace(",", "")) for value in observed]
            if all(number.is_finite() for number in numbers):
                schema[column] = "INTEGER" if all(number == number.to_integral_value() for number in numbers) else "NUMBER"
                continue
        except InvalidOperation:
            pass
        if all(_date_matches(value) for value in observed):
            schema[column] = "DATE"
        else:
            schema[column] = "STRING"
    return schema


def _is_empty(value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return True
    if isinstance(value, float):
        import math
        return not math.isfinite(value)
    if isinstance(value, Decimal):
        return not value.is_finite()
    return False


def _date_matches(value):
    if isinstance(value, (date, datetime)):
        return True
    token = str(value).strip()
    for pattern in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%d-%m-%Y", "%m-%d-%Y"):
        try:
            datetime.strptime(token[:10], pattern)
            return True
        except ValueError:
            continue
    return False


def normalized_record(row, schema=None):
    output = {}
    for key, value in row.items():
        column = normalize_column(key)
        if column in output:
            raise ValueError(f"Column names collide after normalization: {key!r} -> {column!r}")
        data_type = (schema or {}).get(column)
        if _is_empty(value):
            cleaned = None
        elif data_type == "STRING":
            cleaned = str(value).strip()
        elif data_type == "BOOLEAN":
            token = str(value).strip().lower()
            if token in {"true", "yes", "y", "1"}:
                cleaned = True
            elif token in {"false", "no", "n", "0"}:
                cleaned = False
            else:
                cleaned = value.strip() if isinstance(value, str) else value
        elif data_type == "INTEGER":
            try:
                number = Decimal(str(value).replace(",", ""))
                cleaned = int(number) if number.is_finite() and number == number.to_integral_value() else value
            except InvalidOperation:
                cleaned = value.strip() if isinstance(value, str) else value
        elif data_type == "NUMBER":
            try:
                number = Decimal(str(value).replace(",", ""))
                cleaned = float(number) if number.is_finite() else None
            except InvalidOperation:
                cleaned = value.strip() if isinstance(value, str) else value
        elif data_type == "DATE" and _date_matches(value):
            cleaned = _standard_date(value)
        else:
            cleaned = normalize_value(value, column)
        output[column] = cleaned
    return output


def detect_dataset(columns):
    names = {normalize_column(name) for name in columns}
    has_employee = bool(names & set(EMPLOYEE_ID_FIELDS))
    has_department = bool(names & set(DEPARTMENT_FIELDS))
    has_leave = bool(names & {"leave_date", "leave_type", "leave_status", "leave_hours"})
    has_attendance = bool(names & {"attendance_date", "work_date", "check_in", "check_in_time"}) or (
        "date" in names and bool(names & {"attendance_status", "work_hours", "working_hours", "overtime_hours"})
    )
    if has_employee and has_leave:
        return "leave"
    if has_employee and has_attendance and bool(names & {"attendance_status", "status", "work_hours", "working_hours"}):
        return "attendance"
    if has_employee and has_department:
        return "employee"
    return "generic"


def record_hash(record):
    payload = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_record(record, dataset_type):
    reasons = []
    employee_number = next((record.get(name) for name in EMPLOYEE_ID_FIELDS if record.get(name) is not None), None)
    if dataset_type in {"employee", "attendance", "leave"} and employee_number is None:
        reasons.append("missing_employee_number")
    if dataset_type == "employee":
        department = next((record.get(name) for name in DEPARTMENT_FIELDS if record.get(name) is not None), None)
        if department is None:
            reasons.append("missing_department")
    for field, email in record.items():
        name = normalize_column(field)
        if (name == "email" or name.endswith("_email") or name in {"email_address", "email_id"}) and email is not None and str(email).strip():
            token = str(email).strip()
            if len(token) > 254 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", token):
                reasons.append("invalid_email")

    for field, value in record.items():
        field = normalize_column(field)
        is_date_field = (field == "date" or field.startswith("date_") or field.endswith(DATE_FIELD_SUFFIXES)
                         or field in {"dob", "birthdate", "hiredate", "joiningdate", "startdate", "terminationdate"})
        if value is None or not is_date_field:
            continue
        if field in {"updated_at", "created_at", "ingested_at", "transformed_at"}:
            continue
        if dataset_type == "attendance" and field in {"attendance_date", "work_date", "date"}:
            continue
        if not _is_date(value):
            reasons.append(f"invalid_date:{field}")

    invalid_salary = False
    for salary_field in SALARY_FIELDS:
        if salary_field not in record or record.get(salary_field) is None:
            continue
        token = str(record[salary_field]).strip().replace(",", "").replace("$", "")
        if token.startswith("(") and token.endswith(")"):
            token = "-" + token[1:-1]
        try:
            amount = Decimal(token)
            if not amount.is_finite() or amount < 0:
                invalid_salary = True
        except InvalidOperation:
            invalid_salary = True
    if invalid_salary:
        reasons.append("invalid_salary")

    for field, value in record.items():
        name = normalize_column(field)
        if not (name == "department" or name == "department_name" or name.endswith("_category")):
            continue
        if value is None:
            continue
        token = str(value).strip()
        if token.lower() in PLACEHOLDER_CATEGORIES or len(token) > 200 or any(ord(c) < 32 for c in token):
            reasons.append("invalid_department" if "department" in name else f"invalid_category:{name}")

    if dataset_type == "attendance":
        attendance_date = record.get("attendance_date", record.get("work_date", record.get("date")))
        if not attendance_date:
            reasons.append("missing_attendance_date")
        elif not _is_date(attendance_date):
            reasons.append("invalid_attendance_date")
        if not record.get("attendance_status", record.get("status")):
            reasons.append("missing_attendance_status")
        for field in ("work_hours", "working_hours", "overtime_hours"):
            value = record.get(field)
            if value is not None:
                try:
                    if Decimal(str(value)) < 0:
                        reasons.append(f"negative_{field}")
                except InvalidOperation:
                    reasons.append(f"invalid_{field}")
    return reasons


def _is_date(value):
    token = str(value).strip()
    for pattern in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%d-%m-%Y", "%m-%d-%Y"):
        try:
            datetime.strptime(token[:10], pattern)
            return True
        except ValueError:
            continue
    return False


def _standard_date(value):
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    token = str(value).strip()
    for pattern in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%d-%m-%Y", "%m-%d-%Y"):
        try:
            return datetime.strptime(token[:10], pattern).date().isoformat()
        except ValueError:
            continue
    return token
