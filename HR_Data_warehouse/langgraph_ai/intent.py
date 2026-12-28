"""Deterministic fallback for deployments without an enabled planning model.

When a model is configured, the LangGraph planner is the primary interpreter;
this classifier exists only to retain verified basic analyses offline.
"""

from __future__ import annotations

import re


INTENTS = {
    "summary": "get_dataset_summary",
    "total_rows": "get_total_rows",
    "total_columns": "get_total_columns",
    "missing_values": "get_missing_values",
    "missing_by_column": "get_missing_values_by_column",
    "invalid_values": "get_invalid_values",
    "invalid_by_column": "get_invalid_values_by_column",
    "duplicates": "get_duplicate_records",
    "unique_values": "get_unique_values",
    "column_types": "get_column_data_types",
    "numeric_statistics": "get_numeric_statistics",
    "categorical_summary": "get_categorical_summary",
    "employee_count": "get_employee_count",
    "valid_employee_count": "get_employee_count",
    "missing_department_employees": "get_employees_missing_department",
    "department_summary": "get_department_summary",
    "location_summary": "get_location_summary",
    "salary_statistics": "get_salary_statistics",
    "attendance_summary": "get_attendance_summary",
    "date_range": "get_date_range",
    "quality_report": "get_dataset_quality_report",
    "valid_records": "get_valid_record_counts",
    "invalid_records": "get_invalid_record_counts",
    "employee_status": "get_employee_status_analysis",
    "employee_lookup": "get_employee_records_by_id",
}


def _has(text: str, *phrases: str) -> bool:
    return any(phrase in text for phrase in phrases)


def classify_question(question: str, previous_intent: str | None = None) -> tuple[str, str | None]:
    """Return (intent, optional_column); never returns SQL or a table name."""
    text = re.sub(r"\s+", " ", question.strip().lower())
    if not text:
        return "unsupported", None

    # Contextual short follow-ups reuse the previous analysis family only.
    if previous_intent == "missing_values" and _has(text, "which column", "most", "highest", "breakdown", "by column"):
        return "missing_by_column", None
    if previous_intent == "invalid_values" and _has(text, "which column", "most", "highest", "breakdown", "by column"):
        return "invalid_by_column", None
    if previous_intent == "unique_values" and _has(text, "which column", "what values", "show them", "list them"):
        return "unique_values", _extract_column(question)

    if _has(text, "quality report", "overall quality", "data quality report", "quality score", "quality percentage"):
        return "quality_report", None
    # A request for source/pipeline counts can mention duplicates as one of
    # several requested metrics. Resolve that complete request before the
    # narrower duplicate-only intent below.
    if _has(text, "how many rows", "total rows", "total source records", "source records",
            "records uploaded", "records were uploaded", "records are in", "records in",
            "number of records", "row count"):
        return "total_rows", None
    if _has(text, "invalid data", "invalid records", "invalid record", "invalid rows", "invalid row", "rejected records", "rejected record", "rejected rows", "rejected row"):
        return "invalid_records", None
    employee_id = re.search(
        r"\b(?:employee|staff|worker|person)\s*(?:id|number|no\.?|identifier)\s*(?:is|=|:)?\s*[#]?([a-z0-9-]+)\b",
        question or "", re.I,
    )
    if not employee_id:
        employee_id = re.search(
            r"\b(?:find|lookup|show|display)\s+(?:the\s+)?(?:employee|staff|worker|person)\s+([a-z0-9-]*\d[a-z0-9-]*)\b",
            question or "", re.I,
        )
    if employee_id and _has(text, "show", "find", "details", "record", "lookup", "who is", "display"):
        return "employee_lookup", employee_id.group(1)
    if _has(text, "active employees", "employees are active", "active and inactive", "inactive employee",
            "inactive employees", "employee status", "employment status",
            "currently working", "currently employed", "current workforce"):
        return "employee_status", None
    if _has(text, "valid data", "valid records", "valid record", "valid rows", "valid row", "successfully processed records"):
        return "valid_records", None
    if _has(text, "missing") and _has(text, "column", "which", "most", "highest", "breakdown", "by column"):
        return "missing_by_column", None
    if _has(text, "missing department", "department is missing", "department values") and _has(text, "employee", "who", "which"):
        return "missing_department_employees", None
    if _has(text, "missing", "null", "blank", "empty"):
        return "missing_values", None
    if _has(text, "invalid") and _has(text, "column", "which", "most", "highest", "breakdown", "by column"):
        return "invalid_by_column", None
    if _has(text, "invalid", "validation error", "validation issue"):
        return "invalid_values", None
    if _has(text, "duplicate", "duplicated", "repeated record"):
        return "duplicates", None
    if _has(text, "unique value", "distinct value", "category values"):
        return "unique_values", _extract_column(question)
    if _has(text, "data type", "column type", "types of", "schema", "column names", "columns available",
            "how many columns", "column count", "dataset column count", "number of columns", "total columns"):
        return "column_types" if _has(text, "type", "schema") else "total_columns", None
    if _has(text, "date range", "earliest date", "latest date", "between which dates", "date coverage"):
        return "date_range", None
    if (_has(text, "valid employee", "valid employees", "valid distinct employee")
            and _has(text, "how many", "number", "count", "total")):
        return "valid_employee_count", None
    if _has(text, "attendance", "present", "absent", "work hours", "overtime hours"):
        return "attendance_summary", None
    if _has(text, "salary", "monthly income", "compensation", "pay statistics", "average pay"):
        return "salary_statistics", None
    if _has(text, "department") and _has(text, "highest", "most", "count", "summary", "employees by"):
        return "department_summary", None
    if _has(text, "location", "office", "site", "workplace") and _has(
        text, "employee", "employees", "working", "count", "how many", "distribution", "breakdown",
    ):
        return "location_summary", None
    if _has(text, "unique department", "distinct department", "all departments", "list departments"):
        return "department_summary", None
    if _has(text, "employee statistics", "employee stat", "employee summary"):
        return "employee_count", None
    if _has(text, "employee count", "how many employees", "number of employees", "unique employees", "distinct employees", "count all employees", "count employees"):
        return "employee_count", None
    if _has(text, "numeric statistics", "minimum", "maximum", "median", "standard deviation"):
        return "numeric_statistics", _extract_column(question)
    if _has(text, "categorical summary", "category summary", "frequency of", "distribution of", "distribution", "breakdown"):
        return "categorical_summary", _extract_column(question)
    if _has(text, "summary", "summarize", "overview", "describe this dataset", "tell me about this dataset", "what is this dataset about"):
        return "summary", None
    if previous_intent in {"numeric_statistics", "categorical_summary"} and _has(text, "that column", "this column", "same column"):
        return previous_intent, None
    return "unsupported", None


def _extract_column(question: str) -> str | None:
    """Extract only explicit column syntax; tools validate against batch schema."""
    quoted = re.search(r"[`\"']([^`\"']{1,100})[`\"']", question)
    if quoted:
        return quoted.group(1).strip().lower()
    match = re.search(r"\b(?:column|field)\s+(?:named\s+)?([A-Za-z][A-Za-z0-9 _-]{0,80})", question, re.I)
    if match:
        return match.group(1).strip().lower().rstrip("?.!")
    match = re.search(r"\bfor\s+(?:column\s+)?([A-Za-z][A-Za-z0-9_-]{0,80})\s*[?.!]*$", question, re.I)
    if match:
        return match.group(1).strip().lower()
    match = re.search(r"\bin\s+([A-Za-z][A-Za-z0-9_-]{0,80})\s*[?.!]*$", question, re.I)
    if match:
        return match.group(1).strip().lower()
    match = re.search(r"\b(?:the\s+)?([A-Za-z][A-Za-z0-9 _-]{0,80}?)\s+(?:distribution|breakdown|frequency)\b", question, re.I)
    if match:
        value = re.sub(r"^(?:(?:give me|show me|show|list|what is|the)\s+)+", "", match.group(1).strip(), flags=re.I)
        return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or None
    return None
