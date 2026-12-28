"""Deterministic scoring and synthetic-only LangSmith evaluation fixtures."""

from __future__ import annotations

import json
import math
import os
import re
from datetime import date
from uuid import NAMESPACE_URL, uuid5

from .observability import TraceSettings

_PERSONAL_QUERY = re.compile(
    r"\b(email|phone|telephone|employee\s*(?:id|number|name|details?)|staff\s*(?:id|name|details?)|"
    r"worker\s*(?:id|name|details?)|highest[- ]paid employees|top\s+\d+\s+employees\s+by\s+(?:salary|pay|income))\b",
    re.I,
)
_SENSITIVE_KEY = re.compile(r"(?:^|_)(?:name|full_name|first_name|last_name|email|phone|telephone|employee_id|employee_number|employee_name|worker_id|worker_name|staff_id)(?:$|_)", re.I)
_DIRECT_IDENTIFIER = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b|\b(?:\+?\d[\d ()-]{8,}\d)\b", re.I)


def validate_aggregate_question(question: str) -> None:
    if _PERSONAL_QUERY.search(question):
        raise ValueError("Evaluation sessions accept aggregate questions only. Keep person-level lookups in the local Analyst UI, not evaluation history.")


def validate_expected_answer(value) -> None:
    if _has_personal_fields(value):
        raise ValueError("Expected evaluation values must not contain person-level identity fields.")
    if isinstance(value, str) and _DIRECT_IDENTIFIER.search(value):
        raise ValueError("Expected evaluation values must not contain email addresses or phone numbers.")
    if isinstance(value, dict):
        for child in value.values(): validate_expected_answer(child)
    elif isinstance(value, (list, tuple)):
        for child in value: validate_expected_answer(child)


def _has_personal_fields(value) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(key))
            normalized = re.sub(r"[^A-Za-z0-9]+", "_", normalized).strip("_").casefold()
            if normalized in {"record", "records", "employee_record", "employee_records"} or _SENSITIVE_KEY.search(normalized):
                return True
            if _has_personal_fields(item):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_has_personal_fields(item) for item in value)
    return False


def safe_actual_result(result: dict) -> tuple[dict, bool]:
    evidence = result.get("supporting_data")
    analysis_type = str(result.get("analysis_type", "unknown"))
    if _has_personal_fields(evidence) or any(token in analysis_type.casefold() for token in ("record", "duplicate", "invalid")):
        return {"answer": "[record-level answer omitted from evaluation history]",
                "analysis_type": result.get("analysis_type", "unknown"),
                "execution_status": result.get("execution_status", "SUCCESS")}, True
    return {"answer": result.get("answer", ""), "supporting_data": evidence,
            "analysis_type": result.get("analysis_type", "unknown"),
            "execution_status": result.get("execution_status", "SUCCESS")}, False


def _normal(value) -> str:
    if isinstance(value, str):
        return " ".join(value.casefold().split())
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _numbers(value):
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, dict):
        return [number for child in value.values() for number in _numbers(child)]
    if isinstance(value, (list, tuple)):
        return [number for child in value for number in _numbers(child)]
    if isinstance(value, str):
        return [float(item.replace(",", "")) for item in re.findall(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?", value)]
    return []


def compare_answer(expected, actual, *, omitted=False) -> tuple[str, float, str]:
    """Return status, 0–10 points, and an explainable deterministic reason."""
    if expected is None:
        return "NOT_EVALUATED", 0.0, "No expected answer was supplied; execution is recorded without an accuracy score."
    if omitted:
        return "NOT_EVALUATED", 0.0, "Potential person-level output was omitted from evaluation history."
    evidence = actual.get("supporting_data") if isinstance(actual, dict) else None
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        candidates = _numbers(evidence) or _numbers(actual.get("answer", ""))
        if not candidates:
            return "FAIL", 0.0, "The response did not contain a comparable numeric value."
        if any(math.isclose(float(expected), candidate, rel_tol=0.01, abs_tol=1e-6) for candidate in candidates):
            return "PASS", 10.0, "Numeric result matched within 1% relative tolerance."
        return "FAIL", 0.0, "Numeric result did not match within 1% relative tolerance."
    if _normal(expected) == _normal(evidence) or _normal(expected) == _normal(actual.get("answer", "")):
        return "PASS", 10.0, "Expected and actual values matched exactly after canonical formatting."
    if isinstance(expected, dict) and isinstance(evidence, dict):
        matching = sum(1 for key, value in expected.items() if key in evidence and _normal(evidence[key]) == _normal(value))
        if matching:
            return "PARTIAL", 5.0, f"{matching} of {len(expected)} expected fields matched."
    return "FAIL", 0.0, "Expected and actual values did not match."


def synthetic_evaluation_examples():
    """Build deterministic benchmark answers from an explicitly synthetic fixture."""
    rows = [
        {"worker_key": "SYN-001", "department": "North", "salary": 50000, "attendance_days": 20, "status": "Active", "hire_date": "2024-01-10", "satisfaction": 4},
        {"worker_key": "SYN-002", "department": "North", "salary": 70000, "attendance_days": 18, "status": "Active", "hire_date": "2024-02-12", "satisfaction": 3},
        {"worker_key": "SYN-003", "department": "South", "salary": 60000, "attendance_days": 21, "status": "Inactive", "hire_date": "2024-02-25", "satisfaction": 5},
        {"worker_key": "SYN-004", "department": "South", "salary": None, "attendance_days": 19, "status": "Active", "hire_date": "2024-03-01", "satisfaction": 4},
    ]
    salary_by_department = {}
    for row in rows:
        if row["salary"] is not None:
            salary_by_department.setdefault(row["department"], []).append(row["salary"])
    avg_salary = {department: sum(values) / len(values) for department, values in salary_by_department.items()}
    department_count = {department: sum(row["department"] == department for row in rows)
                        for department in sorted({row["department"] for row in rows})}
    monthly_hires = {}
    for row in rows:
        month = date.fromisoformat(row["hire_date"]).strftime("%Y-%m")
        monthly_hires[month] = monthly_hires.get(month, 0) + 1
    examples = [
        ("basic_employee_analytics", "How many employees are in the dataset?", len(rows)),
        ("salary_analysis", "What is the average salary by department?", avg_salary),
        ("department_analysis", "Show employee count by department.", department_count),
        ("attendance_analysis", "What is the average attendance days?", sum(r["attendance_days"] for r in rows) / len(rows)),
        ("training_and_satisfaction", "What is the average job satisfaction?", sum(r["satisfaction"] for r in rows) / len(rows)),
        ("data_quality", "How many salary values are missing?", sum(r["salary"] is None for r in rows)),
        ("complex_analytics", "Show the monthly hiring trend.", monthly_hires),
        ("basic_employee_analytics", "How many employees are active?", sum(r["status"] == "Active" for r in rows)),
        ("salary_analysis", "Show the top five synthetic workers by salary.",
         [{"worker_key": row["worker_key"], "salary": row["salary"]}
          for row in sorted((item for item in rows if item["salary"] is not None),
                            key=lambda item: item["salary"], reverse=True)[:5]]),
    ]
    return [{"id": str(uuid5(NAMESPACE_URL, f"{category}:{question}")),
             "inputs": {"question": question}, "outputs": {"expected_answer": expected},
             "metadata": {"category": category, "source": "synthetic_fixture"}}
            for category, question, expected in examples]


def ensure_langsmith_synthetic_dataset(client=None) -> dict:
    """Create a LangSmith dataset once; never sends application HR records."""
    settings = TraceSettings.from_env()
    if not settings.enabled:
        raise RuntimeError("Privacy-gated LangSmith configuration is not enabled.")
    if client is None:
        from langsmith import Client
        client = Client(api_key=os.environ.get("LANGSMITH_API_KEY"), api_url=settings.endpoint)
    name = "workforce-hr-ai-synthetic-evaluation-v1"
    existing = next(iter(client.list_datasets(dataset_name=name, limit=1)), None)
    if existing is not None:
        dataset = existing
        created = False
    else:
        try:
            dataset = client.create_dataset(
                name,
                description="Synthetic-only examples for aggregate HR analyst evaluation. Contains no uploaded employee records.",
                metadata={"source": "synthetic_fixture", "contains_personal_data": False},
            )
        except Exception:
            # Handle a concurrently created dataset by re-reading its metadata.
            dataset = next(iter(client.list_datasets(dataset_name=name, limit=1)), None)
            if dataset is None:
                raise
        created = True
    examples = synthetic_evaluation_examples()
    existing_examples = list(client.list_examples(dataset_id=dataset.id, limit=100))
    if len(existing_examples) < len(examples):
        client.create_examples(dataset_id=dataset.id, examples=examples)
    return {"dataset_name": name, "dataset_id": str(dataset.id), "created": created,
            "example_count": len(examples)}
