"""Tests for Groq/Ollama provider configuration, multi-format profiling, Silver cleaning,
Gold read-only SQL allowlist, and enhanced HR AI analytics.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import uuid

import pandas as pd
import pytest

from langgraph_ai.config import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_OLLAMA_MODEL,
    AnalystConfig,
    ProviderChatFacade,
    make_chat_model,
)
from langgraph_ai.nodes import AnalystNodes
from langgraph_ai.observability import TraceSettings
from langgraph_ai.snowflake_client import validate_readonly_sql
from snowflake_hr_app.processing.files import inspect_file
from snowflake_hr_app.processing.transform import (
    build_cleaning_summary,
    infer_schema,
    normalized_record,
    normalized_record_with_audit,
    validate_record,
)


# ---------------------------------------------------------------------------
# 1. Groq-primary / Ollama-fallback provider configuration & facade
# ---------------------------------------------------------------------------

def test_groq_is_configured_as_primary_with_ollama_fallback(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_FALLBACK_ENABLED", raising=False)

    cfg = AnalystConfig.from_env()
    assert cfg.provider == "groq"
    assert cfg.model == DEFAULT_GROQ_MODEL
    assert cfg.groq_api_key == "test-groq-key"
    assert cfg.fallback_provider == "ollama"
    assert cfg.fallback_model == DEFAULT_OLLAMA_MODEL
    assert cfg.llm_configured is True


def test_explicit_groq_provider_requires_api_key(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GROQ_API_KEY must be configured"):
        AnalystConfig.from_env()


def test_explicit_none_disables_all_providers(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "none")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    cfg = AnalystConfig.from_env()
    assert cfg.provider == "none"
    assert cfg.fallback_provider == ""
    assert cfg.llm_configured is False


def test_provider_chat_facade_is_configured_for_structured_output():
    class FakeStructured:
        def invoke(self, _messages):
            return {"metric": "employee_count", "count": 7}

    class RecordingClient:
        def with_structured_output(self, _schema, **_kwargs):
            return FakeStructured()

    model = ProviderChatFacade(
        primary=RecordingClient(),
        primary_provider="groq",
        primary_model=DEFAULT_GROQ_MODEL,
    )
    runnable = model.with_structured_output(dict)
    result = runnable.invoke(["plan"])
    assert isinstance(result, dict)
    assert result["count"] == 7


def test_observability_reports_groq_model_without_exposing_key():
    settings = TraceSettings.from_env({
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": "ls-test-key",
        "LANGSMITH_ENDPOINT": "https://apac.api.smith.langchain.com",
        "LANGSMITH_HIDE_INPUTS": "true",
        "LANGSMITH_HIDE_OUTPUTS": "true",
        "LANGSMITH_HIDE_METADATA": "true",
        "AI_PROVIDER": "groq",
        "GROQ_API_KEY": "super-secret-groq-key",
        "GROQ_MODEL": DEFAULT_GROQ_MODEL,
    })
    assert settings.enabled is True
    assert settings.model_name == DEFAULT_GROQ_MODEL
    assert "super-secret-groq-key" not in repr(settings)


# ---------------------------------------------------------------------------
# 2. Multi-format upload & full-dataset profiling
# ---------------------------------------------------------------------------

def test_inspect_file_profiles_complete_dataset_across_formats(tmp_path: Path):
    rows = [
        {"employee_id": "E001", "department": "Human Resouces", "location": "chennai", "salary": "50000", "hire_date": "2025-01-10"},
        {"employee_id": "E002", "department": "Finan@ce", "location": "CHENNAI", "salary": "60000", "hire_date": "15 Jan 2025"},
        {"employee_id": "E003", "department": "", "location": "Chennai", "salary": "bad", "hire_date": "2025-03-01"},
        {"employee_id": "E001", "department": "Human Resources", "location": "Chennai", "salary": "50000", "hire_date": "2025-01-10"},
    ]
    csv_path = tmp_path / "hr.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    res = inspect_file(csv_path, "csv")
    prof = res["profile"]
    assert prof["total_rows"] == 4
    assert prof["total_columns"] == 5
    assert prof["dataset_type"] == "employee"
    assert prof["duplicate_rows"] == 1
    assert prof["total_missing_values"] >= 1
    assert prof["invalid_records"] >= 1
    assert any(c["column"] == "location" for c in prof["inconsistent_formats"]["mixed_case_columns"])
    assert any(c["column"] == "department" for c in prof["inconsistent_formats"]["special_character_columns"])
    assert any(c["column"] == "hire_date" for c in prof["inconsistent_formats"]["mixed_date_columns"])
    assert any(c["column"] == "salary" for c in prof["inconsistent_formats"]["mixed_numeric_columns"])

    # JSON array with sparse extra column on later row
    json_path = tmp_path / "hr.json"
    json_rows = [
        {"employee_id": "E1", "department": "Sales"},
        {"employee_id": "E2", "department": "IT", "location": "Pune"},
    ]
    json_path.write_text(json.dumps(json_rows), encoding="utf-8")
    json_res = inspect_file(json_path, "json")
    assert "location" in json_res["columns"]
    assert json_res["records"] == 2

    # XLSX & Parquet
    xlsx_path = tmp_path / "hr.xlsx"
    pd.DataFrame(rows[:2]).to_excel(xlsx_path, index=False)
    assert inspect_file(xlsx_path, "xlsx")["profile"]["total_rows"] == 2

    pq_path = tmp_path / "hr.parquet"
    pd.DataFrame(rows[:2]).to_parquet(pq_path, index=False)
    assert inspect_file(pq_path, "parquet")["profile"]["total_rows"] == 2


# ---------------------------------------------------------------------------
# 3. Silver-layer cleaning: special chars, spelling, case, dates, audit
# ---------------------------------------------------------------------------

def test_silver_cleaning_examples_from_requirements():
    cases = [
        ("Human Resouces", "Human Resources"),
        ("human resources", "Human Resources"),
        ("HUMAN RESOURCES", "Human Resources"),
        ("Finan@ce", "Finance"),
        ("finanace", "Finance"),
        ("IT Department", "IT Department"),
        ("it department", "IT Department"),
    ]
    schema = {"department": "STRING", "location": "STRING", "job_role": "STRING",
              "employment_type": "STRING", "employment_status": "STRING",
              "email": "STRING", "employee_id": "STRING", "first_name": "STRING"}
    for raw_dept, expected in cases:
        cleaned, audit = normalized_record_with_audit({"department": raw_dept}, schema)
        assert cleaned["department"] == expected, f"{raw_dept!r} -> {cleaned['department']!r}"
        if raw_dept != expected:
            assert any(item["validation_status"] == "CORRECTED" for item in audit)

    # Case & spelling on location, job role, employment type, status; protect PII & IDs
    raw = {
        "employee_id": "00123",
        "first_name": "Ana-María O'Neil",
        "email": "Ana+hr@example.com",
        "department": "Customer Support / R&D",
        "location": "chenai",
        "job_role": "software enginer",
        "employment_type": "ful time",
        "employment_status": "actve",
    }
    cleaned, audit = normalized_record_with_audit(raw, schema)
    assert cleaned["employee_id"] == "00123"
    assert cleaned["first_name"] == "Ana-María O'Neil"
    assert cleaned["email"] == "Ana+hr@example.com"
    assert cleaned["department"] == "Customer Support / R&D"
    assert cleaned["location"] == "Chennai"
    assert cleaned["job_role"] == "Software Engineer"
    assert cleaned["employment_type"] == "Full-Time"
    assert cleaned["employment_status"] == "Active"

    # Build summary report
    summary = build_cleaning_summary(
        original_row_count=10,
        cleaned_row_count=8,
        duplicate_records_detected=1,
        invalid_records_detected=1,
        missing_by_column={"location": 2},
        audit_entries=audit,
    )
    assert summary["original_row_count"] == 10
    assert summary["cleaned_row_count"] == 8
    assert summary["records_rejected"] == 2
    assert summary["spelling_corrections_applied"] >= 4
    assert summary["missing_values_detected"] == 2
    assert "location" in summary["column_summary"]


def test_silver_date_formats_and_punctuation_only_invalid():
    schema = infer_schema([
        {"employee_id": "E1", "department": "Sales", "hire_date": "15 Jan 2025"},
        {"employee_id": "E2", "department": "Finance", "hire_date": "2025-02-20T09:30:00Z"},
    ])
    assert schema["hire_date"] == "DATE"
    assert normalized_record({"hire_date": "15 Jan 2025"}, schema)["hire_date"] == "2025-01-15"
    assert normalized_record({"hire_date": "2025-02-20T09:30:00Z"}, schema)["hire_date"] == "2025-02-20"
    assert normalized_record({"hire_date": "Jan 5, 2025"}, schema)["hire_date"] == "2025-01-05"
    assert "invalid_department" in validate_record({"employee_id": "E1", "department": "???"}, "employee")


# ---------------------------------------------------------------------------
# 4. Gold SQL allowlist & advanced HR AI analyst plans
# ---------------------------------------------------------------------------

def test_readonly_sql_allowlist_permits_gold_and_audit_and_blocks_writes():
    validate_readonly_sql("SELECT COUNT(*) FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD WHERE BATCH_ID = %s")
    validate_readonly_sql("SELECT * FROM WORKFORCE_HR_DW.GOLD.APP_DIM_DEPARTMENT WHERE BATCH_ID = %s")
    validate_readonly_sql("SELECT * FROM WORKFORCE_HR_DW.SILVER.APP_TRANSFORMATION_AUDIT WHERE BATCH_ID = %s")
    with pytest.raises(ValueError):
        validate_readonly_sql("DELETE FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD WHERE BATCH_ID = %s")
    with pytest.raises(ValueError):
        validate_readonly_sql("SELECT * FROM OTHER_DB.PUBLIC.SECRET_TABLE WHERE BATCH_ID = %s")


def test_projected_salary_budget_and_high_spend_low_attendance_plans():
    context = {
        "batch_id": str(uuid.uuid4()),
        "dataset_type": "employee",
        "status": "SUCCEEDED",
        "columns": [
            {"name": "employee_id", "stored_types": ["VARCHAR"]},
            {"name": "department", "stored_types": ["VARCHAR"]},
            {"name": "location", "stored_types": ["VARCHAR"]},
            {"name": "salary", "stored_types": ["NUMBER"]},
            {"name": "attendance_days", "stored_types": ["NUMBER"]},
            {"name": "working_days", "stored_types": ["NUMBER"]},
        ],
        "semantic_mappings": [],
    }
    budget_plan = AnalystNodes._simple_schema_plan(
        "Calculate the projected salary budget after a 10% salary increase", context
    )
    assert budget_plan is not None
    assert budget_plan["operation"] == "aggregate"
    assert budget_plan["projected_salary_increase_pct"] == 10.0

    answer = AnalystNodes._dynamic_answer(
        budget_plan, {"rows": [{"current_total_salary": 1000000.0}]}
    )
    assert "1,000,000.00" in answer
    assert "100,000.00" in answer
    assert "1,100,000.00" in answer

    spend_att_plan = AnalystNodes._simple_schema_plan(
        "Identify departments with high salary expenditure and low attendance", context
    )
    assert spend_att_plan is not None
    assert spend_att_plan["operation"] == "group_by"
    assert spend_att_plan["group_by"] == ["department"]
    assert spend_att_plan["metrics"][0]["function"] == "sum"
    assert spend_att_plan["metrics"][0]["column"] == "salary"

    min_max_plan = AnalystNodes._simple_schema_plan(
        "Show minimum and maximum salary by location.", context
    )
    assert min_max_plan is not None
    assert min_max_plan["operation"] == "group_by"
    assert min_max_plan["group_by"] == ["location"]
    assert [(m["function"], m["column"]) for m in min_max_plan["metrics"]] == [
        ("min", "salary"),
        ("max", "salary"),
    ]


def test_late_columns_after_5000_rows_are_discovered_and_typed(tmp_path: Path):
    jsonl_path = tmp_path / "late_cols.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for i in range(1, 5201):
            row = {"employee_id": f"E{i:05d}", "department": "Engineering", "salary": "55000"}
            if i >= 5050:
                row["bonus_amount"] = "7500"
                row["work_city"] = "Bengaluru"
            fh.write(json.dumps(row) + "\n")
    res = inspect_file(jsonl_path, "json")
    assert res["records"] == 5200
    assert "bonus_amount" in res["columns"]
    assert "work_city" in res["columns"]
    assert res["schema"]["bonus_amount"] == "INTEGER"
    assert res["schema"]["work_city"] == "STRING"
    assert res["profile"]["missing_by_column"]["bonus_amount"] == 5049
