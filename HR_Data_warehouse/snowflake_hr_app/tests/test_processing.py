import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from snowflake_hr_app.processing.files import inspect_file
from snowflake_hr_app.processing.transform import (
    detect_dataset, infer_schema, normalized_record, normalized_record_with_audit,
    record_hash, validate_record,
)
from snowflake_hr_app.processing.pipeline import _duplicate_key, _safe_failure_detail, ensure_objects

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import main as api  # noqa: E402


def test_csv_preview_and_count(tmp_path: Path):
    path = tmp_path / "people.csv"
    pd.DataFrame([{"EmployeeNumber": "001", " Department ": " Sales "}]).to_csv(path, index=False)
    result = inspect_file(path, "csv")
    assert result["records"] == 1
    assert result["columns"] == ["EmployeeNumber", " Department "]


def test_pipeline_failure_detail_does_not_store_exception_contents():
    detail = _safe_failure_detail(ValueError("synthetic-secret-and-employee-value"))

    assert "ValueError" in detail
    assert "synthetic-secret-and-employee-value" not in detail


def test_json_array(tmp_path: Path):
    array_path = tmp_path / "people-array.json"
    array_path.write_text(json.dumps([{"employee_number": "E1"}, {"employee_number": "E2"}]), encoding="utf-8")
    assert inspect_file(array_path, "json")["records"] == 2


def test_json_lines(tmp_path: Path):
    lines_path = tmp_path / "people-lines.json"
    lines_path.write_text('{"employee_number":"E1"}\n{"employee_number":"E2"}\n', encoding="utf-8")
    assert inspect_file(lines_path, "json")["records"] == 2


def test_excel_preview(tmp_path: Path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "people.xlsx"
    pd.DataFrame([{"EmployeeNumber": "E1", "Department": "Sales"}]).to_excel(path, index=False)
    assert inspect_file(path, "xlsx")["records"] == 1


def test_parquet_batches(tmp_path: Path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "people.parquet"
    pd.DataFrame([{"EmployeeNumber": "E1", "Department": "Sales"}]).to_parquet(path, index=False)
    assert inspect_file(path, "parquet")["records"] == 1


def test_normalizes_without_losing_identifier_leading_zeroes():
    value = normalized_record({"EmployeeNumber": " 00123 ", "Department Name": " Sales ", "Age": "41"})
    assert value == {"employee_number": "00123", "department_name": "Sales", "age": 41}


def test_categorical_text_is_trimmed_and_lowercased_without_changing_raw_values():
    raw = {
        "Gender": " FEMALE ", "Employment Status": " Active ",
        "Department Name": " SALES ", "Job Title": "Senior Analyst",
        "Employment Type": " FULL-TIME ", "Location": " New York ",
        "EmployeeNumber": " 0007 ", "FirstName": " Ada ",
        "HireDate": "2025-01-02", "Comment": " Keep This Case ",
        "Empty Category": "   ",
    }
    schema = infer_schema([raw])

    cleaned = normalized_record(raw, schema)

    assert cleaned["gender"] == "Female"
    assert cleaned["employment_status"] == "Active"
    assert cleaned["department_name"] == "Sales"
    assert cleaned["job_title"] == "Senior Analyst"
    assert cleaned["employment_type"] == "Full-Time"
    assert cleaned["location"] == "New York"
    assert cleaned["employee_number"] == "0007"
    assert cleaned["first_name"] == "Ada"
    assert cleaned["hire_date"] == "2025-01-02"
    assert cleaned["comment"] == "Keep This Case"
    assert cleaned["empty_category"] is None
    assert raw["Gender"] == " FEMALE "
    assert raw["Department Name"] == " SALES "


@pytest.mark.parametrize("values,expected", [
    (["Female", "female", "FEMALE"], "Female"),
    (["Male", "male", "MALE"], "Male"),
    (["Others", "others", "OTHERS"], "Others"),
    (["Active", "active", "ACTIVE"], "Active"),
])
def test_normalized_category_variants_share_one_canonical_value(values, expected):
    records = [{"employment_status": value} for value in values]
    schema = infer_schema(records)
    cleaned = [normalized_record(row, schema)["employment_status"] for row in records]
    assert cleaned == [expected] * len(values)


def test_schema_inference_keeps_ids_as_strings_and_types_measures():
    sample = [{"employee_number": "001", "id": "CaseSensitive-A", "monthly_income": "5200", "hire_date": "2026-01-05"}]
    schema = infer_schema(sample)
    assert schema == {"employee_number": "STRING", "id": "STRING", "monthly_income": "INTEGER", "hire_date": "DATE"}
    assert normalized_record(sample[0], schema) == {
        "employee_number": "001", "id": "CaseSensitive-A", "monthly_income": 5200, "hire_date": "2026-01-05"
    }


def test_recognizes_employee_schema_and_rejects_missing_id():
    assert detect_dataset(["EmployeeNumber", "Department", "JobRole"]) == "employee"
    assert validate_record({"department": "Sales"}, "employee") == ["missing_employee_number"]


def test_duplicate_hash_is_stable():
    assert record_hash({"a": 1, "b": 2}) == record_hash({"b": 2, "a": 1})


def test_initialization_executes_only_complete_create_statements():
    class RecordingCursor:
        def __init__(self):
            self.statements = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, statement):
            self.statements.append(statement)

    class RecordingConnection:
        def __init__(self):
            self.recorded = RecordingCursor()

        def cursor(self):
            return self.recorded

    connection = RecordingConnection()
    ensure_objects(connection)
    statements = ["\n".join(line for line in statement.splitlines()
                            if not line.lstrip().startswith("--")).strip()
                  for statement in connection.recorded.statements]
    assert statements
    assert all(statement.startswith("CREATE TABLE IF NOT EXISTS ") for statement in statements)
    assert any("APP_TRANSFORMATION_AUDIT" in statement for statement in statements)


def test_string_cleaning_preserves_meaningful_punctuation_and_audits_changes():
    raw = {
        "Department": "  IT\u200b  ",
        "Job Title": " Customer   Support / R&D ",
        "First Name": "  Ana-Mar\u00eda O'Neil ",
        "Email": " Ana+hr@example.com ",
    }
    cleaned, audit = normalized_record_with_audit(raw, {
        "department": "STRING", "job_title": "STRING", "first_name": "STRING", "email": "STRING",
    })

    assert cleaned == {
        "department": "IT", "job_title": "Customer Support / R&D",
        "first_name": "Ana-Mar\u00eda O'Neil", "email": "Ana+hr@example.com",
    }
    assert raw["Department"] == "  IT\u200b  "
    department_audit = next(item for item in audit if item["column_name"] == "department")
    assert department_audit["original_value"] == "  IT\u200b  "
    assert department_audit["standardized_value"] == "IT"
    assert "removed_nonprinting_characters" in department_audit["transformation"]


def test_only_approved_category_aliases_are_corrected_and_uncertain_labels_flagged():
    schema = {"employment_status": "STRING", "department": "STRING"}
    corrected, corrected_audit = normalized_record_with_audit(
        {"employment_status": " Actve ", "department": " It "}, schema,
    )
    flagged, flagged_audit = normalized_record_with_audit(
        {"employment_status": "Actvie", "department": "Financx"}, schema,
    )

    assert corrected == {"employment_status": "Active", "department": "IT"}
    assert any(item["validation_status"] == "CORRECTED" for item in corrected_audit)
    # Single stray junk char on known department is now cleaned & audited.
    cleaned_dept, dept_audit = normalized_record_with_audit({"department": "Finan@ce"}, schema)
    assert cleaned_dept == {"department": "Finance"}
    assert any(item["validation_status"] == "CORRECTED" for item in dept_audit)
    # Low-confidence typos remain untouched (case-standardized only) and flagged REVIEW.
    assert flagged == {"employment_status": "Actvie", "department": "Financx"}
    assert {item["validation_status"] for item in flagged_audit} == {"REVIEW"}
    assert all(item["reason"] for item in flagged_audit)


def test_currency_and_percentage_measures_are_parsed_only_by_column_type():
    raw = {"Monthly Salary": "$1,234.50", "Attendance Rate": "87.5%", "Employee ID": "0012"}
    schema = infer_schema([raw])
    cleaned = normalized_record(raw, schema)

    assert schema == {"monthly_salary": "NUMBER", "attendance_rate": "NUMBER", "employee_id": "STRING"}
    assert cleaned == {"monthly_salary": 1234.5, "attendance_rate": 87.5, "employee_id": "0012"}


def test_later_invalid_value_in_inferred_numeric_column_is_rejected():
    schema = infer_schema([{"Age": "40"}])
    cleaned = normalized_record({"Age": "not-a-number"}, schema)

    assert validate_record(cleaned, "generic", schema) == ["invalid_numeric:age"]


def test_duplicate_identity_uses_roster_grain_only_for_employee_datasets():
    employee = {"employee_id": "E-1", "department": "sales"}
    attendance_a = {"employee_id": "E-1", "attendance_date": "2026-01-01", "status": "present"}
    attendance_b = {"employee_id": "E-1", "attendance_date": "2026-01-02", "status": "present"}

    assert _duplicate_key(employee, "employee", "hash-a") == ("employee", "e-1")
    assert _duplicate_key(attendance_a, "attendance", record_hash(attendance_a)) != _duplicate_key(
        attendance_b, "attendance", record_hash(attendance_b),
    )
    assert _duplicate_key(attendance_a, "attendance", record_hash(attendance_a)) == (
        "record", record_hash(attendance_a),
    )


def test_fastapi_application_exposes_upload_and_gold_analytics_routes():
    paths = set(api.app.openapi()["paths"])
    assert "/api/uploads" in paths
    assert "/api/analytics" in paths
    assert "/api/layers/{layer}" in paths


def test_mixed_salary_values_keep_numeric_schema_and_reject_bad_rows():
    rows = [{"salary": "\u20b975,000"}, {"salary": "65000"}, {"salary": "bad"}]
    schema = infer_schema(rows)
    assert schema["salary"] == "INTEGER"
    assert normalized_record(rows[0], schema)["salary"] == 75000
    bad = normalized_record(rows[2], schema)
    assert "invalid_salary" in validate_record(bad, "employee", schema)


def test_punctuation_only_department_is_rejected():
    assert "invalid_department" in validate_record(
        {"employee_id": "E1", "department": "???"}, "employee"
    )


def test_pipeline_date_parses_monthly_period_and_rejects_invalid_values():
    from datetime import date
    from processing.pipeline import _date

    assert _date("2026-11") == date(2026, 11, 1)
    assert _date("2026-01") == date(2026, 1, 1)
    assert _date("2026-11-15") == date(2026, 11, 15)
    assert _date("11/15/2026") == date(2026, 11, 15)
    assert _date("2026-13") is None
    assert _date("2026-00") is None
    assert _date("2026-1") is None
    assert _date("2026-11-bad") is None
    assert _date("not-a-date") is None


def test_gold_values_dataset_aware_date_mapping_and_no_substitutes():
    from datetime import date
    from processing.pipeline import _gold_values

    explicit_emp = {
        "employee_id": "E1",
        "snapshot_date": "2026-11-20",
        "attendance_period": "2026-10",
        "hire_date": "2020-05-01",
        "date_of_birth": "1990-02-03",
    }
    assert _gold_values(explicit_emp, "employee")["event_date"] == date(2026, 11, 20)

    period_emp = {
        "employee_id": "E2",
        "attendance_period": "2026-11",
        "hire_date": "2020-05-01",
        "date_of_birth": "1990-02-03",
    }
    period_fields = _gold_values(period_emp, "employee")
    assert period_fields["event_date"] == date(2026, 11, 1)
    assert period_fields["record"]["attendance_period"] == "2026-11"

    no_date_emp = {
        "employee_id": "E3",
        "hire_date": "2020-05-01",
        "date_of_birth": "1990-02-03",
    }
    assert _gold_values(no_date_emp, "employee")["event_date"] is None

    att = {"employee_id": "E4", "attendance_date": "2026-11-18", "attendance_period": "2026-10"}
    assert _gold_values(att, "attendance")["event_date"] == date(2026, 11, 18)

    leave = {"employee_id": "E5", "leave_date": "2026-11-19", "attendance_period": "2026-10"}
    assert _gold_values(leave, "leave")["event_date"] == date(2026, 11, 19)


def test_merge_gold_populates_dim_date_and_fact_snapshot_date_idempotently():
    from datetime import date
    from processing.pipeline import _merge_gold

    executed = []

    class FakeCursor:
        def execute(self, sql, params=()):
            executed.append((sql, list(params)))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeConnection:
        def __init__(self):
            self.commits = 0

        def cursor(self):
            return FakeCursor()

        def commit(self):
            self.commits += 1

    conn = FakeConnection()
    rows = [
        (1, {"employee_id": "E1", "department": "Engineering", "attendance_period": "2026-11"}),
        (2, {"employee_id": "E2", "department": "Engineering", "attendance_period": "2026-11"}),
    ]
    _merge_gold(conn, "batch-1", "hr.csv", "csv", "employee", rows)
    _merge_gold(conn, "batch-1", "hr.csv", "csv", "employee", rows)

    dim_date_calls = [(sql, params) for sql, params in executed if "APP_DIM_DATE" in sql]
    fact_calls = [(sql, params) for sql, params in executed if "APP_FACT_HR_RECORD" in sql]
    assert len(dim_date_calls) == 2
    assert dim_date_calls[0][1] == [date(2026, 11, 1)]
    assert "MERGE INTO WORKFORCE_HR_DW.GOLD.APP_DIM_DATE" in dim_date_calls[0][0]
    assert len(fact_calls) == 2
    assert date(2026, 11, 1) in fact_calls[0][1]
    assert '"attendance_period":"2026-11"' in fact_calls[0][1][-1]
