import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from snowflake_hr_app.processing.files import inspect_file
from snowflake_hr_app.processing.transform import detect_dataset, infer_schema, normalized_record, record_hash, validate_record

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import main as api  # noqa: E402


def test_csv_preview_and_count(tmp_path: Path):
    path = tmp_path / "people.csv"
    pd.DataFrame([{"EmployeeNumber": "001", " Department ": " Sales "}]).to_csv(path, index=False)
    result = inspect_file(path, "csv")
    assert result["records"] == 1
    assert result["columns"] == ["EmployeeNumber", " Department "]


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


def test_schema_inference_keeps_ids_as_strings_and_types_measures():
    sample = [{"employee_number": "001", "monthly_income": "5200", "hire_date": "2026-01-05"}]
    schema = infer_schema(sample)
    assert schema == {"employee_number": "STRING", "monthly_income": "INTEGER", "hire_date": "DATE"}
    assert normalized_record(sample[0], schema) == {
        "employee_number": "001", "monthly_income": 5200, "hire_date": "2026-01-05"
    }


def test_recognizes_employee_schema_and_rejects_missing_id():
    assert detect_dataset(["EmployeeNumber", "Department", "JobRole"]) == "employee"
    assert validate_record({"department": "Sales"}, "employee") == ["missing_employee_number"]


def test_duplicate_hash_is_stable():
    assert record_hash({"a": 1, "b": 2}) == record_hash({"b": 2, "a": 1})


def test_fastapi_application_exposes_upload_and_gold_analytics_routes():
    paths = {route.path for route in api.app.routes}
    assert "/api/uploads" in paths
    assert "/api/analytics" in paths
    assert "/api/layers/{layer}" in paths
