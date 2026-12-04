import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi import HTTPException


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "ui" / "backend"
sys.path.insert(0, str(BACKEND_DIR))

import main  # noqa: E402


def valid_employee_row():
    row = {column: "1" for column in main.EMPLOYEE_COLUMNS}
    row.update(
        {
            "Attrition": "No",
            "BusinessTravel": "Travel_Rarely",
            "Department": "Sales",
            "EducationField": "Life Sciences",
            "EmployeeNumber": "10001",
            "Gender": "Female",
            "JobRole": "Sales Executive",
            "MaritalStatus": "Single",
            "Over18": "Y",
            "OverTime": "No",
            "MonthlyIncome": "5000",
        }
    )
    return row


def test_normalizes_supported_employee_csv(tmp_path, monkeypatch):
    source = tmp_path / "employee.csv"
    pd.DataFrame([valid_employee_row()]).to_csv(source, index=False)
    monkeypatch.setattr(main, "TRANSFORMATIONS_DIR", tmp_path / "transformations")

    source_type, staged_path = main._normalize_uploaded_file(source, "test-batch")

    assert source_type == "employee"
    assert staged_path.is_file()
    assert staged_path.parent == tmp_path / "transformations" / "data" / "source" / "uploads"
    staged = pd.read_csv(staged_path, dtype=str)
    assert staged.loc[0, "EmployeeNumber"] == "10001"


def test_rejects_csv_with_unsupported_columns(tmp_path):
    source = tmp_path / "unsupported.csv"
    source.write_text("employee_id,name\n1,Example\n", encoding="utf-8")

    with pytest.raises(HTTPException) as error:
        main._normalize_uploaded_file(source, "invalid-batch")

    assert error.value.status_code == 422
    assert "columns do not match" in error.value.detail


def test_rejects_duplicate_employee_numbers(tmp_path):
    source = tmp_path / "duplicates.csv"
    row = valid_employee_row()
    pd.DataFrame([row, row]).to_csv(source, index=False)

    with pytest.raises(HTTPException) as error:
        main._normalize_uploaded_file(source, "duplicate-batch")

    assert error.value.status_code == 422
    assert "must be unique" in error.value.detail
