from snowflake_hr_app.processing.transform import (
    detect_dataset,
    infer_schema,
    normalized_record,
    validate_record,
)


def test_dirty_hr_values_are_reported_by_field():
    source = {
        "EmployeeNumber": "E-101",
        "Department": "Sales",
        "WorkEmail": "not-an-email",
        "HireDate": "2026-02-31",
        "MonthlySalary": "-4500",
    }
    schema = infer_schema([source])
    clean = normalized_record(source, schema)

    assert validate_record(clean, "employee") == [
        "invalid_email",
        "invalid_date:hire_date",
        "invalid_salary",
    ]


def test_missing_employee_and_department_are_rejected():
    clean = normalized_record({"EmployeeNumber": "", "Department": ""})

    assert validate_record(clean, "employee") == [
        "missing_employee_number",
        "missing_department",
    ]


def test_placeholder_department_is_invalid():
    clean = normalized_record({"EmployeeNumber": "E-103", "Department": "unknown"})

    assert validate_record(clean, "employee") == ["invalid_department"]


def test_employee_values_without_optional_fields_remain_valid():
    clean = normalized_record({"EmployeeNumber": "E-102", "Department": "Research"})

    assert validate_record(clean, "employee") == []


def test_leave_dataset_is_recognized():
    assert detect_dataset(["EmployeeID", "LeaveDate", "LeaveType"]) == "leave"
