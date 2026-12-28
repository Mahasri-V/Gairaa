
import os
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SOURCE_FILE = (
    PROJECT_ROOT
    / "data"
    / "source"
    / "WA_Fn-UseC_-HR-Employee-Attrition.csv.csv"
)
SOURCE_FILE = Path(
    os.environ.get("HR_EMPLOYEE_SOURCE_FILE", DEFAULT_SOURCE_FILE)
)

EXPECTED_COLUMNS = [
    "Age", "Attrition", "BusinessTravel", "DailyRate",
    "Department", "DistanceFromHome", "Education",
    "EducationField", "EmployeeCount", "EmployeeNumber",
    "EnvironmentSatisfaction", "Gender", "HourlyRate",
    "JobInvolvement", "JobLevel", "JobRole", "JobSatisfaction",
    "MaritalStatus", "MonthlyIncome", "MonthlyRate",
    "NumCompaniesWorked", "Over18", "OverTime",
    "PercentSalaryHike", "PerformanceRating",
    "RelationshipSatisfaction", "StandardHours",
    "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "WorkLifeBalance",
    "YearsAtCompany", "YearsInCurrentRole",
    "YearsSinceLastPromotion", "YearsWithCurrManager"
]


def validate_source():
    print("=" * 60)
    print("WORKFORCE HR - SOURCE DATA VALIDATION")
    print("=" * 60)

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Source CSV not found: {SOURCE_FILE}"
        )

    print(f"\nSource file: {SOURCE_FILE.name}")

    df = pd.read_csv(SOURCE_FILE)

    print("\n[1] DATASET INFORMATION")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    print("\n[2] SCHEMA VALIDATION")
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    unexpected_columns = sorted(set(df.columns) - set(EXPECTED_COLUMNS))

    print(f"Missing columns: {missing_columns}")
    print(f"Unexpected columns: {unexpected_columns}")

    if missing_columns or unexpected_columns:
        raise ValueError("Source schema does not match the expected schema.")

    print("Schema validation passed.")

    print("\n[3] MISSING VALUE CHECK")
    missing_values = df.isna().sum()
    total_missing = int(missing_values.sum())

    print(f"Total missing values: {total_missing}")

    if total_missing:
        print(missing_values[missing_values > 0])

    print("\n[4] DUPLICATE CHECK")
    duplicate_rows = int(df.duplicated().sum())
    duplicate_employee_numbers = int(
        df["EmployeeNumber"].duplicated().sum()
    )

    print(f"Duplicate rows: {duplicate_rows}")
    print(f"Duplicate EmployeeNumber values: {duplicate_employee_numbers}")

    print("\n[5] EMPLOYEE KEY CHECK")
    null_employee_numbers = int(df["EmployeeNumber"].isna().sum())
    unique_employee_numbers = int(df["EmployeeNumber"].nunique())

    print(f"Unique employees: {unique_employee_numbers}")
    print(f"Null EmployeeNumber values: {null_employee_numbers}")

    print("\n[6] ATTRITION CHECK")
    print(df["Attrition"].value_counts(dropna=False))

    invalid_attrition = sorted(
        set(df["Attrition"].dropna().unique()) - {"Yes", "No"}
    )
    print(f"Invalid Attrition values: {invalid_attrition}")

    print("\n[7] DEPARTMENT DISTRIBUTION")
    print(df["Department"].value_counts(dropna=False))

    print("\n[8] CONSTANT COLUMN CHECK")
    constant_columns = [
        column
        for column in df.columns
        if df[column].nunique(dropna=False) <= 1
    ]
    print(f"Constant columns: {constant_columns}")

    checks = {
        "no_duplicate_rows": duplicate_rows == 0,
        "unique_employee_numbers": duplicate_employee_numbers == 0,
        "no_null_employee_numbers": null_employee_numbers == 0,
        "valid_attrition_values": len(invalid_attrition) == 0,
        "no_missing_values": total_missing == 0,
    }

    print("\n[9] VALIDATION SUMMARY")
    for check, passed in checks.items():
        print(f"{check}: {'PASS' if passed else 'FAIL'}")

    if not all(checks.values()):
        raise ValueError("Source data validation failed.")

    print("\nRESULT: SOURCE VALIDATION PASSED")
    print("=" * 60)


if __name__ == "__main__":
    try:
        validate_source()
    except Exception as error:
        print(f"\nVALIDATION ERROR: {error}")
        sys.exit(1)
