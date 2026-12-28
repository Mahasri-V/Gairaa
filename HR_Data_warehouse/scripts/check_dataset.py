
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Dataset location
file_path = PROJECT_ROOT / "data/source/WA_Fn-UseC_-HR-Employee-Attrition.csv.csv"

print("\n========== IBM HR DATASET VALIDATION ==========")

# 1. Check whether the file exists
if not file_path.exists():
    raise FileNotFoundError(f"Dataset not found: {file_path}")

# 2. Load dataset
df = pd.read_csv(file_path)

# 3. Dataset dimensions
print("\n1. DATASET OVERVIEW")
print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

# 4. Column names
print("\n2. COLUMN NAMES")
for column in df.columns:
    print("-", column)

# 5. Data types
print("\n3. DATA TYPES")
print(df.dtypes)

# 6. Missing values
print("\n4. MISSING VALUE ANALYSIS")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.any() else "No missing values")
print("Total Missing Values:", missing.sum())

# 7. Duplicate records
print("\n5. DUPLICATE ANALYSIS")
print("Duplicate Rows:", df.duplicated().sum())

# 8. Employee identifier validation
print("\n6. EMPLOYEE ID VALIDATION")
print("Unique Employee Numbers:", df["EmployeeNumber"].nunique())
print("Duplicate Employee Numbers:", df["EmployeeNumber"].duplicated().sum())
print("Employee Number Nulls:", df["EmployeeNumber"].isnull().sum())

# 9. Categorical column analysis
print("\n7. CATEGORICAL DATA")
for column in ["Department", "JobRole", "Gender", "Attrition"]:
    print(f"\n{column}:")
    print(df[column].value_counts())

# 10. Numeric summary
print("\n8. NUMERIC DATA SUMMARY")
print(df.describe().to_string())

# 11. Constant columns
print("\n9. CONSTANT COLUMN CHECK")
constant_columns = [
    col for col in df.columns if df[col].nunique(dropna=False) <= 1
]
print(constant_columns if constant_columns else "No constant columns")

# 12. First five records
print("\n10. FIRST FIVE RECORDS")
print(df.head().to_string(index=False))

# 13. Validation summary
print("\n========== VALIDATION SUMMARY ==========")
print("File Exists: YES")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Rows:", df.duplicated().sum())
print("Unique Employee IDs:", df["EmployeeNumber"].nunique())

print("\n========== VALIDATION COMPLETED ==========")
