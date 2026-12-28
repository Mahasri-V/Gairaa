
import csv
import random
from pathlib import Path
from datetime import date, timedelta
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMPLOYEE_FILE = (
    PROJECT_ROOT
    / "data"
    / "source"
    / "WA_Fn-UseC_-HR-Employee-Attrition.csv.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "source"
    / "synthetic"
    / "attendance_dec_2026_jan_2027.csv"
)

START_DATE = date(2026, 12, 4)
END_DATE = date(2027, 1, 1)
RANDOM_SEED = 42


def get_employee_numbers():
    with open(EMPLOYEE_FILE, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        employee_numbers = [
            row["EmployeeNumber"].strip()
            for row in reader
            if row["EmployeeNumber"].strip()
        ]

    if not employee_numbers:
        raise ValueError("No employee records found.")

    if len(employee_numbers) != len(set(employee_numbers)):
        raise ValueError("Duplicate employee numbers found.")

    return employee_numbers


def get_working_dates():
    dates = []
    current_date = START_DATE

    while current_date <= END_DATE:
        # Monday = 0, Sunday = 6
        if current_date.weekday() < 5:
            dates.append(current_date)

        current_date += timedelta(days=1)

    return dates


def generate_attendance():
    random.seed(RANDOM_SEED)

    employees = get_employee_numbers()
    working_dates = get_working_dates()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    status_counts = Counter()
    total_records = 0

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        fieldnames = [
            "employee_number",
            "attendance_date",
            "attendance_status",
            "work_hours",
            "overtime_hours",
            "record_type"
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for employee_number in employees:
            for attendance_date in working_dates:

                value = random.random()

                if value < 0.92:
                    status = "PRESENT"
                    work_hours = 8.0
                    overtime_hours = random.choice(
                        [0.0, 0.0, 0.0, 0.5, 1.0, 2.0]
                    )

                elif value < 0.96:
                    status = "ABSENT"
                    work_hours = 0.0
                    overtime_hours = 0.0

                else:
                    status = "LEAVE"
                    work_hours = 0.0
                    overtime_hours = 0.0

                writer.writerow({
                    "employee_number": employee_number,
                    "attendance_date": attendance_date.isoformat(),
                    "attendance_status": status,
                    "work_hours": work_hours,
                    "overtime_hours": overtime_hours,
                    "record_type": "SYNTHETIC"
                })

                status_counts[status] += 1
                total_records += 1

    expected_records = len(employees) * len(working_dates)

    print("=" * 60)
    print("SYNTHETIC ATTENDANCE DATA GENERATION")
    print("=" * 60)

    print(f"Employees: {len(employees)}")
    print(f"Working days: {len(working_dates)}")
    print(f"Start date: {START_DATE}")
    print(f"End date: {END_DATE}")
    print(f"Expected records: {expected_records}")
    print(f"Generated records: {total_records}")

    print("\nAttendance distribution:")
    for status, count in sorted(status_counts.items()):
        print(f"{status}: {count}")

    print(f"\nOutput file: {OUTPUT_FILE}")

    if total_records != expected_records:
        raise RuntimeError("Attendance record count mismatch.")

    print("\nRESULT: ATTENDANCE DATA GENERATED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    generate_attendance()
