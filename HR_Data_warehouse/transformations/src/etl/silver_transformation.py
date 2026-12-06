import sys
from pathlib import Path

import psycopg2
from psycopg2.extras import execute_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config.db_config import DB_CONFIG, validate_db_config


SQL_FILE = (
    PROJECT_ROOT
    / "sql"
    / "silver"
    / "01_create_silver_table.sql"
)


INTEGER_FIELDS = {
    "employee_number": "EmployeeNumber",
    "age": "Age",
    "daily_rate": "DailyRate",
    "distance_from_home": "DistanceFromHome",
    "education": "Education",
    "environment_satisfaction": "EnvironmentSatisfaction",
    "hourly_rate": "HourlyRate",
    "job_involvement": "JobInvolvement",
    "job_level": "JobLevel",
    "job_satisfaction": "JobSatisfaction",
    "monthly_income": "MonthlyIncome",
    "monthly_rate": "MonthlyRate",
    "num_companies_worked": "NumCompaniesWorked",
    "percent_salary_hike": "PercentSalaryHike",
    "performance_rating": "PerformanceRating",
    "relationship_satisfaction": "RelationshipSatisfaction",
    "stock_option_level": "StockOptionLevel",
    "total_working_years": "TotalWorkingYears",
    "training_times_last_year": "TrainingTimesLastYear",
    "work_life_balance": "WorkLifeBalance",
    "years_at_company": "YearsAtCompany",
    "years_in_current_role": "YearsInCurrentRole",
    "years_since_last_promotion": "YearsSinceLastPromotion",
    "years_with_curr_manager": "YearsWithCurrManager",
}


TEXT_FIELDS = {
    "business_travel": "BusinessTravel",
    "department": "Department",
    "education_field": "EducationField",
    "gender": "Gender",
    "job_role": "JobRole",
    "marital_status": "MaritalStatus",
}


BOOLEAN_FIELDS = {
    "attrition": "Attrition",
    "overtime": "OverTime",
}


def convert_integer(value, field_name):
    """Convert a source value into an integer."""

    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"Invalid integer in {field_name}: {value}"
        )


def convert_boolean(value, field_name):
    """Convert Yes/No into True/False."""

    normalized = str(value).strip().lower()

    if normalized == "yes":
        return True

    if normalized == "no":
        return False

    raise ValueError(
        f"Invalid Yes/No value in {field_name}: {value}"
    )


def transform_record(bronze_row):
    """Convert one Bronze record into a structured Silver record."""

    (
        batch_id,
        source_file,
        source_row_number,
        row_hash,
        raw_data,
        ingested_at
    ) = bronze_row

    if not isinstance(raw_data, dict):
        raise ValueError(
            f"Invalid JSON data at source row {source_row_number}"
        )

    transformed = {
        "batch_id": batch_id,
        "source_file": source_file,
        "source_row_number": source_row_number,
        "snapshot_date": ingested_at.date(),
    }

    for target_field, source_field in INTEGER_FIELDS.items():
        transformed[target_field] = convert_integer(
            raw_data.get(source_field),
            source_field
        )

    for target_field, source_field in TEXT_FIELDS.items():
        value = raw_data.get(source_field)

        if value is None or not str(value).strip():
            raise ValueError(
                f"Missing text value in {source_field}, "
                f"source row {source_row_number}"
            )

        transformed[target_field] = str(value).strip()

    for target_field, source_field in BOOLEAN_FIELDS.items():
        transformed[target_field] = convert_boolean(
            raw_data.get(source_field),
            source_field
        )

    transformed["row_hash"] = row_hash

    return transformed


def create_silver_table(connection):
    """Create the Silver schema and table."""

    sql_script = SQL_FILE.read_text(encoding="utf-8")

    with connection.cursor() as cursor:
        cursor.execute(sql_script)

    connection.commit()


def read_latest_bronze_batch(connection):
    """Read records from the most recently ingested Bronze batch."""

    query = """
        SELECT
            batch_id,
            source_file,
            source_row_number,
            row_hash,
            raw_data,
            ingested_at
        FROM bronze.bronze_hr_employee
        WHERE batch_id = (
            SELECT batch_id
            FROM bronze.bronze_hr_employee
            GROUP BY batch_id
            ORDER BY MAX(ingested_at) DESC
            LIMIT 1
        )
        ORDER BY source_row_number;
    """

    with connection.cursor() as cursor:
        cursor.execute(query)
        return cursor.fetchall()


def load_silver_records(connection, records):
    """Insert transformed records into Silver."""

    columns = [
        "batch_id",
        "source_file",
        "source_row_number",
        "employee_number",
        "snapshot_date",
        "age",
        "attrition",
        "business_travel",
        "daily_rate",
        "department",
        "distance_from_home",
        "education",
        "education_field",
        "environment_satisfaction",
        "gender",
        "hourly_rate",
        "job_involvement",
        "job_level",
        "job_role",
        "job_satisfaction",
        "marital_status",
        "monthly_income",
        "monthly_rate",
        "num_companies_worked",
        "overtime",
        "percent_salary_hike",
        "performance_rating",
        "relationship_satisfaction",
        "stock_option_level",
        "total_working_years",
        "training_times_last_year",
        "work_life_balance",
        "years_at_company",
        "years_in_current_role",
        "years_since_last_promotion",
        "years_with_curr_manager",
        "row_hash",
    ]

    values = [
        tuple(record[column] for column in columns)
        for record in records
    ]

    insert_sql = f"""
        INSERT INTO silver.silver_hr_employee (
            {", ".join(columns)}
        )
        VALUES %s
        ON CONFLICT (batch_id, employee_number)
        DO NOTHING;
    """

    with connection.cursor() as cursor:
        execute_values(
            cursor,
            insert_sql,
            values,
            page_size=500
        )


def verify_silver_records(connection, batch_id):
    """Verify the number of records loaded for this batch."""

    query = """
        SELECT
            COUNT(*) AS total_records,
            COUNT(DISTINCT employee_number) AS unique_employees,
            COUNT(*) FILTER (WHERE attrition = TRUE) AS attrition_yes,
            COUNT(*) FILTER (WHERE attrition = FALSE) AS attrition_no
        FROM silver.silver_hr_employee
        WHERE batch_id = %s;
    """

    with connection.cursor() as cursor:
        cursor.execute(query, (batch_id,))
        return cursor.fetchone()


def run_silver_transformation():

    connection = None

    try:
        validate_db_config()

        print("=" * 60)
        print("WORKFORCE HR - SILVER DATA TRANSFORMATION")
        print("=" * 60)

        connection = psycopg2.connect(**DB_CONFIG)

        create_silver_table(connection)

        bronze_rows = read_latest_bronze_batch(connection)

        if not bronze_rows:
            raise RuntimeError("No Bronze records found.")

        print(f"\nBronze records read: {len(bronze_rows)}")

        silver_records = [
            transform_record(row)
            for row in bronze_rows
        ]

        print(f"Records transformed: {len(silver_records)}")

        batch_id = silver_records[0]["batch_id"]

        load_silver_records(connection, silver_records)

        connection.commit()

        (
            total_records,
            unique_employees,
            attrition_yes,
            attrition_no
        ) = verify_silver_records(connection, batch_id)

        print(f"\nBatch ID: {batch_id}")
        print(f"Verified Silver records: {total_records}")
        print(f"Unique employees: {unique_employees}")
        print(f"Attrition Yes: {attrition_yes}")
        print(f"Attrition No: {attrition_no}")

        if total_records != len(bronze_rows):
            raise RuntimeError(
                "Silver record count does not match Bronze batch."
            )

        if unique_employees != total_records:
            raise RuntimeError(
                "Duplicate employee numbers detected in Silver."
            )

        print("\nRESULT: SILVER TRANSFORMATION SUCCESSFUL")
        print("=" * 60)

    except Exception as error:

        if connection:
            connection.rollback()

        print(f"\nSILVER TRANSFORMATION FAILED: {error}")
        sys.exit(1)

    finally:
        if connection:
            connection.close()


if __name__ == "__main__":
    run_silver_transformation()