
import hashlib
import json

from datetime import date, datetime


# Attributes tracked using SCD Type 2.
SCD2_FIELDS = {
    "marital_status",
    "business_travel",
    "overtime",
    "department_sk",
    "job_sk",
    "education_sk",
}

# Attributes corrected using SCD Type 1.
SCD1_FIELDS = {
    "age",
    "gender",
}


def apply_scd_type1(
    connection,
    employee_number,
    changes=None,
    new_note=None
):
    """
    SCD Type 1:
    Overwrite approved attributes across all employee versions.
    Previous values are not preserved.
    """

    changes = changes or {}

    invalid_fields = set(changes) - SCD1_FIELDS

    if invalid_fields:
        raise ValueError(
            f"Unsupported SCD Type 1 fields: {invalid_fields}"
        )

    if not changes and new_note is None:
        raise ValueError(
            "Provide at least one SCD1 correction or new_note."
        )

    assignments = []
    values = []

    for field, value in changes.items():

        if field == "age":
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError("age must be an integer.")

            if not 18 <= value <= 100:
                raise ValueError("age must be between 18 and 100.")

        if field == "gender" and value not in {
            "Male", "Female"
        }:
            raise ValueError("Invalid gender value.")

        assignments.append(f"{field} = %s")
        values.append(value)

    if new_note is not None:
        assignments.append("data_quality_note = %s")
        values.append(new_note)

    assignments.append("updated_at = CURRENT_TIMESTAMP")

    query = f"""
        UPDATE gold.dim_employee
        SET {", ".join(assignments)}
        WHERE employee_number = %s;
    """

    values.append(employee_number)

    with connection.cursor() as cursor:
        cursor.execute(query, tuple(values))

        if cursor.rowcount == 0:
            raise ValueError(
                f"Employee {employee_number} was not found."
            )

        return cursor.rowcount


def _create_source_hash(record):
    """Generate a stable hash for an employee version."""

    payload = {
        key: str(value)
        for key, value in record.items()
    }

    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            default=str
        ).encode("utf-8")
    ).hexdigest()


def apply_scd_type2(
    connection,
    employee_number,
    change_date,
    changes,
    source_row_hash=None
):
    """
    SCD Type 2 with backdated change support.

    Behaviour:
    1. Find the employee version valid on change_date.
    2. If change_date equals its start date, correct that version.
    3. If change_date falls inside its date range, split that version.
    4. Preserve all versions outside the affected date range.

    The caller controls transaction commit/rollback.
    """

    if not isinstance(change_date, date) or isinstance(
        change_date, datetime
    ):
        raise TypeError("change_date must be a date.")

    if not changes:
        raise ValueError("No SCD Type 2 changes supplied.")

    invalid_fields = set(changes) - SCD2_FIELDS

    if invalid_fields:
        raise ValueError(
            f"Unsupported SCD Type 2 fields: {invalid_fields}"
        )

    select_query = """
        SELECT
            employee_sk,
            employee_number,
            age,
            gender,
            marital_status,
            business_travel,
            overtime,
            department_sk,
            job_sk,
            education_sk,
            data_quality_note,
            source_row_hash,
            effective_start_date,
            effective_end_date,
            is_current
        FROM gold.dim_employee
        WHERE employee_number = %s
        ORDER BY effective_start_date
        FOR UPDATE;
    """

    with connection.cursor() as cursor:

        # Lock the employee's complete version history.
        cursor.execute(select_query, (employee_number,))
        results = cursor.fetchall()

        if not results:
            raise ValueError(
                f"Employee {employee_number} was not found."
            )

        fields = [
            description[0]
            for description in cursor.description
        ]

        versions = [
            dict(zip(fields, row))
            for row in results
        ]

        # Find the version that was valid on the supplied date.
        matching_versions = [
            version
            for version in versions
            if (
                version["effective_start_date"] <= change_date
                <= version["effective_end_date"]
            )
        ]

        if not matching_versions:
            earliest_start = min(
                version["effective_start_date"]
                for version in versions
            )

            raise ValueError(
                f"No employee version covers {change_date}. "
                f"The earliest available history starts on "
                f"{earliest_start}. Cannot safely infer earlier history."
            )

        if len(matching_versions) != 1:
            raise RuntimeError(
                "Overlapping employee effective-date intervals detected."
            )

        current_version = matching_versions[0]
        old_employee_sk = current_version["employee_sk"]

        # Detect only attributes that actually changed.
        actual_changes = {
            field: value
            for field, value in changes.items()
            if current_version[field] != value
        }

        if not actual_changes:
            raise ValueError(
                "No actual attribute changes detected."
            )

        new_record = {
            "employee_number": current_version["employee_number"],
            "age": current_version["age"],
            "gender": current_version["gender"],
            "marital_status": current_version["marital_status"],
            "business_travel": current_version["business_travel"],
            "overtime": current_version["overtime"],
            "department_sk": current_version["department_sk"],
            "job_sk": current_version["job_sk"],
            "education_sk": current_version["education_sk"],
            "data_quality_note": current_version["data_quality_note"],
        }

        new_record.update(actual_changes)

        if source_row_hash is None:
            source_row_hash = _create_source_hash(new_record)

        # Case 1:
        # The backdated change falls exactly on an existing
        # version's start date. Correct that version in place.
        if change_date == current_version["effective_start_date"]:

            assignments = [
                f"{field} = %s"
                for field in actual_changes
            ]

            values = [
                actual_changes[field]
                for field in actual_changes
            ]

            assignments.extend([
                "source_row_hash = %s",
                "updated_at = CURRENT_TIMESTAMP"
            ])

            values.append(source_row_hash)
            values.append(old_employee_sk)

            update_query = f"""
                UPDATE gold.dim_employee
                SET {", ".join(assignments)}
                WHERE employee_sk = %s;
            """

            cursor.execute(update_query, tuple(values))

            if cursor.rowcount != 1:
                raise RuntimeError(
                    "Failed to correct the existing employee version."
                )

            return old_employee_sk, old_employee_sk

        # Case 2:
        # The change falls inside an existing version.
        # Close the old interval one day before the change.
        previous_end_date = change_date.fromordinal(
            change_date.toordinal() - 1
        )

        cursor.execute(
            """
            UPDATE gold.dim_employee
            SET effective_end_date = %s,
                is_current = FALSE,
                updated_at = CURRENT_TIMESTAMP
            WHERE employee_sk = %s;
            """,
            (previous_end_date, old_employee_sk)
        )

        if cursor.rowcount != 1:
            raise RuntimeError(
                "Failed to split the existing employee version."
            )

        # Insert the new version for the remaining interval.
        # If the affected version was current, the new version
        # remains current. Otherwise, it remains historical.
        insert_query = """
            INSERT INTO gold.dim_employee (
                employee_number,
                age,
                gender,
                marital_status,
                business_travel,
                overtime,
                department_sk,
                job_sk,
                education_sk,
                data_quality_note,
                effective_start_date,
                effective_end_date,
                is_current,
                source_row_hash,
                updated_at
            )
            VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s,
                CURRENT_TIMESTAMP
            )
            RETURNING employee_sk;
        """

        cursor.execute(
            insert_query,
            (
                new_record["employee_number"],
                new_record["age"],
                new_record["gender"],
                new_record["marital_status"],
                new_record["business_travel"],
                new_record["overtime"],
                new_record["department_sk"],
                new_record["job_sk"],
                new_record["education_sk"],
                new_record["data_quality_note"],
                change_date,
                current_version["effective_end_date"],
                current_version["is_current"],
                source_row_hash,
            )
        )

        new_employee_sk = cursor.fetchone()[0]

        return old_employee_sk, new_employee_sk
