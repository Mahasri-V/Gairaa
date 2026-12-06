

import hashlib
import json

from datetime import date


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
    Overwrite approved business attributes across all
    employee versions without creating a new version.

    Operational data-quality notes can also be updated.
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


def apply_scd_type2(
    connection,
    employee_number,
    change_date,
    changes,
    source_row_hash=None
):
    """
    SCD Type 2:
    Close the previous employee version and insert
    a new version with a new surrogate key.

    The caller controls transaction commit/rollback.
    """

    if not isinstance(change_date, date):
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
            effective_start_date
        FROM gold.dim_employee
        WHERE employee_number = %s
          AND is_current = TRUE
        FOR UPDATE;
    """

    with connection.cursor() as cursor:

        cursor.execute(select_query, (employee_number,))
        result = cursor.fetchone()

        if result is None:
            raise ValueError(
                f"No current version found for employee "
                f"{employee_number}."
            )

        fields = [
            description[0]
            for description in cursor.description
        ]

        current = dict(zip(fields, result))

        old_employee_sk = current["employee_sk"]

        if change_date <= current["effective_start_date"]:
            raise ValueError(
                "Change date must be later than the current "
                "version's effective start date."
            )

        actual_changes = {
            field: value
            for field, value in changes.items()
            if current[field] != value
        }

        if not actual_changes:
            raise ValueError(
                "No actual attribute changes detected."
            )

        cursor.execute(
            """
            UPDATE gold.dim_employee
            SET effective_end_date = %s - 1,
                is_current = FALSE,
                updated_at = CURRENT_TIMESTAMP
            WHERE employee_sk = %s
              AND is_current = TRUE;
            """,
            (change_date, old_employee_sk)
        )

        if cursor.rowcount != 1:
            raise RuntimeError(
                "Failed to close exactly one current employee version."
            )

        new_record = {
            "employee_number": current["employee_number"],
            "age": current["age"],
            "gender": current["gender"],
            "marital_status": current["marital_status"],
            "business_travel": current["business_travel"],
            "overtime": current["overtime"],
            "department_sk": current["department_sk"],
            "job_sk": current["job_sk"],
            "education_sk": current["education_sk"],
            "data_quality_note": current["data_quality_note"],
        }

        new_record.update(actual_changes)

        if source_row_hash is None:
            hash_payload = {
                key: str(value)
                for key, value in new_record.items()
            }

            source_row_hash = hashlib.sha256(
                json.dumps(
                    hash_payload,
                    sort_keys=True
                ).encode("utf-8")
            ).hexdigest()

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
                %s, DATE '9999-12-31',
                TRUE, %s, CURRENT_TIMESTAMP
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
                source_row_hash,
            )
        )

        new_employee_sk = cursor.fetchone()[0]

        return old_employee_sk, new_employee_sk
