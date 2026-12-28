
import json
import psycopg2

from config.db_config import DB_CONFIG
from config.snowflake_config import get_snowflake_connection


BATCH_SIZE = 250

TABLES = [
    {
        "source": "bronze.bronze_hr_employee",
        "target": "WORKFORCE_HR_DW.BRONZE.BRONZE_HR_EMPLOYEE",
        "columns": [
            "BRONZE_ID", "BATCH_ID", "SOURCE_FILE",
            "SOURCE_ROW_NUMBER", "EMPLOYEE_NUMBER",
            "ROW_HASH", "RAW_DATA", "INGESTED_AT"
        ],
        "select": """
            SELECT bronze_id, batch_id, source_file,
                   source_row_number, employee_number,
                   row_hash, raw_data, ingested_at
            FROM bronze.bronze_hr_employee
            ORDER BY bronze_id
        """,
        "types": [
            "NUMBER(38,0)", "VARCHAR(36)", "VARCHAR(255)",
            "NUMBER(10,0)", "VARCHAR(50)", "VARCHAR(64)",
            "VARIANT", "TIMESTAMP_TZ"
        ],
        "json_index": 6,
        "timestamp_index": 7,
    },
    {
        "source": "bronze.bronze_hr_attendance",
        "target": "WORKFORCE_HR_DW.BRONZE.BRONZE_HR_ATTENDANCE",
        "columns": [
            "BRONZE_ATTENDANCE_ID", "BATCH_ID", "SOURCE_FILE",
            "SOURCE_ROW_NUMBER", "EMPLOYEE_NUMBER",
            "ATTENDANCE_DATE", "ROW_HASH", "RAW_DATA",
            "INGESTED_AT"
        ],
        "select": """
            SELECT bronze_attendance_id, batch_id, source_file,
                   source_row_number, employee_number,
                   attendance_date, row_hash, raw_data, ingested_at
            FROM bronze.bronze_hr_attendance
            ORDER BY bronze_attendance_id
        """,
        "types": [
            "NUMBER(38,0)", "VARCHAR(36)", "VARCHAR(255)",
            "NUMBER(10,0)", "VARCHAR(50)", "DATE",
            "VARCHAR(64)", "VARIANT", "TIMESTAMP_TZ"
        ],
        "json_index": 7,
        "timestamp_index": 8,
    },
]


def convert_row(row, config):
    values = list(row)

    # UUID to string
    values[1] = str(values[1])

    # JSONB to JSON string
    json_index = config["json_index"]
    values[json_index] = json.dumps(
        values[json_index],
        ensure_ascii=False,
        default=str
    )

    # Timezone-aware timestamp to ISO format
    timestamp_index = config["timestamp_index"]
    values[timestamp_index] = values[timestamp_index].isoformat()

    return values


def build_merge_sql(config, batch_length):
    columns = config["columns"]
    types = config["types"]

    select_parts = []

    for _ in range(batch_length):
        fields = []

        for column, data_type in zip(columns, types):
            if data_type == "VARIANT":
                fields.append("%s::VARCHAR AS RAW_JSON")
                fields[-1] = "PARSE_JSON(%s) AS RAW_DATA"
            elif data_type == "TIMESTAMP_TZ":
                fields.append("TO_TIMESTAMP_TZ(%s) AS INGESTED_AT")
            else:
                fields.append(f"%s::{data_type} AS {column}")

        select_parts.append("SELECT " + ", ".join(fields))

    source_sql = "\nUNION ALL\n".join(select_parts)

    insert_columns = ", ".join(columns)
    source_values = ", ".join(f"src.{column}" for column in columns)

    return f"""
        MERGE INTO {config["target"]} AS tgt
        USING (
            {source_sql}
        ) AS src
        ON tgt.BATCH_ID = src.BATCH_ID
        AND tgt.SOURCE_ROW_NUMBER = src.SOURCE_ROW_NUMBER
        WHEN NOT MATCHED THEN
            INSERT ({insert_columns})
            VALUES ({source_values})
    """


def migrate_table(pg_cursor, sf_conn, config):
    print(f"\nStarting: {config['source']}")

    pg_cursor.execute(config["select"])

    sf_cursor = sf_conn.cursor()
    total_processed = 0

    try:
        while True:
            rows = pg_cursor.fetchmany(BATCH_SIZE)

            if not rows:
                break

            converted_rows = [
                convert_row(row, config) for row in rows
            ]

            sql = build_merge_sql(config, len(converted_rows))

            parameters = [
                value
                for row in converted_rows
                for value in row
            ]

            sf_cursor.execute("BEGIN")

            try:
                sf_cursor.execute(sql, parameters)
                sf_conn.commit()
            except Exception:
                sf_conn.rollback()
                raise

            total_processed += len(rows)
            print(f"Processed: {total_processed} source rows")

    finally:
        sf_cursor.close()

    print(f"Completed: {config['source']}")


def main():
    pg_conn = None
    sf_conn = None

    try:
        print("Connecting to PostgreSQL...")
        pg_conn = psycopg2.connect(**DB_CONFIG)

        print("Connecting to Snowflake...")
        sf_conn = get_snowflake_connection()

        pg_cursor = pg_conn.cursor()

        try:
            for config in TABLES:
                migrate_table(pg_cursor, sf_conn, config)
        finally:
            pg_cursor.close()

        print("\n--- FINAL ROW COUNTS ---")

        sf_cursor = sf_conn.cursor()

        try:
            for config in TABLES:
                sf_cursor.execute(
                    f"SELECT COUNT(*) FROM {config['target']}"
                )
                count = sf_cursor.fetchone()[0]
                print(f"{config['target']}: {count:,} rows")
        finally:
            sf_cursor.close()

        print("\nMigration completed successfully!")

    except Exception as error:
        print("\nMigration failed.")
        print(f"Error: {error}")
        raise

    finally:
        if pg_conn:
            pg_conn.close()

        if sf_conn:
            sf_conn.close()


if __name__ == "__main__":
    main()
