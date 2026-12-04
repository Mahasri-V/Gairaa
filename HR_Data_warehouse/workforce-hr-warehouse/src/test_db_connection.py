
import sys
from pathlib import Path

import psycopg2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.db_config import DB_CONFIG, validate_db_config


def test_database_connection():
    connection = None

    try:
        validate_db_config()

        print("=" * 55)
        print("WORKFORCE HR - POSTGRESQL CONNECTION TEST")
        print("=" * 55)

        connection = psycopg2.connect(**DB_CONFIG)

        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                current_database(),
                current_user,
                version();
        """)

        database, user, version = cursor.fetchone()

        print(f"\nDatabase: {database}")
        print(f"User: {user}")
        print(f"PostgreSQL version: {version.split(',')[0]}")

        cursor.close()

        print("\nRESULT: DATABASE CONNECTION SUCCESSFUL")

    except Exception as error:
        print(f"\nDATABASE CONNECTION FAILED: {error}")
        sys.exit(1)

    finally:
        if connection:
            connection.close()


if __name__ == "__main__":
    test_database_connection()
