
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.snowflake_config import get_snowflake_connection


def test_connection():
    connection = None

    try:
        connection = get_snowflake_connection()

        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                CURRENT_ACCOUNT(),
                CURRENT_USER(),
                CURRENT_DATABASE(),
                CURRENT_SCHEMA(),
                CURRENT_WAREHOUSE()
        """)

        result = cursor.fetchone()

        print("Snowflake connection successful!")
        print("Account:", result[0])
        print("User:", result[1])
        print("Database:", result[2])
        print("Schema:", result[3])
        print("Warehouse:", result[4])

        cursor.close()

    except Exception as error:
        print("Snowflake connection failed!")
        print(type(error).__name__, error)

    finally:
        if connection:
            connection.close()


if __name__ == "__main__":
    test_connection()
