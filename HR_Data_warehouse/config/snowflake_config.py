import os
from pathlib import Path

import snowflake.connector
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

SNOWFLAKE_CONFIG = {
    "account": os.getenv("SNOWFLAKE_ACCOUNT"),
    "user": os.getenv("SNOWFLAKE_USER"),
    "authenticator": "OAUTH_AUTHORIZATION_CODE",
    "role": os.getenv("SNOWFLAKE_ROLE", "ACCOUNTADMIN"),
    "warehouse": os.getenv("SNOWFLAKE_WAREHOUSE", "HR_ETL_WH"),
    "database": os.getenv("SNOWFLAKE_DATABASE", "WORKFORCE_HR_DW"),
    "schema": os.getenv("SNOWFLAKE_SCHEMA", "BRONZE"),
}


def validate_snowflake_config():
    required = ["account", "user"]

    missing = [
        key for key in required
        if not SNOWFLAKE_CONFIG.get(key)
    ]

    if missing:
        raise ValueError(
            f"Missing Snowflake settings: {missing}"
        )


def get_snowflake_connection():
    validate_snowflake_config()

    return snowflake.connector.connect(
        **SNOWFLAKE_CONFIG
    )