"""Snowflake connection factory isolated from the legacy configuration."""

import os
import sys
from pathlib import Path

import snowflake.connector
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = REPO_ROOT / "snowflake_hr_app"
load_dotenv(APP_ROOT / ".env")
LEGACY_CONFIG_ROOT = REPO_ROOT / "workforce-hr-warehouse"
if str(LEGACY_CONFIG_ROOT) not in sys.path:
    sys.path.insert(0, str(LEGACY_CONFIG_ROOT))


def connect():
    """Use an app service token when configured, otherwise the existing local OAuth setup."""
    token = os.getenv("SNOWFLAKE_APP_TOKEN")
    if token:
        from config.snowflake_config import SNOWFLAKE_CONFIG

        config = dict(SNOWFLAKE_CONFIG)
        config.pop("authenticator", None)
        config["authenticator"] = os.getenv(
            "SNOWFLAKE_APP_AUTHENTICATOR", "PROGRAMMATIC_ACCESS_TOKEN"
        )
        config["token"] = token
        return snowflake.connector.connect(**config)

    from config.snowflake_config import get_snowflake_connection

    return get_snowflake_connection()


def database_name():
    from config.snowflake_config import SNOWFLAKE_CONFIG

    return SNOWFLAKE_CONFIG["database"]
