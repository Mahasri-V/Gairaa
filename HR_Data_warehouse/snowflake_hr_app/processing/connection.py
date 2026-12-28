"""Snowflake connection factory isolated from the legacy configuration."""

import os
import sys
from pathlib import Path

import snowflake.connector
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = REPO_ROOT / "snowflake_hr_app"
load_dotenv(APP_ROOT / ".env")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
LEGACY_CONFIG_ROOT = REPO_ROOT / "workforce-hr-warehouse"
if str(LEGACY_CONFIG_ROOT) not in sys.path:
    sys.path.insert(0, str(LEGACY_CONFIG_ROOT))


def _is_airflow_runtime() -> bool:
    return bool(
        os.getenv("AIRFLOW_CTX_DAG_ID", "").strip()
        or os.getenv("AIRFLOW__CORE__EXECUTOR", "").strip()
    )


def connect():
    """Use an app service token when configured, otherwise the existing local OAuth setup."""
    token = os.getenv("SNOWFLAKE_APP_TOKEN", "").strip()
    if token:
        from config.snowflake_config import SNOWFLAKE_CONFIG, validate_snowflake_config

        validate_snowflake_config()
        config = dict(SNOWFLAKE_CONFIG)
        config.pop("authenticator", None)
        config["authenticator"] = (
            os.getenv("SNOWFLAKE_APP_AUTHENTICATOR", "").strip()
            or "PROGRAMMATIC_ACCESS_TOKEN"
        )
        config["token"] = token
        return snowflake.connector.connect(**config)

    if _is_airflow_runtime():
        raise ValueError(
            "SNOWFLAKE_APP_TOKEN must be configured for headless Airflow Snowflake authentication "
            "(PROGRAMMATIC_ACCESS_TOKEN)."
        )

    from config.snowflake_config import get_snowflake_connection

    return get_snowflake_connection()


def database_name():
    from config.snowflake_config import SNOWFLAKE_CONFIG

    return SNOWFLAKE_CONFIG["database"]
