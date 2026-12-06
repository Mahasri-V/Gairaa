
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")


DB_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "localhost"),
    "port": int(os.getenv("POSTGRES_PORT", "5436")),
    "database": os.getenv("POSTGRES_DB", "workforce_dw"),
    "user": os.getenv("POSTGRES_USER", "hr_admin"),
    "password": os.getenv("POSTGRES_PASSWORD"),
}


def validate_db_config():
    if not DB_CONFIG["password"]:
        raise ValueError("POSTGRES_PASSWORD is missing in .env")
