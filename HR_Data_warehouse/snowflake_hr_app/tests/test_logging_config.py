import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.logging_config import RedactingFormatter


def test_log_formatter_redacts_passwords_tokens_keys_and_dsn_passwords():
    formatter = RedactingFormatter("%(message)s")
    record = logging.LogRecord(
        "test", logging.ERROR, __file__, 1,
        "password=hunter2 token=tok-123 OPENAI_API_KEY=sk-secret "
        "Bearer bearer-secret postgres://worker:db-secret@localhost/workforce_dw",
        (), None,
    )
    output = formatter.format(record)
    for secret in ("hunter2", "tok-123", "sk-secret", "bearer-secret", "db-secret"):
        assert secret not in output
    assert output.count("[REDACTED]") >= 5
