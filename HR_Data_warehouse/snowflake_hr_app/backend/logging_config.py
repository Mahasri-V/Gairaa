"""Rotating application logs with a final secret-redaction pass."""

from __future__ import annotations

import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path

_REDACTIONS = (
    (re.compile(r"(?i)(password|passwd|pwd|token|api[_-]?key|secret|session(?:[_-]?cookie)?|cookie|authorization)(\s*[=:]\s*)([^\s,;]+)"), r"\1\2[REDACTED]"),
    (re.compile(r"(?i)(?:authorization\s*:\s*)?(bearer\s+)[^\s,;]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(://[^:/\s]+:)[^@/\s]+(@)"), r"\1[REDACTED]\2"),
)


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        for pattern, replacement in _REDACTIONS:
            message = pattern.sub(replacement, message)
        return message


def configure_application_logging(log_dir: Path | None = None) -> None:
    """Install idempotent rotating info and error file handlers."""
    target = log_dir or Path(__file__).resolve().parents[2] / "logs"
    target.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    if any(getattr(handler, "_workforce_rotating", False) for handler in root.handlers):
        return
    formatter = RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    for filename, level in (("application.log", logging.INFO), ("error.log", logging.ERROR)):
        handler = RotatingFileHandler(target / filename, maxBytes=10 * 1024 * 1024,
                                      backupCount=5, encoding="utf-8")
        handler.setLevel(level)
        handler.setFormatter(formatter)
        handler._workforce_rotating = True
        root.addHandler(handler)
    root.setLevel(min(root.level or logging.WARNING, logging.INFO))
