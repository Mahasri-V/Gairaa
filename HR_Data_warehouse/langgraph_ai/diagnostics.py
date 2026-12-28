"""Request-scoped, non-sensitive diagnostics for AI Analyst execution."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import re
import logging
from typing import Any


_CONTEXT: ContextVar[dict[str, Any]] = ContextVar("analyst_diagnostic_context", default={})
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(password|passwd|token|secret|api[_ -]?key|authorization)\b(\s*[:=]\s*)([^\s,;]+)"
)

# Uvicorn defaults application loggers to WARNING. Request/query timings and
# parameterized SQL are useful at INFO, and contain no bound values/secrets.
_logger = logging.getLogger("langgraph_ai")
_logger.setLevel(logging.INFO)
if not any(getattr(handler, "_analyst_diagnostic_handler", False) for handler in _logger.handlers):
    _handler = logging.StreamHandler()
    _handler.setLevel(logging.INFO)
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    _handler._analyst_diagnostic_handler = True
    _logger.addHandler(_handler)
    _logger.propagate = False


def current_diagnostic_context() -> dict[str, Any]:
    return dict(_CONTEXT.get())


def sanitize_error_message(error: BaseException | str, limit: int = 500) -> str:
    """Bound and redact common credential forms before diagnostics reach logs/UI."""
    message = str(error)
    message = re.sub(r"(?i)\bBearer\s+\S+", "Bearer [REDACTED]", message)
    message = _SECRET_ASSIGNMENT.sub(r"\1\2[REDACTED]", message)
    return " ".join(message.split())[:limit]


@contextmanager
def diagnostic_context(**values):
    """Temporarily add request metadata without sharing it across worker threads."""
    merged = current_diagnostic_context()
    merged.update({key: value for key, value in values.items() if value is not None})
    token = _CONTEXT.set(merged)
    try:
        yield merged
    finally:
        _CONTEXT.reset(token)
