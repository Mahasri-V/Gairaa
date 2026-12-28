"""Safely diagnose local Groq structured-output connectivity.

Run with the project root as the working directory and Python 3.12. The
project's AnalystConfig loads its existing .env files. This script uses only
synthetic schema/question metadata and does not connect to Snowflake.
"""

from __future__ import annotations

import json
import re
import socket
import sys
from typing import Any


def report(stage: str, passed: bool, detail: str) -> None:
    print(f"{'PASS' if passed else 'FAIL'} | {stage} | {detail}", flush=True)


def _error_payload(value: Any) -> dict[str, Any] | None:
    """Decode an SDK error body without retaining or printing its raw contents."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return None
    return value if isinstance(value, dict) else None


def _sanitized_error_fields(exc: BaseException) -> dict[str, Any] | None:
    """Extract only the documented API error fields from common SDK surfaces."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        body = _error_payload(getattr(current, "body", None))
        response = getattr(current, "response", None)
        if body is None and response is not None:
            try:
                body = _error_payload(response.json())
            except Exception:
                body = None
        if body is not None:
            error = body.get("error", body)
            if isinstance(error, dict):
                message = error.get("message")
                if isinstance(message, str):
                    # Error text is useful for diagnosis, but never allow credentials
                    # or the synthetic request text/payload to pass through.
                    message = re.sub(r"(?i)bearer\s+[^\s,;]+", "Bearer [REDACTED]", message)
                    message = re.sub(r"(?i)(?:gsk_|sk-)[A-Za-z0-9_-]{8,}", "[REDACTED_KEY]", message)
                    message = re.sub(r"(?i)(api[_ -]?key|authorization)\s*[:=]\s*[^\s,;]+", r"\1=[REDACTED]", message)
                    message = message.replace("How many fictional employees are in Finance?", "[SYNTHETIC_QUESTION]")
                    message = message.replace("SYNTHETIC-ONLY-NO-DATABASE", "[SYNTHETIC_BATCH]")
                    # Avoid accidentally printing a returned JSON/schema/request blob.
                    message = re.sub(r"\{.*\}", "[JSON_DETAILS_REDACTED]", message, flags=re.S)
                    message = " ".join(message.split())[:1000]
                def safe_token(item: Any) -> str | None:
                    if item is None:
                        return None
                    token = str(item)
                    return token[:120] if re.fullmatch(r"[A-Za-z0-9_.:/-]+", token) else "[REDACTED]"
                status = getattr(current, "status_code", None)
                if status is None and response is not None:
                    status = getattr(response, "status_code", None)
                return {
                    "http_status": status if isinstance(status, int) else None,
                    "error.message": message,
                    "error.type": safe_token(error.get("type")),
                    "error.code": safe_token(error.get("code")),
                    "error.param": safe_token(error.get("param")),
                }
        current = current.__cause__ or current.__context__
    return None


def exception_summary(exc: BaseException) -> str:
    """Return safe exception identifiers plus allowlisted API error fields."""
    parts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(parts) < 6:
        seen.add(id(current))
        item = type(current).__name__
        errno = getattr(current, "errno", None)
        status = getattr(current, "status_code", None)
        if errno is not None:
            item += f"(errno={errno})"
        if status is not None:
            item += f"(http_status={status})"
        parts.append(item)
        current = current.__cause__ or current.__context__
    details = _sanitized_error_fields(exc)
    if details is not None:
        parts.append("api_error=" + json.dumps(details, ensure_ascii=False, sort_keys=True))
    return " -> ".join(parts)


def main() -> int:
    if sys.version_info[:2] != (3, 12):
        report("Python version", False, f"Python 3.12 required; found {sys.version_info.major}.{sys.version_info.minor}")
        return 1
    report("Python version", True, "Python 3.12")

    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langsmith import tracing_context
        from langsmith.run_helpers import get_tracing_context
        from langgraph_ai.config import AnalystConfig, make_chat_model
        from langgraph_ai.nodes import AnalysisPlan, GroqAnalysisPlan
        from langgraph_ai.prompts import PLANNER_PROMPT
    except Exception as exc:
        report("Project imports", False, exception_summary(exc))
        return 1
    report("Project imports", True, "existing project configuration and planner loaded")

    config = AnalystConfig.from_env()
    expected_setup = (
        config.provider == "groq"
        and config.model == "openai/gpt-oss-20b"
        and bool(config.groq_api_key)
    )
    report(
        "Groq configuration",
        expected_setup,
        f"provider={config.provider}; model={config.model}; API key present={bool(config.groq_api_key)}",
    )
    if not expected_setup:
        report("Authenticated request", False, "not attempted because provider/model/key-presence check failed")
        return 1

    try:
        addresses = socket.getaddrinfo("api.groq.com", 443, type=socket.SOCK_STREAM)
        families = sorted({
            "IPv4" if item[0] == socket.AF_INET else "IPv6" if item[0] == socket.AF_INET6 else "other"
            for item in addresses
        })
        report("DNS", bool(addresses), f"api.groq.com resolved ({', '.join(families) or 'no address families'})")
        if not addresses:
            return 1
    except Exception as exc:
        report("DNS", False, exception_summary(exc))
        report("Authenticated request", False, "not attempted because DNS resolution failed")
        return 1

    try:
        model = make_chat_model(config)
        if model is None:
            report("Groq client", False, "existing model factory returned no client")
            return 1
        planner = model.with_structured_output(GroqAnalysisPlan)
    except Exception as exc:
        report("Groq client", False, exception_summary(exc))
        return 1
    report("Groq client", True, "existing configured client and GroqAnalysisPlan wrapper ready")

    # Check the installed SDK's effective tracing context before any provider
    # request. If that check fails, stop without sending the synthetic prompt.
    try:
        with tracing_context(enabled=False):
            trace_context = get_tracing_context()
            tracing_disabled = isinstance(trace_context, dict) and trace_context.get("enabled") is False
        callbacks_empty = True  # The only invoke below explicitly passes callbacks=[].
    except Exception as exc:
        report("Tracing isolation", False, exception_summary(exc))
        report("Authenticated request", False, "not attempted because tracing isolation could not be verified")
        return 1
    if not tracing_disabled or not callbacks_empty:
        report("Tracing isolation", False, "could not verify disabled tracing and empty callbacks")
        report("Authenticated request", False, "not attempted")
        return 1
    report("Tracing isolation", True, "SDK context enabled=False; invocation callbacks explicitly empty")

    synthetic_schema = [
        {"name": "employee_id", "stored_types": ["VARCHAR"]},
        {"name": "department", "stored_types": ["VARCHAR"]},
        {"name": "monthly_salary", "stored_types": ["NUMBER"]},
        {"name": "hire_date", "stored_types": ["DATE"]},
        {"name": "employment_status", "stored_types": ["VARCHAR"]},
    ]
    synthetic_payload = {
        "question": "How many fictional employees are in Finance?",
        "batch_id": "SYNTHETIC-ONLY-NO-DATABASE",
        "dataset_schema": synthetic_schema,
        "dataset_metadata": {
            "file_name": "synthetic_people.csv",
            "file_format": "CSV",
            "dataset_type": "synthetic_employee_records",
            "status": "SUCCEEDED",
            "total_rows": 6,
            "valid_rows": 6,
            "rejected_rows": 0,
            "duplicate_rows": 0,
        },
        "previous_plan": {},
        "recent_turns": [],
    }

    try:
        with tracing_context(enabled=False):
            effective_context = get_tracing_context()
            if not isinstance(effective_context, dict) or effective_context.get("enabled") is not False:
                report("Tracing isolation", False, "disabled context did not remain effective at request boundary")
                report("Authenticated request", False, "not attempted")
                return 1
            raw_plan: Any = planner.invoke(
                [
                    SystemMessage(content=PLANNER_PROMPT),
                    HumanMessage(content=json.dumps(synthetic_payload, ensure_ascii=False)),
                ],
                config={"callbacks": []},
            )
        report("Authenticated Groq request", True, f"model={config.model}; structured response received")
    except Exception as exc:
        report("Authenticated Groq request", False, exception_summary(exc))
        report("Structured output", False, "no structured response was returned")
        report("Plan validation", False, "not reached")
        return 1

    try:
        wire_plan = GroqAnalysisPlan.model_validate(raw_plan.model_dump(exclude_none=True))
        wire_data = wire_plan.model_dump(exclude_none=True)
        required_fields = ("columns", "group_by", "having", "date_granularity", "bands", "steps")
        fields_ok = all(field in wire_data and wire_data[field] is not None for field in required_fields)
        types_ok = (
            isinstance(wire_data["columns"], list)
            and isinstance(wire_data["group_by"], list)
            and isinstance(wire_data["having"], list)
            and isinstance(wire_data["date_granularity"], str)
            and isinstance(wire_data["bands"], list)
            and isinstance(wire_data["steps"], list)
        )
        if not fields_ok or not types_ok:
            raise ValueError("required structured fields or types were invalid")
        report("GroqAnalysisPlan validation", True, "required fields present, non-null, and correctly typed")
        internal_plan = AnalysisPlan.model_validate(wire_plan.model_dump(exclude_none=True))
        report("Internal AnalysisPlan conversion", True, "Pydantic validation passed")
        # Print only synthetic plan structure, never the prompt or credentials.
        summary = {
            "operation": internal_plan.operation,
            "columns": internal_plan.columns,
            "group_by": internal_plan.group_by,
            "metric_functions": [metric.function for metric in internal_plan.metrics],
            "filter_columns": [item.column for item in internal_plan.filters],
            "sort_by": internal_plan.sort_by,
            "sort_direction": internal_plan.sort_direction,
            "limit": internal_plan.limit,
        }
        print("Synthetic plan summary: " + json.dumps(summary, ensure_ascii=False))
        return 0
    except Exception as exc:
        report("Plan validation", False, exception_summary(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
