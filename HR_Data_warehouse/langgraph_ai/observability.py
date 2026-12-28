"""Privacy-preserving LangSmith traces for the existing LangGraph workflow.

Only static workflow identifiers, stage names, model identifiers, status codes,
and timings leave this process. Graph inputs, prompts, state, SQL, and outputs
are intentionally never sent to the LangSmith client.
"""

from __future__ import annotations

import atexit
import logging
import os
import queue
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from time import perf_counter
from uuid import UUID, uuid4

logger = logging.getLogger(__name__)

PROJECT_NAME = "workforce-hr-ai-analyst"
APPLICATION_NAME = "workforce-hr-data-warehouse"
_TRUE = {"1", "true", "yes", "on"}
_STAGES = {
    "start_request", "dataset_context", "understand_question", "tool_selection",
    "analysis", "response", "error_handling",
    "question_received", "schema_discovery", "question_understanding", "query_plan_generation",
    "semantic_validation", "sql_generation", "sql_execution", "result_validation", "answer_generation",
}
_ACTIVE_TRACE = ContextVar("analyst_active_trace", default=None)

_CLIENT_LOCK = threading.Lock()
_SHARED_CLIENTS: dict[tuple[str, str], object] = {}
_TRACE_QUEUE_MAX = 1024
_TRACE_QUEUE: queue.Queue | None = None
_TRACE_WORKER: threading.Thread | None = None
_TRACE_WORKER_LOCK = threading.Lock()


def _get_shared_client(api_key: str, endpoint: str):
    key_hash = sha256(api_key.encode("utf-8")).hexdigest()[:16]
    cache_key = (endpoint, key_hash)
    with _CLIENT_LOCK:
        client = _SHARED_CLIENTS.get(cache_key)
        if client is None:
            from langsmith import Client

            client = Client(api_key=api_key, api_url=endpoint)
            _SHARED_CLIENTS[cache_key] = client
        return client


def _ensure_trace_worker() -> queue.Queue:
    global _TRACE_QUEUE, _TRACE_WORKER
    with _TRACE_WORKER_LOCK:
        if _TRACE_QUEUE is None:
            _TRACE_QUEUE = queue.Queue(maxsize=_TRACE_QUEUE_MAX)
        if _TRACE_WORKER is None or not _TRACE_WORKER.is_alive():
            def _worker():
                while True:
                    item = _TRACE_QUEUE.get()
                    if item is None:
                        _TRACE_QUEUE.task_done()
                        break
                    fn, on_error = item
                    try:
                        fn()
                    except Exception as exc:
                        if callable(on_error):
                            on_error(type(exc).__name__)
                    finally:
                        _TRACE_QUEUE.task_done()

            _TRACE_WORKER = threading.Thread(
                target=_worker, name="langsmith-trace-worker", daemon=True
            )
            _TRACE_WORKER.start()
        return _TRACE_QUEUE


def flush_tracing(timeout: float = 2.0) -> None:
    """Wait briefly for queued LangSmith events to finish on shutdown."""
    q = _TRACE_QUEUE
    if q is None:
        return
    deadline = perf_counter() + max(0.0, timeout)
    while q.unfinished_tasks > 0 and perf_counter() < deadline:
        threading.Event().wait(0.02)


atexit.register(flush_tracing)


@contextmanager
def trace_context(trace):
    token = _ACTIVE_TRACE.set(trace)
    try:
        yield
    finally:
        _ACTIVE_TRACE.reset(token)


@contextmanager
def trace_stage(name):
    """Record only the fixed stage label, duration and outcome."""
    started = perf_counter()
    status = "success"
    try:
        yield
    except Exception:
        status = "failed"
        raise
    finally:
        trace = _ACTIVE_TRACE.get()
        if trace is not None and trace.enabled:
            trace.stage_completed(name, status=status, elapsed=max(0, round((perf_counter() - started) * 1000)))
_ERROR_CODES = {
    "ANALYSIS_ERROR", "NO_DATASET_SELECTED", "DATASET_NOT_FOUND", "PIPELINE_NOT_COMPLETE",
    "COLUMN_UNAVAILABLE", "UNSUPPORTED_ANALYSIS", "WORKFLOW_FAILED", "EVIDENCE_BATCH_MISMATCH",
    "DYNAMIC_ANALYSIS_UNAVAILABLE", "SNOWFLAKE_UNAVAILABLE", "UNRELATED_QUESTION",
    "CLARIFICATION_REQUIRED", "ANALYSIS_PLAN_INVALID", "UNSUPPORTED_QUESTION",
    "COLUMN_REQUIRED", "ANALYSIS_FAILED", "SQL_GENERATION_FAILED", "SQL_VALIDATION_FAILED",
    "CHAT_PERSISTENCE_UNAVAILABLE", "MODEL_UNAVAILABLE",
}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class TraceSettings:
    enabled: bool
    endpoint: str
    project: str
    agent_id: str
    agent_environment: str
    model_name: str
    reason: str

    @classmethod
    def from_env(cls, environ=None) -> "TraceSettings":
        env = os.environ if environ is None else environ
        enabled = str(env.get("LANGSMITH_TRACING", "false")).strip().lower() in _TRUE
        key = str(env.get("LANGSMITH_API_KEY", "")).strip()
        endpoint = str(env.get("LANGSMITH_ENDPOINT", "")).strip().rstrip("/")
        agent_id = str(env.get("LANGSMITH_AGENT_ID", "")).strip()
        agent_environment = str(env.get("LANGSMITH_AGENT_ENVIRONMENT", "")).strip()
        project = str(env.get("LANGSMITH_PROJECT", "")).strip()
        legacy_destination = any(str(env.get(name, "")).strip()
                                 for name in ("LANGCHAIN_PROJECT", "LANGCHAIN_SESSION"))
        privacy_flags = all(
            str(env.get(name, "false")).strip().lower() in _TRUE
            for name in ("LANGSMITH_HIDE_INPUTS", "LANGSMITH_HIDE_OUTPUTS", "LANGSMITH_HIDE_METADATA")
        )
        if not enabled:
            reason = "disabled"
        elif not key:
            enabled, reason = False, "missing_api_key"
        elif not endpoint.startswith("https://"):
            enabled, reason = False, "missing_or_insecure_endpoint"
        elif not privacy_flags:
            enabled, reason = False, "privacy_controls_not_enabled"
        elif bool(agent_id) != bool(agent_environment):
            enabled, reason = False, "incomplete_agent_address"
        elif agent_id and (project or legacy_destination):
            enabled, reason = False, "conflicting_agent_project_destination"
        elif agent_id:
            try:
                from langsmith import agent_address

                agent_address(agent_id, agent_environment)
                reason = "enabled_agent_address"
            except Exception:
                enabled, reason = False, "invalid_agent_address"
        else:
            reason = "enabled"
        ai_provider = str(env.get("AI_PROVIDER", "")).strip().lower()
        if ai_provider == "none":
            configured_model = ""
        elif ai_provider == "ollama":
            configured_model = str(env.get("OLLAMA_MODEL", "")).strip() or "qwen2.5:3b"
        elif str(env.get("GROQ_API_KEY", "")).strip():
            configured_model = str(env.get("GROQ_MODEL", "")).strip() or "openai/gpt-oss-20b"
        elif ai_provider == "auto" and (str(env.get("OLLAMA_MODEL", "")).strip() or str(env.get("OLLAMA_BASE_URL", "")).strip()):
            configured_model = str(env.get("OLLAMA_MODEL", "")).strip() or "qwen2.5:3b"
        else:
            configured_model = ""
        return cls(
            enabled=enabled,
            endpoint=endpoint if enabled else "",
            project=(project or PROJECT_NAME) if not agent_id else "",
            agent_id=agent_id,
            agent_environment=agent_environment,
            model_name=configured_model,
            reason=reason,
        )


class SafeGraphTrace:
    """Emit metric-only root and stage runs; failures never affect the analyst."""

    def __init__(self, settings: TraceSettings, client=None, request_id: str | None = None):
        self.settings = settings
        self.trace_id = str(uuid4())
        self.started_at = utc_now()
        self._clock = perf_counter()
        self.request_id = sha256(request_id.encode("utf-8")).hexdigest()[:16] if request_id else None
        self._client = client
        self._async_dispatch = client is None
        self._available = bool(settings.enabled)
        self._trace_created = False
        self._last_stage_clock = self._clock
        self._address = None
        if self._available and self._client is None:
            try:
                from langsmith import agent_address

                self._client = _get_shared_client(
                    os.environ.get("LANGSMITH_API_KEY", ""),
                    settings.endpoint,
                )
                if settings.agent_id:
                    self._address = agent_address(settings.agent_id, settings.agent_environment)
            except Exception as exc:
                self._disable(type(exc).__name__)
        elif self._available and settings.agent_id:
            try:
                from langsmith import agent_address

                self._address = agent_address(settings.agent_id, settings.agent_environment)
            except Exception as exc:
                self._disable(type(exc).__name__)
        if self._available:
            self._create_root()

    @property
    def enabled(self) -> bool:
        return self._available

    def _disable(self, error_category: str) -> None:
        self._available = False
        logger.warning("langsmith_trace_unavailable error_category=%s", error_category[:80])

    def _safe_metadata(self, *, status="running", question_category="unknown", error_category=None):
        return {
            "application_name": APPLICATION_NAME,
            "workflow_name": "hr_ai_analyst_langgraph",
            "execution_status": status,
            "error_category": error_category if error_category in _ERROR_CODES else None,
            "model_name": self.settings.model_name or "not_configured",
            "request_id": self.request_id,
            "application_version": "1.0",
            "question_category": question_category if question_category in {
                "summary", "quality", "records", "aggregate", "group_by", "top_n",
                "top_n_per_group", "compare_to_group_avg", "multi_step", "insights",
                "filter", "date_trend", "correlation", "outliers", "range_bands",
                "unsupported", "error", "unknown",
            } else "other",
        }

    def _dispatch(self, fn) -> None:
        if not self._async_dispatch:
            fn()
            return
        try:
            q = _ensure_trace_worker()
            q.put_nowait((fn, self._disable))
        except queue.Full:
            self._disable("trace_queue_full")

    def _create_root(self) -> None:
        try:
            destination = ({"address": self._address} if self._address
                           else {"project_name": self.settings.project})
            metadata = self._safe_metadata()
            self._dispatch(lambda: self._client.create_run(
                name="HR Data Analyst Request",
                run_type="chain",
                inputs={"application_name": APPLICATION_NAME, "workflow_name": "hr_ai_analyst_langgraph"},
                id=UUID(self.trace_id),
                start_time=self.started_at,
                **destination,
                extra={"metadata": metadata},
            ))
            self._trace_created = True
        except Exception as exc:
            self._disable(type(exc).__name__)

    def stage_completed(self, stage_name: str, *, status="success", elapsed=None) -> None:
        now = utc_now()
        if elapsed is None:
            elapsed = max(0, round((perf_counter() - self._last_stage_clock) * 1000))
        self._last_stage_clock = perf_counter()
        if not self._available:
            return
        stage = stage_name if stage_name in _STAGES else "workflow_step"
        stage_id = uuid4()
        try:
            destination = ({"address": self._address} if self._address
                           else {"project_name": self.settings.project})
            metadata = self._safe_metadata()
            start_time = now - timedelta(milliseconds=elapsed)
            parent_id = UUID(self.trace_id)

            def _emit_stage():
                self._client.create_run(
                    name=stage,
                    run_type="chain",
                    inputs={"workflow_name": "hr_ai_analyst_langgraph", "stage_name": stage},
                    id=stage_id,
                    start_time=start_time,
                    parent_run_id=parent_id,
                    **destination,
                    extra={"metadata": metadata},
                )
                self._client.update_run(
                    stage_id,
                    end_time=now,
                    outputs={"execution_status": "failed" if status == "failed" else "success", "response_time_ms": elapsed},
                    **({"error": "analysis_error"} if status == "failed" else {}),
                )

            self._dispatch(_emit_stage)
        except Exception as exc:
            self._disable(type(exc).__name__)

    def finish(self, *, status: str, category: str = "unknown", question_category: str = "unknown",
               model_name: str | None = None) -> dict:
        completed_at = utc_now()
        elapsed = max(0, round((perf_counter() - self._clock) * 1000))
        success = status == "success"
        safe_category = category if category in _ERROR_CODES else ("analysis_error" if category not in {"none", "unknown"} else "unknown")
        effective_model = (model_name or self.settings.model_name or "not_configured").strip()
        metrics = {
            "trace_id": self.trace_id if self._trace_created else None,
            "request_id": self.request_id,
            "started_at": self.started_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "response_time_ms": elapsed,
            "execution_status": "SUCCESS" if success else "INCOMPLETE" if status == "incomplete" else "FAILED",
            "error_category": None if safe_category in {"none", "unknown"} else safe_category[:80],
            "model_name": effective_model,
            "workflow_name": "hr_ai_analyst_langgraph",
        }
        if self._available:
            try:
                metadata = self._safe_metadata(
                    status=metrics["execution_status"], question_category=question_category,
                    error_category=safe_category,
                )
                metadata["model_name"] = effective_model
                update = {
                    "end_time": completed_at,
                    "outputs": {
                        "execution_status": metrics["execution_status"],
                        "response_time_ms": elapsed,
                        "completed_at": metrics["completed_at"],
                    },
                    "extra": {"metadata": metadata},
                }
                if not success:
                    update["error"] = safe_category[:80]
                trace_uuid = UUID(self.trace_id)
                self._dispatch(lambda: self._client.update_run(trace_uuid, **update))
            except Exception as exc:
                self._disable(type(exc).__name__)
        return metrics


def tracing_disabled_context():
    """Prevent implicit LangChain callbacks from sending graph state or prompts."""
    try:
        from langsmith import tracing_context

        return tracing_context(enabled=False)
    except Exception:
        from contextlib import nullcontext

        return nullcontext()
