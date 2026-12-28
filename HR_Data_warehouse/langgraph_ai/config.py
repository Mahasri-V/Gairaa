"""Server-only AI provider configuration for the isolated analyst feature."""

from __future__ import annotations

import logging
import os
import random
import re
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv


logger = logging.getLogger(__name__)

# Load application and project .env files without overriding explicit process env.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = PROJECT_ROOT / "snowflake_hr_app"
if (APP_ROOT / ".env").is_file():
    load_dotenv(APP_ROOT / ".env", override=False)
load_dotenv(PROJECT_ROOT / ".env", override=False)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"


@dataclass(frozen=True)
class AnalystConfig:
    provider: str = "none"
    model: str = ""
    groq_api_key: str = ""
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    fallback_provider: str = ""
    fallback_model: str = ""
    llm_timeout_seconds: int = 20
    llm_max_retries: int = 2
    llm_retry_base_delay: float = 0.5
    llm_retry_max_delay: float = 8.0
    context_cache_ttl_seconds: int = 300
    query_timeout_seconds: int = 20
    max_result_rows: int = 100
    max_columns: int = 250
    conversation_ttl_seconds: int = 3600
    max_conversations: int = 1000

    @classmethod
    def from_env(cls) -> "AnalystConfig":
        raw_provider = os.getenv("AI_PROVIDER", "").strip().lower()
        if raw_provider and raw_provider not in {"none", "auto", "groq", "ollama"}:
            raise ValueError("AI_PROVIDER must be 'none', 'auto', 'groq', or 'ollama'.")

        groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
        groq_model = os.getenv("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL
        ollama_base_url = (os.getenv("OLLAMA_BASE_URL", "").strip() or DEFAULT_OLLAMA_BASE_URL).rstrip("/")
        ollama_model = os.getenv("OLLAMA_MODEL", "").strip() or DEFAULT_OLLAMA_MODEL
        ollama_fallback_raw = os.getenv("OLLAMA_FALLBACK_ENABLED", "true").strip().lower()
        ollama_fallback_enabled = ollama_fallback_raw not in {"0", "false", "no", "off"}

        fallback_provider = ""
        fallback_model = ""
        if raw_provider == "none":
            provider, model = "none", ""
        elif raw_provider == "groq":
            if not groq_api_key:
                raise ValueError("GROQ_API_KEY must be configured when AI_PROVIDER is 'groq'.")
            provider, model = "groq", groq_model
            if ollama_fallback_enabled and ollama_model:
                fallback_provider, fallback_model = "ollama", ollama_model
        elif raw_provider == "ollama":
            provider, model = "ollama", ollama_model
        elif groq_api_key and groq_model:
            provider, model = "groq", groq_model
            if ollama_fallback_enabled and ollama_model:
                fallback_provider, fallback_model = "ollama", ollama_model
        elif os.getenv("OLLAMA_MODEL", "").strip() or os.getenv("OLLAMA_BASE_URL", "").strip():
            provider, model = "ollama", ollama_model
        else:
            provider, model = "none", ""

        return cls(
            provider=provider,
            model=model,
            groq_api_key=groq_api_key if provider == "groq" else "",
            ollama_base_url=ollama_base_url,
            ollama_model=ollama_model,
            fallback_provider=fallback_provider,
            fallback_model=fallback_model,
            llm_timeout_seconds=max(1, min(int(os.getenv("AI_LLM_TIMEOUT_SECONDS", "20")), 60)),
            llm_max_retries=max(0, min(int(os.getenv("AI_LLM_MAX_RETRIES", "2")), 5)),
            llm_retry_base_delay=max(0.05, min(float(os.getenv("AI_LLM_RETRY_BASE_DELAY", "0.5")), 10.0)),
            llm_retry_max_delay=max(0.5, min(float(os.getenv("AI_LLM_RETRY_MAX_DELAY", "8.0")), 30.0)),
            context_cache_ttl_seconds=max(0, min(int(os.getenv("AI_CONTEXT_CACHE_TTL_SECONDS", "300")), 600)),
            query_timeout_seconds=max(1, min(int(os.getenv("AI_QUERY_TIMEOUT_SECONDS", "20")), 60)),
            max_result_rows=max(1, min(int(os.getenv("AI_MAX_RESULT_ROWS", "100")), 500)),
            max_columns=max(1, min(int(os.getenv("AI_MAX_COLUMNS", "250")), 1000)),
            conversation_ttl_seconds=max(60, min(int(os.getenv("AI_CONVERSATION_TTL_SECONDS", "3600")), 86400)),
            max_conversations=max(10, min(int(os.getenv("AI_MAX_CONVERSATIONS", "1000")), 10000)),
        )

    @property
    def llm_configured(self) -> bool:
        if self.provider == "groq":
            return bool(self.model and self.groq_api_key)
        if self.provider == "ollama":
            return bool(self.model)
        return False


class ProviderChatFacade:
    """Provider-neutral LangChain chat facade with Groq-primary and Ollama-fallback support."""

    def __init__(
        self,
        primary: Any,
        primary_provider: str,
        primary_model: str,
        fallback: Any = None,
        fallback_provider: str = "",
        fallback_model: str = "",
        max_retries: int = 2,
        retry_base_delay: float = 0.5,
        retry_max_delay: float = 8.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        primary_structured_kwargs: dict[str, Any] | None = None,
    ):
        self._primary = primary
        self._primary_provider = primary_provider
        self._primary_model = primary_model
        self._fallback = fallback
        self._fallback_provider = fallback_provider
        self._fallback_model = fallback_model
        self.last_used_provider = primary_provider
        self.last_used_model = primary_model
        self.last_failure_summary: str | None = None
        self._max_retries = max(0, int(max_retries))
        self._retry_base_delay = max(0.0, float(retry_base_delay))
        self._retry_max_delay = max(0.0, float(retry_max_delay))
        self._sleep_fn = sleep_fn
        self._primary_structured_kwargs = dict(primary_structured_kwargs or {})

    def _record_failure(self, provider: str, exc: BaseException) -> tuple[str, int | None]:
        category, _retryable, status_code, _retry_after = classify_llm_error(exc)
        summary = f"{provider}:{type(exc).__name__}"
        if status_code is not None:
            summary += f" (status {status_code})"
        if category != "unknown":
            summary += f" [{category}]"
        self.last_failure_summary = summary
        return category, status_code

    @staticmethod
    def _validate_chat_response(response: Any) -> Any:
        content = getattr(response, "content", None)
        if isinstance(content, str) and not content.strip():
            raise ValueError("LLM returned an empty response.")
        return response

    def invoke(self, input_data: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            response = _invoke_with_retry(
                lambda: self._validate_chat_response(self._primary.invoke(input_data, *args, **kwargs)),
                provider=self._primary_provider,
                model=self._primary_model,
                max_retries=self._max_retries,
                base_delay=self._retry_base_delay,
                max_delay=self._retry_max_delay,
                sleep_fn=self._sleep_fn,
            )
            self.last_used_provider = self._primary_provider
            self.last_used_model = self._primary_model
            self.last_failure_summary = None
            return response
        except Exception as exc:
            category, status_code = self._record_failure(self._primary_provider, exc)
            if self._fallback is None:
                raise
            logger.warning(
                "llm_primary_failed_falling_back primary_provider=%s primary_model=%s fallback_provider=%s fallback_model=%s category=%s status_code=%s error_type=%s",
                self._primary_provider,
                self._primary_model,
                self._fallback_provider,
                self._fallback_model,
                category,
                status_code,
                type(exc).__name__,
            )
            response = _invoke_with_retry(
                lambda: self._validate_chat_response(self._fallback.invoke(input_data, *args, **kwargs)),
                provider=self._fallback_provider,
                model=self._fallback_model,
                max_retries=0,
                base_delay=self._retry_base_delay,
                max_delay=self._retry_max_delay,
                sleep_fn=self._sleep_fn,
            )
            self.last_used_provider = self._fallback_provider
            self.last_used_model = self._fallback_model
            return response

    def with_structured_output(self, schema: Any, *args: Any, **kwargs: Any) -> "ProviderStructuredRunnable":
        return ProviderStructuredRunnable(
            facade=self,
            schema=schema,
            args=args,
            kwargs=kwargs,
        )


class ProviderStructuredRunnable:
    """Structured-output runnable delegating to primary with bounded retry and optional fallback."""

    def __init__(
        self,
        facade: ProviderChatFacade,
        schema: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ):
        self._facade = facade
        self._schema = schema
        self._args = args
        self._kwargs = dict(kwargs or {})

    def _validate_structured_result(self, result: Any) -> Any:
        if self._kwargs.get("include_raw"):
            if not isinstance(result, dict):
                raise ValueError("LLM returned an invalid raw structured response.")
            if result.get("parsed") is None and result.get("parsing_error") is None:
                raise ValueError("LLM returned an empty structured response.")
            return result
        if result is None:
            raise ValueError("LLM returned an empty structured response.")
        return result

    def invoke(self, input_data: Any, *args: Any, **kwargs: Any) -> Any:
        primary_kwargs = dict(self._kwargs)
        if hasattr(self._schema, "model_json_schema"):
            for key, val in self._facade._primary_structured_kwargs.items():
                primary_kwargs.setdefault(key, val)
        primary_runnable = self._facade._primary.with_structured_output(
            self._schema, *self._args, **primary_kwargs
        )
        try:
            result = _invoke_with_retry(
                lambda: self._validate_structured_result(primary_runnable.invoke(input_data, *args, **kwargs)),
                provider=self._facade._primary_provider,
                model=self._facade._primary_model,
                max_retries=self._facade._max_retries,
                base_delay=self._facade._retry_base_delay,
                max_delay=self._facade._retry_max_delay,
                sleep_fn=self._facade._sleep_fn,
            )
            self._facade.last_used_provider = self._facade._primary_provider
            self._facade.last_used_model = self._facade._primary_model
            self._facade.last_failure_summary = None
            return result
        except Exception as exc:
            category, status_code = self._facade._record_failure(self._facade._primary_provider, exc)
            if self._facade._fallback is None:
                raise
            logger.warning(
                "llm_primary_structured_failed_falling_back primary_provider=%s primary_model=%s fallback_provider=%s fallback_model=%s category=%s status_code=%s error_type=%s",
                self._facade._primary_provider,
                self._facade._primary_model,
                self._facade._fallback_provider,
                self._facade._fallback_model,
                category,
                status_code,
                type(exc).__name__,
            )
            fallback_runnable = self._facade._fallback.with_structured_output(
                self._schema, *self._args, **self._kwargs
            )
            result = _invoke_with_retry(
                lambda: self._validate_structured_result(fallback_runnable.invoke(input_data, *args, **kwargs)),
                provider=self._facade._fallback_provider,
                model=self._facade._fallback_model,
                max_retries=0,
                base_delay=self._facade._retry_base_delay,
                max_delay=self._facade._retry_max_delay,
                sleep_fn=self._facade._sleep_fn,
            )
            self._facade.last_used_provider = self._facade._fallback_provider
            self._facade.last_used_model = self._facade._fallback_model
            return result


def make_chat_model(config: AnalystConfig):
    """Create the configured provider lazily so tests need no API credentials."""
    if not config.llm_configured:
        return None
    if config.provider == "groq":
        from langchain_groq import ChatGroq

        primary = ChatGroq(
            model=config.model,
            api_key=config.groq_api_key,
            temperature=0,
            request_timeout=config.llm_timeout_seconds,
            max_retries=0,
        )
        fallback = None
        if config.fallback_provider == "ollama" and config.fallback_model:
            from langchain_ollama import ChatOllama

            fallback = ChatOllama(
                model=config.fallback_model,
                base_url=config.ollama_base_url,
                temperature=0,
                client_kwargs={"timeout": config.llm_timeout_seconds},
            )
        return ProviderChatFacade(
            primary=primary,
            primary_provider="groq",
            primary_model=config.model,
            fallback=fallback,
            fallback_provider=config.fallback_provider,
            fallback_model=config.fallback_model,
            max_retries=config.llm_max_retries,
            retry_base_delay=config.llm_retry_base_delay,
            retry_max_delay=config.llm_retry_max_delay,
            primary_structured_kwargs={"method": "json_schema"},
        )
    if config.provider == "ollama":
        from langchain_ollama import ChatOllama

        primary = ChatOllama(
            model=config.model,
            base_url=config.ollama_base_url,
            temperature=0,
            client_kwargs={"timeout": config.llm_timeout_seconds},
        )
        return ProviderChatFacade(
            primary=primary,
            primary_provider="ollama",
            primary_model=config.model,
            fallback=None,
            max_retries=config.llm_max_retries,
            retry_base_delay=config.llm_retry_base_delay,
            retry_max_delay=config.llm_retry_max_delay,
        )
    return None


def llm_error_status(exc: BaseException) -> int | None:
    """Return the HTTP status exposed by an LLM SDK exception without logging exception text."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for attr in ("code", "status_code", "http_status", "status"):
            raw = getattr(current, attr, None)
            if callable(raw):
                raw = raw()
            if raw is not None:
                try:
                    return int(raw)
                except (TypeError, ValueError):
                    pass
        response = getattr(current, "response", None)
        if response is not None:
            raw_resp_code = getattr(response, "status_code", None)
            if raw_resp_code is not None:
                try:
                    return int(raw_resp_code)
                except (TypeError, ValueError):
                    pass
        current = getattr(current, "__cause__", None)
    return None


def llm_retry_after(exc: BaseException) -> float | None:
    """Extract bounded Retry-After seconds from an LLM/HTTP exception when available."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        direct = getattr(current, "retry_after", None)
        if direct is not None:
            try:
                return max(0.0, min(float(direct), 15.0))
            except (TypeError, ValueError):
                pass
        for container in (current, getattr(current, "response", None)):
            headers = getattr(container, "headers", None)
            if headers is not None and hasattr(headers, "get"):
                raw = headers.get("retry-after") or headers.get("Retry-After")
                if raw is not None:
                    try:
                        return max(0.0, min(float(str(raw).strip()), 15.0))
                    except (TypeError, ValueError):
                        pass
        current = getattr(current, "__cause__", None)
    match = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*s\b", str(exc), re.IGNORECASE)
    if match:
        try:
            return max(0.0, min(float(match.group(1)), 15.0))
        except ValueError:
            pass
    return None


def classify_llm_error(exc: BaseException) -> tuple[str, bool, int | None, float | None]:
    """Classify LLM provider errors into (category, retryable, status_code, retry_after_s)."""
    status = llm_error_status(exc)
    retry_after = llm_retry_after(exc)
    exc_name = type(exc).__name__
    low_name = exc_name.lower()
    low_msg = str(exc).lower()

    if status == 429 or low_name == "ratelimiterror":
        return "rate_limit", True, status or 429, retry_after
    if status == 503:
        return "service_unavailable", True, 503, retry_after
    if status in {408, 500, 502, 504}:
        return ("timeout" if status == 408 else "server_error"), True, status, retry_after
    if status in {401, 403} or isinstance(exc, PermissionError) or low_name in {"authenticationerror", "permissiondeniederror"}:
        return "auth_error", False, status, None
    if status in {400, 404, 405, 409, 410, 413, 415, 422} or low_name in {
        "badrequesterror", "invalidargument", "validationerror", "outputparserexception",
    } or isinstance(exc, (ValueError, TypeError)):
        return "invalid_request", False, status, None
    if (
        isinstance(exc, (TimeoutError, socket.timeout))
        or "timeout" in low_name
        or "timed out" in low_msg
        or "readtimeout" in low_msg
    ):
        return "timeout", True, status, None
    if isinstance(exc, (ConnectionError, ConnectionResetError, BrokenPipeError)) or low_name in {
        "connecterror", "remoteprotocolerror", "apiconnectionerror",
    }:
        return "connection_error", True, status, None
    return "unknown", False, status, None


def _invoke_with_retry(
    fn: Callable[[], Any],
    *,
    provider: str,
    model: str,
    max_retries: int,
    base_delay: float,
    max_delay: float,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Execute an LLM SDK call with bounded exponential backoff + jitter for transient errors."""
    max_attempts = max(1, max_retries + 1)
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            category, retryable, status_code, retry_after = classify_llm_error(exc)
            if not retryable or attempt >= max_retries:
                logger.warning(
                    "llm_call_failed provider=%s model=%s category=%s retryable=%s status_code=%s attempt=%d max_attempts=%d error_type=%s",
                    provider, model, category, retryable, status_code, attempt + 1, max_attempts, type(exc).__name__,
                )
                raise
            exp_delay = min(max_delay, base_delay * (2 ** attempt))
            jitter = random.uniform(0.0, exp_delay * 0.25)
            delay = min(max_delay, exp_delay + jitter)
            if category == "rate_limit" and retry_after is not None:
                if retry_after > 10.0:
                    logger.warning(
                        "llm_rate_limit_skip_long_sleep provider=%s model=%s retry_after_s=%.2f",
                        provider, model, retry_after,
                    )
                    raise
                delay = max(delay, retry_after)
            logger.warning(
                "llm_transient_retry provider=%s model=%s category=%s status_code=%s attempt=%d max_attempts=%d delay_s=%.2f",
                provider, model, category, status_code, attempt + 1, max_attempts, delay,
            )
            sleep_fn(delay)
