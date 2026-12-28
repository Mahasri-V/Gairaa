"""Tests for Groq-primary / Ollama-fallback provider configuration, structured output, and error handling."""

from __future__ import annotations

import io
import logging
from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from langgraph_ai.config import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_OLLAMA_MODEL,
    AnalystConfig,
    ProviderChatFacade,
    classify_llm_error,
    make_chat_model,
)
from langgraph_ai.nodes import AnalystNodes, PlannerAnalysisPlan


class _FakeRunnable:
    def __init__(self, handler):
        self._handler = handler

    def invoke(self, messages, **_kwargs):
        return self._handler(messages)


class _FakeChatModel:
    def __init__(self, invoke_handler=None, structured_handler=None):
        self._invoke_handler = invoke_handler
        self._structured_handler = structured_handler
        self.calls = []
        self.structured_calls = []

    def invoke(self, messages, **_kwargs):
        self.calls.append(messages)
        return self._invoke_handler(messages)

    def with_structured_output(self, schema, **kwargs):
        outer = self

        def _handle(messages):
            outer.structured_calls.append((schema, kwargs, messages))
            return outer._structured_handler(schema, kwargs, messages)

        return _FakeRunnable(_handle)


def test_make_chat_model_builds_groq_primary_with_ollama_fallback(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_FALLBACK_ENABLED", raising=False)

    cfg = AnalystConfig.from_env()
    assert cfg.provider == "groq"
    assert cfg.model == DEFAULT_GROQ_MODEL
    assert cfg.fallback_provider == "ollama"
    assert cfg.fallback_model == DEFAULT_OLLAMA_MODEL

    facade = make_chat_model(cfg)
    assert isinstance(facade, ProviderChatFacade)
    assert facade.last_used_provider == "groq"
    assert facade.last_used_model == DEFAULT_GROQ_MODEL
    assert facade._fallback is not None
    assert facade._fallback_provider == "ollama"
    assert facade._fallback_model == DEFAULT_OLLAMA_MODEL


def test_provider_facade_uses_groq_structured_output_when_healthy():
    expected_plan = PlannerAnalysisPlan(
        operation="row_count",
        columns=[],
        group_by=[],
        metrics=[],
        filters=[{"column": "department", "operator": "eq", "value": "Sales"}],
        having=[],
        date_granularity="month",
        bands=[],
        steps=[],
    )
    primary = _FakeChatModel(structured_handler=lambda *_a: expected_plan)
    fallback = _FakeChatModel(structured_handler=lambda *_a: pytest.fail("Ollama fallback should not run"))

    facade = ProviderChatFacade(
        primary=primary,
        primary_provider="groq",
        primary_model=DEFAULT_GROQ_MODEL,
        fallback=fallback,
        fallback_provider="ollama",
        fallback_model=DEFAULT_OLLAMA_MODEL,
    )
    runnable = facade.with_structured_output(PlannerAnalysisPlan)
    result = runnable.invoke([SystemMessage(content="sys prompt"), HumanMessage(content="How many in Sales?")])

    assert isinstance(result, PlannerAnalysisPlan)
    assert result.operation == "row_count"
    assert facade.last_used_provider == "groq"
    assert facade.last_used_model == DEFAULT_GROQ_MODEL
    assert len(primary.structured_calls) == 1
    assert len(fallback.structured_calls) == 0


def test_provider_facade_falls_back_to_ollama_when_groq_fails():
    fallback_plan = PlannerAnalysisPlan(
        operation="summary",
        columns=[],
        group_by=[],
        metrics=[],
        filters=[],
        having=[],
        date_granularity="month",
        bands=[],
        steps=[],
    )

    class GroqRateLimitError(Exception):
        status_code = 429

    def fail_groq(*_a):
        raise GroqRateLimitError("rate limit")

    primary = _FakeChatModel(invoke_handler=fail_groq, structured_handler=fail_groq)
    fallback = _FakeChatModel(
        invoke_handler=lambda _m: SimpleNamespace(content="ollama-ok"),
        structured_handler=lambda *_a: fallback_plan,
    )

    sleeps: list[float] = []
    facade = ProviderChatFacade(
        primary=primary,
        primary_provider="groq",
        primary_model=DEFAULT_GROQ_MODEL,
        fallback=fallback,
        fallback_provider="ollama",
        fallback_model=DEFAULT_OLLAMA_MODEL,
        max_retries=1,
        retry_base_delay=0.01,
        sleep_fn=sleeps.append,
    )

    structured_result = facade.with_structured_output(PlannerAnalysisPlan).invoke([HumanMessage(content="summary")])
    assert structured_result.operation == "summary"
    assert facade.last_used_provider == "ollama"
    assert facade.last_used_model == DEFAULT_OLLAMA_MODEL
    assert len(primary.structured_calls) == 2
    assert len(fallback.structured_calls) == 1
    assert len(sleeps) == 1

    chat_result = facade.invoke([HumanMessage(content="hello")])
    assert chat_result.content == "ollama-ok"
    assert facade.last_used_provider == "ollama"
    assert facade.last_used_model == DEFAULT_OLLAMA_MODEL


def test_planner_analysis_plan_enforces_extra_forbid():
    with pytest.raises(ValidationError):
        PlannerAnalysisPlan.model_validate({
            "operation": "summary",
            "columns": [],
            "group_by": [],
            "having": [],
            "date_granularity": "month",
            "bands": [],
            "steps": [],
            "unexpected_extra": 1,
        })


def test_error_classification_covers_transient_and_permanent_errors():
    assert classify_llm_error(PermissionError("bad key"))[0:2] == ("auth_error", False)
    assert classify_llm_error(TimeoutError("read timed out"))[0:2] == ("timeout", True)
    assert classify_llm_error(ConnectionError("reset"))[0:2] == ("connection_error", True)
    assert classify_llm_error(ValueError("bad input"))[0:2] == ("invalid_request", False)


def test_understand_question_logs_retry_failure():
    bad_plan = PlannerAnalysisPlan(
        operation="row_count",
        columns=[],
        group_by=[],
        metrics=[],
        filters=[],
        having=[],
        date_granularity="month",
        bands=[],
        steps=[],
    )

    class FailingRetryStructured:
        def __init__(self):
            self.calls = 0

        def invoke(self, _messages):
            self.calls += 1
            if self.calls == 1:
                return bad_plan
            raise RuntimeError("retry failed")

    class StubModel:
        last_used_provider = "groq"
        last_used_model = DEFAULT_GROQ_MODEL

        def __init__(self):
            self.structured = FailingRetryStructured()

        def with_structured_output(self, _schema):
            return self.structured

    class StubTools:
        def get_dataset_context(self, batch_id):
            return {
                "batch_id": batch_id,
                "columns": [
                    {"name": "employee_id", "stored_types": ["VARCHAR"]},
                    {"name": "department", "stored_types": ["VARCHAR"]},
                ],
                "semantic_mappings": [],
            }

    nodes = AnalystNodes(
        tools=StubTools(),
        config=AnalystConfig(provider="groq", model=DEFAULT_GROQ_MODEL, groq_api_key="test"),
        model=StubModel(),
    )
    nodes_logger = logging.getLogger("langgraph_ai.nodes")
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    nodes_logger.addHandler(handler)
    try:
        nodes.understand_question({
            "question": "How many employees are in Engineering?",
            "batch_id": "11111111-1111-4111-8111-111111111111",
            "dataset_context": StubTools().get_dataset_context("11111111-1111-4111-8111-111111111111"),
        })
    finally:
        nodes_logger.removeHandler(handler)
    assert "analyst_planner_retry_failed" in stream.getvalue()


def test_make_chat_model_uses_json_schema_method_for_groq(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-key")
    cfg = AnalystConfig.from_env()
    facade = make_chat_model(cfg)

    captured_kwargs = {}

    class SpyPrimary:
        def with_structured_output(self, _schema, **kwargs):
            captured_kwargs.update(kwargs)
            return _FakeRunnable(lambda _m: PlannerAnalysisPlan(
                operation="summary", columns=[], group_by=[], metrics=[], filters=[],
                having=[], date_granularity="month", bands=[], steps=[],
            ))

    facade._primary = SpyPrimary()
    res = facade.with_structured_output(PlannerAnalysisPlan).invoke([HumanMessage(content="summary")])
    assert res.operation == "summary"
    assert captured_kwargs.get("method") == "json_schema"


def test_empty_structured_or_chat_response_falls_back_to_ollama():
    fallback_plan = PlannerAnalysisPlan(
        operation="summary", columns=[], group_by=[], metrics=[], filters=[],
        having=[], date_granularity="month", bands=[], steps=[],
    )
    primary = _FakeChatModel(
        invoke_handler=lambda _m: SimpleNamespace(content="   "),
        structured_handler=lambda *_a: None,
    )
    fallback = _FakeChatModel(
        invoke_handler=lambda _m: SimpleNamespace(content="fallback-ok"),
        structured_handler=lambda *_a: fallback_plan,
    )
    facade = ProviderChatFacade(
        primary=primary,
        primary_provider="groq",
        primary_model=DEFAULT_GROQ_MODEL,
        fallback=fallback,
        fallback_provider="ollama",
        fallback_model=DEFAULT_OLLAMA_MODEL,
        max_retries=0,
    )
    assert facade.with_structured_output(PlannerAnalysisPlan).invoke([HumanMessage(content="summary")]).operation == "summary"
    assert facade.last_used_provider == "ollama"
    assert facade.invoke([HumanMessage(content="hello")]).content == "fallback-ok"
    assert facade.last_used_provider == "ollama"


def test_retry_after_parses_groq_message_duration():
    from langgraph_ai.config import llm_retry_after

    class RateLimitError(Exception):
        status_code = 429

    err = RateLimitError("Rate limit reached. Please try again in 8.625s.")
    assert llm_retry_after(err) == 8.625


def test_long_retry_after_skips_sleep_and_ollama_timeout_does_not_inherit_429():
    class Groq429(Exception):
        status_code = 429

    class OllamaTimeout(TimeoutError):
        pass

    sleeps: list[float] = []
    primary = _FakeChatModel(
        structured_handler=lambda *_a: (_ for _ in ()).throw(Groq429("Please try again in 27.0s")),
    )
    fallback_calls = {"count": 0}

    def fail_ollama(*_a):
        fallback_calls["count"] += 1
        raise OllamaTimeout("timed out")

    fallback = _FakeChatModel(structured_handler=fail_ollama)
    facade = ProviderChatFacade(
        primary=primary,
        primary_provider="groq",
        primary_model=DEFAULT_GROQ_MODEL,
        fallback=fallback,
        fallback_provider="ollama",
        fallback_model=DEFAULT_OLLAMA_MODEL,
        max_retries=2,
        sleep_fn=sleeps.append,
    )
    with pytest.raises(OllamaTimeout) as exc_info:
        facade.with_structured_output(PlannerAnalysisPlan).invoke([HumanMessage(content="summary")])

    assert sleeps == []
    assert fallback_calls["count"] == 1
    assert classify_llm_error(exc_info.value)[0:3] == ("timeout", True, None)
