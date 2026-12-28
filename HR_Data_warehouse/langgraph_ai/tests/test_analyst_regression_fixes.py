"""Regression tests for Groq/Ollama resilience, deterministic HR routing, and failure-stage isolation."""

from __future__ import annotations

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.messages import HumanMessage

from langgraph_ai.agent import AnalystAgent
from langgraph_ai.config import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_OLLAMA_MODEL,
    AnalystConfig,
    ProviderChatFacade,
    classify_llm_error,
)
from langgraph_ai.nodes import AnalystNodes, PlannerAnalysisPlan
from langgraph_ai.snowflake_client import SQLValidationError, SnowflakeClient
from langgraph_ai.tools import SnowflakeAnalystTools


BATCH_ID = "11111111-1111-4111-8111-111111111111"


class _RecordingCursor:
    def __init__(self, handler):
        self._handler = handler
        self._rows = []

    def execute(self, sql, params=(), timeout=None):
        self._rows = self._handler(sql, params)

    def fetchall(self):
        return list(self._rows)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _RecordingConnection:
    def __init__(self, handler):
        self._handler = handler

    def cursor(self):
        return _RecordingCursor(self._handler)

    def close(self):
        pass


def _make_hr_tools(executed_queries: list[tuple[str, tuple]] | None = None):
    queries = executed_queries if executed_queries is not None else []
    sample_record = {
        "employee_id": "E001",
        "employee_name": "Asha Rao",
        "department": "Engineering",
        "gender": "Female",
        "employment_status": "On Leave",
        "salary": 110000,
        "hire_date": "2024-03-15",
    }

    def handler(sql, params):
        queries.append((sql, tuple(params)))
        upper = sql.upper()
        low_params = str(params).lower()
        if "APP_UPLOAD_BATCH" in upper:
            return [(BATCH_ID, "hr_employees.csv", "csv", "hr", "SUCCEEDED", 10, 10, 8, 2, 0, 8)]
        if "LATERAL FLATTEN" in upper and "GROUP BY 1,2" in upper:
            return [
                ("employee_id", "VARCHAR", 8),
                ("employee_name", "VARCHAR", 8),
                ("department", "VARCHAR", 8),
                ("gender", "VARCHAR", 8),
                ("employment_status", "VARCHAR", 8),
                ("salary", "NUMBER", 8),
                ("hire_date", "DATE", 8),
            ]
        if "COUNT(DISTINCT F.KEY::STRING)" in upper:
            return [(7,)]
        if "DISTINCT" in upper and "F.KEY::STRING IN" in upper:
            return [("employment_status", "Active"), ("employment_status", "On Leave"), ("gender", "Male"), ("gender", "Female")]
        if "GROUP BY" in upper and "'gender'" in low_params:
            return [("Female", 5), ("Male", 3)]
        if "GROUP BY" in upper and "'department'" in low_params and "AVG(" in upper:
            return [("Engineering", 110000.0), ("Finance", 95000.0)]
        if "GROUP BY" in upper and "'department'" in low_params:
            return [("Engineering", 5), ("Finance", 3)]
        if "COUNT(DISTINCT" in upper:
            return [(2,)]
        if "CLEAN_DATA" in upper:
            # Projected records query: params contains projected column names before batch_id/VALID/filter values.
            field_count = len(upper.split("AS FIELD_")) - 1
            projected_cols = [str(p) for p in params[:field_count]]
            return [tuple(sample_record.get(col, "N/A") for col in projected_cols)]
        return []

    client = SnowflakeClient(connection_factory=lambda: _RecordingConnection(handler))
    tools = SnowflakeAnalystTools(client=client, config=AnalystConfig(provider="none"))
    return tools, queries


def _make_rich_gold_tools(executed_queries: list[tuple[str, tuple]] | None = None, *, empty_results: bool = False):
    queries = executed_queries if executed_queries is not None else []
    sample_record = {
        "employee_id": "HR1001",
        "employee_name": "Aarav Sharma",
        "department": "Engineering",
        "location": "Chennai",
        "employment_status": "Active",
        "monthly_salary": 95000,
        "attendance_days": 22,
        "training_hours": 40,
        "job_satisfaction": 4,
        "hire_date": "2025-06-15",
    }

    def handler(sql, params):
        queries.append((sql, tuple(params)))
        upper = sql.upper()
        low_params = str(params).lower()
        if "APP_UPLOAD_BATCH" in upper:
            return [(BATCH_ID, "hr_gold.csv", "csv", "hr", "SUCCEEDED", 10, 10, 10, 0, 0, 10)]
        if "LATERAL FLATTEN" in upper and "GROUP BY 1,2" in upper:
            return [
                ("attendance_days", "NUMBER", 10),
                ("department", "VARCHAR", 10),
                ("employee_id", "VARCHAR", 10),
                ("employee_name", "VARCHAR", 10),
                ("employment_status", "VARCHAR", 10),
                ("hire_date", "DATE", 10),
                ("job_satisfaction", "NUMBER", 10),
                ("location", "VARCHAR", 10),
                ("monthly_salary", "NUMBER", 10),
                ("training_hours", "NUMBER", 10),
            ]
        if "COUNT(DISTINCT F.KEY::STRING)" in upper:
            return [(10,)]
        if "DISTINCT" in upper and "F.KEY::STRING IN" in upper:
            return [("department", "Engineering"), ("department", "Human Resources"), ("location", "Chennai")]
        if empty_results:
            return []
        if "HAVING" in upper and "'attendance_days'" in low_params:
            return [("Human Resources", 18.0), ("Sales", 18.0)]
        if "EXTREMA_RANK = 1" in upper and "'training_hours'" in low_params:
            return [("HR1001", "Aarav Sharma", 40)]
        if "MAX(" in upper and "'hire_date'" in low_params:
            return [("Engineering", "2025-06-15")]
        if "GROUP BY" in upper and "'department'" in low_params and "'training_hours'" in low_params and "'job_satisfaction'" in low_params:
            return [("Engineering", 32.5, 4.2), ("Finance", 20.0, 3.8)]
        if "GROUP BY" in upper and "'department'" in low_params and "AVG(" in upper:
            return [("Engineering", 95000.0), ("Finance", 78000.0)]
        if "GROUP BY" in upper and "'location'" in low_params and "AVG(" in upper:
            return [("Chennai", 95000.0), ("Bengaluru", 88000.0)]
        if "DIFF_FROM_AVG" in upper:
            return [("HR1001", "Aarav Sharma", 95000, 82000.0, 13000.0)]
        if "COUNT(DISTINCT" in upper:
            return [(4,)]
        return []

    client = SnowflakeClient(connection_factory=lambda: _RecordingConnection(handler))
    tools = SnowflakeAnalystTools(client=client, config=AnalystConfig(provider="none"))
    return tools, queries


@pytest.fixture(autouse=True)
def _disable_langsmith_network(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "false")


class _UnexpectedLLMModel:
    """Raises if deterministic routing fails to intercept a simple HR question."""

    def invoke(self, *_args, **_kwargs):
        raise AssertionError("LLM should not be called for deterministic HR questions.")

    def with_structured_output(self, *_args, **_kwargs):
        return self


def test_default_groq_and_ollama_models():
    assert DEFAULT_GROQ_MODEL == "openai/gpt-oss-20b"
    assert DEFAULT_OLLAMA_MODEL == "qwen2.5:3b"


@pytest.mark.parametrize(
    ("question", "expected_op", "expected_fragment"),
    [
        ("List employees on leave.", "records", "matching valid employee record"),
        ("Count employees on leave.", "aggregate", "2"),
        ("Male and female employee counts.", "group_by", "Female"),
        ("Department-wise employee counts.", "group_by", "Engineering"),
        ("Average salary by department.", "group_by", "Engineering"),
        ("Employees hired after 2022.", "records", "matching valid employee record"),
        ("Dataset column count.", None, "7 columns"),
        ("List all valid employee details.", "records", "matching valid employee record"),
    ],
)
def test_eight_hr_questions_route_deterministically_with_batch_isolation(question, expected_op, expected_fragment):
    # Verify both when Groq is configured (must not be called) and when model is None.
    for model in (_UnexpectedLLMModel(), None):
        queries: list[tuple[str, tuple]] = []
        tools, queries = _make_hr_tools(queries)
        cfg = AnalystConfig(provider="groq", model=DEFAULT_GROQ_MODEL, groq_api_key="test") if model else AnalystConfig(provider="none")
        agent = AnalystAgent(tools=tools, config=cfg, model=model)
        result = agent.ask(BATCH_ID, question)
        assert not result.get("error_code"), f"Unexpected error for {question!r}: {result}"
        assert expected_fragment.lower() in result["answer"].lower()
        assert queries, f"Expected SQL queries to execute for {question!r}"
        for sql, params in queries:
            assert "batch_id = %s" in sql.lower()
            assert BATCH_ID in params
        if expected_op is not None and result.get("supporting_data"):
            assert result["supporting_data"].get("operation") == expected_op
            if expected_op == "records":
                assert result["supporting_data"]["rows"][0]["employee_name"] == "Asha Rao"


def test_gender_count_does_not_invent_missing_gender_column():
    tools = SnowflakeAnalystTools(config=AnalystConfig(provider="none"))
    context = {
        "batch_id": BATCH_ID,
        "dataset_type": "hr",
        "columns": [
            {"name": "employee_id", "stored_types": ["VARCHAR"]},
            {"name": "department", "stored_types": ["VARCHAR"]},
        ],
        "semantic_mappings": [],
    }
    plan = AnalystNodes._schema_grounded_ordinary_plan("Male and female employee counts.", context)
    assert plan is None


def test_gender_count_validator_rejects_ungrouped_total():
    context = {
        "batch_id": BATCH_ID,
        "columns": [
            {"name": "employee_id", "stored_types": ["VARCHAR"]},
            {"name": "gender", "stored_types": ["VARCHAR"]},
        ],
        "semantic_mappings": [],
    }
    err = AnalystNodes._validate_plan_semantics(
        "Male and female employee counts.",
        {"operation": "aggregate", "metrics": [{"function": "count_distinct", "column": "employee_id"}], "group_by": []},
        context,
    )
    assert err is not None
    assert "gender" in err.lower()


def test_provider_retries_transient_timeout_503_and_429_respecting_retry_after():
    class ReadTimeout(TimeoutError):
        pass

    class ServerError(Exception):
        def __init__(self, msg, code):
            super().__init__(msg)
            self.code = code

    class ClientError(Exception):
        def __init__(self, msg, code, headers=None):
            super().__init__(msg)
            self.code = code
            self.headers = headers or {}

    sleeps: list[float] = []
    attempts = {"count": 0}

    class FlakyModel:
        def invoke(self, *_args, **_kwargs):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise ReadTimeout("read timed out")
            if attempts["count"] == 2:
                raise ServerError("503 unavailable", 503)
            if attempts["count"] == 3:
                raise ClientError("429 rate limited", 429, headers={"Retry-After": "2"})
            return SimpleNamespace(content="ok")

    model = ProviderChatFacade(
        primary=FlakyModel(),
        primary_provider="groq",
        primary_model=DEFAULT_GROQ_MODEL,
        max_retries=3,
        retry_base_delay=0.1,
        retry_max_delay=5.0,
        sleep_fn=sleeps.append,
    )
    resp = model.invoke([HumanMessage(content="hello")])
    assert resp.content == "ok"
    assert attempts["count"] == 4
    assert len(sleeps) == 3
    assert sleeps[2] >= 2.0  # Respected Retry-After: 2


@pytest.mark.parametrize("status_code", [401, 403, 400, 422])
def test_provider_does_not_retry_permanent_auth_or_invalid_request_errors(status_code):
    class PermanentError(Exception):
        def __init__(self, code):
            super().__init__(f"status {code}")
            self.code = code

    attempts = {"count": 0}
    sleeps: list[float] = []

    class PermanentFailModel:
        def invoke(self, *_args, **_kwargs):
            attempts["count"] += 1
            raise PermanentError(status_code)

    model = ProviderChatFacade(
        primary=PermanentFailModel(),
        primary_provider="groq",
        primary_model=DEFAULT_GROQ_MODEL,
        max_retries=3,
        sleep_fn=sleeps.append,
    )
    with pytest.raises(PermanentError):
        model.invoke([HumanMessage(content="hello")])
    assert attempts["count"] == 1
    assert sleeps == []


@pytest.mark.parametrize(
    ("exc_factory", "expected_tag"),
    [
        (lambda: TimeoutError("Provider ReadTimeout"), "[timeout]"),
        (lambda: type("ServerError", (Exception,), {"code": 503})("unavailable"), "[service_unavailable]"),
        (lambda: type("ClientError", (Exception,), {"code": 429})("rate limit"), "[rate_limit]"),
    ],
)
def test_provider_planner_exhaustion_reports_distinct_failure_without_fabricating_results(exc_factory, expected_tag):
    sleeps: list[float] = []

    class AlwaysFailModel:
        def invoke(self, *_args, **_kwargs):
            raise exc_factory()

        def with_structured_output(self, *_args, **_kwargs):
            return self

    model = ProviderChatFacade(
        primary=AlwaysFailModel(),
        primary_provider="groq",
        primary_model=DEFAULT_GROQ_MODEL,
        max_retries=2,
        retry_base_delay=0.01,
        sleep_fn=sleeps.append,
    )
    tools, _ = _make_hr_tools()
    agent = AnalystAgent(
        tools=tools,
        config=AnalystConfig(provider="groq", model=DEFAULT_GROQ_MODEL, groq_api_key="test"),
        model=model,
    )
    result = agent.ask(BATCH_ID, "Correlate job_satisfaction with training_hours using custom regression")
    assert result["error_code"] == "DYNAMIC_ANALYSIS_UNAVAILABLE"
    assert result["supporting_data"] is None
    assert expected_tag in result["answer"]
    assert len(sleeps) == 2


def test_distinguishes_sql_validation_sql_generation_and_snowflake_execution_failures():
    nodes = AnalystNodes(tools=None, config=AnalystConfig(provider="none"))

    class ValidationFailTools:
        def execute_analysis_plan(self, _batch_id, _plan):
            raise SQLValidationError("Every analyst query must be scoped to the selected batch ID.")

    nodes.tools = ValidationFailTools()
    res_val = nodes.analysis({"batch_id": BATCH_ID, "selected_tool": "execute_analysis_plan", "analysis_plan": {"operation": "summary"}})
    assert res_val["error_code"] == "SQL_VALIDATION_FAILED"

    class GenerationFailTools:
        def execute_analysis_plan(self, _batch_id, _plan):
            raise ValueError("Unsupported plan metric configuration")

    nodes.tools = GenerationFailTools()
    res_gen = nodes.analysis({"batch_id": BATCH_ID, "selected_tool": "execute_analysis_plan", "analysis_plan": {"operation": "summary"}})
    assert res_gen["error_code"] == "SQL_GENERATION_FAILED"

    class ExecutionFailTools:
        def execute_analysis_plan(self, _batch_id, _plan):
            raise RuntimeError("Snowflake warehouse suspended")

    nodes.tools = ExecutionFailTools()
    res_exec = nodes.analysis({"batch_id": BATCH_ID, "selected_tool": "execute_analysis_plan", "analysis_plan": {"operation": "summary"}})
    assert res_exec["error_code"] == "ANALYSIS_FAILED"


@pytest.mark.parametrize(
    ("question", "expected_op", "expected_sql_fragment", "expected_answer_fragment"),
    [
        ("Find departments with average attendance below 20 days.", "group_by", "HAVING", "Human Resources"),
        ("Who is the employee with the highest training hours?", "extrema_records", "EXTREMA_RANK = 1", "Aarav Sharma"),
        ("Which department has the most recently hired employee?", "top_n", "MAX(", "Engineering"),
        ("What is the average salary by department?", "group_by", "AVG(", "Engineering"),
        ("List employees earning above the overall average salary.", "above_global_avg", "GLOBAL_AVG", "Aarav Sharma"),
        ("How many employees were hired in 2025?", "aggregate", "TRY_TO_DATE", "4"),
        ("Which location has the highest average salary?", "top_n", "AVG(", "Chennai"),
        ("Compare training hours and job satisfaction by department.", "group_by", "AVG(", "Engineering"),
    ],
)
def test_section9_eight_gold_json_questions_sql_and_natural_language(
    question, expected_op, expected_sql_fragment, expected_answer_fragment,
):
    queries: list[tuple[str, tuple]] = []
    tools, queries = _make_rich_gold_tools(queries)
    agent = AnalystAgent(
        tools=tools,
        config=AnalystConfig(provider="groq", model=DEFAULT_GROQ_MODEL, groq_api_key="test"),
        model=_UnexpectedLLMModel(),
    )
    result = agent.ask(BATCH_ID, question)
    assert not result.get("error_code"), f"Unexpected error for {question!r}: {result}"
    assert result["supporting_data"]["operation"] == expected_op
    assert expected_answer_fragment in result["answer"]
    assert not result["answer"].startswith("Snowflake returned")
    assert any(expected_sql_fragment in sql.upper() and "GET(C.CLEAN_DATA" in sql.upper() for sql, _ in queries)
    for sql, params in queries:
        assert "batch_id = %s" in sql.lower()
        assert BATCH_ID in params


def test_gold_json_discovery_falls_back_to_fact_when_silver_schema_empty():
    queries = []

    def handler(sql, params):
        queries.append((sql, tuple(params)))
        upper = sql.upper()
        if "APP_UPLOAD_BATCH" in upper:
            return [(BATCH_ID, "gold_only.csv", "csv", "hr", "SUCCEEDED", 5, 5, 5, 0, 0, 5)]
        if "APP_CLEAN_RECORD" in upper and "LATERAL FLATTEN" in upper:
            return [] if "GROUP BY 1,2" in upper else [(0,)]
        if "APP_FACT_HR_RECORD" in upper and "LATERAL FLATTEN" in upper:
            return [("attendance_days", "NUMBER", 5), ("department", "VARCHAR", 5)] if "GROUP BY 1,2" in upper else [(2,)]
        return []

    client = SnowflakeClient(connection_factory=lambda: _RecordingConnection(handler))
    tools = SnowflakeAnalystTools(client=client, config=AnalystConfig(provider="none"))
    ctx = tools.get_simple_dataset_context(BATCH_ID)
    assert [c["name"] for c in ctx["columns"]] == ["attendance_days", "department"]
    assert ctx["column_sources"]["attendance_days"]["source"] == "json"
    assert "EMPLOYEE_NUMBER" in ctx["gold_physical_columns"]


def test_missing_json_field_returns_clear_unavailable_without_fabricating():
    tools, _ = _make_hr_tools()  # Has no attendance_days or training_hours
    agent = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=None)
    result = agent.ask(BATCH_ID, "Find departments with average attendance below 20 days.")
    assert result["supporting_data"] is None
    assert result["error_code"] in {"DYNAMIC_ANALYSIS_UNAVAILABLE", "COLUMN_UNAVAILABLE", "UNSUPPORTED_QUESTION"}


def test_empty_having_result_produces_clear_natural_language_message():
    tools, _ = _make_rich_gold_tools(empty_results=True)
    agent = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=None)
    result = agent.ask(BATCH_ID, "Find departments with average attendance below 20 days.")
    assert not result.get("error_code")
    assert "no department met the specified threshold" in result["answer"].lower()
