"""Tests for filtered employee-count routing, categorical profiling, planner retry, and SQL filter support."""

from __future__ import annotations

import json
import io
import logging
import uuid

import pytest

from langgraph_ai.config import AnalystConfig
from langgraph_ai.nodes import AnalystNodes, PlannerAnalysisPlan
from langgraph_ai.tools import SnowflakeAnalystTools

BATCH_ID = str(uuid.uuid4())


def _sample_context():
    return {
        "batch_id": BATCH_ID,
        "file_name": "hr_employees.csv",
        "file_format": "CSV",
        "dataset_type": "hr_employees",
        "status": "SUCCEEDED",
        "total_rows": 100,
        "valid_rows": 86,
        "rejected_rows": 5,
        "duplicate_rows": 9,
        "columns": [
            {"name": "employee_id", "stored_types": ["VARCHAR"]},
            {"name": "full_name", "stored_types": ["VARCHAR"]},
            {"name": "department", "stored_types": ["VARCHAR"]},
            {"name": "gender", "stored_types": ["VARCHAR"]},
            {"name": "job_role", "stored_types": ["VARCHAR"]},
            {"name": "hire_date", "stored_types": ["DATE"]},
            {"name": "total_working_years", "stored_types": ["NUMBER"]},
            {"name": "training_hours", "stored_types": ["NUMBER"]},
            {"name": "attendance_days", "stored_types": ["NUMBER"]},
            {"name": "work_mode", "stored_types": ["VARCHAR"]},
            {"name": "employment_status", "stored_types": ["VARCHAR"]},
            {"name": "location", "stored_types": ["VARCHAR"]},
            {"name": "age", "stored_types": ["NUMBER"]},
            {"name": "monthly_salary", "stored_types": ["NUMBER"]},
            {"name": "attrition", "stored_types": ["VARCHAR"]},
        ],
        "semantic_mappings": [],
        "outcome_values": {"attrition": {"values": ["Yes", "No"], "category_count": 2}},
        "categorical_values": {
            "department": ["Finance", "Engineering", "Sales", "IT", "Human Resources"],
            "gender": ["Female", "Male"],
            "work_mode": ["Remote", "Hybrid", "Onsite"],
            "employment_status": ["Active", "Inactive"],
            "job_role": ["Manager", "Analyst"],
        },
    }


class _StubTools:
    def __init__(self, context=None):
        self.context = context or _sample_context()
        self.config = AnalystConfig(provider="groq", model="openai/gpt-oss-20b", groq_api_key="test")

    def get_dataset_context(self, _batch_id):
        return self.context

    def get_simple_dataset_context(self, _batch_id):
        return self.context

    def cache_dataset_context(self, _context):
        pass


class _RecordingPlanner:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def with_structured_output(self, _schema):
        outer = self

        class _Runnable:
            def invoke(self, messages):
                outer.calls.append(messages)
                next_item = outer.responses.pop(0)
                if isinstance(next_item, Exception):
                    raise next_item
                return next_item

        return _Runnable()


@pytest.mark.parametrize(("question", "filters", "group_by", "metric"), [
    ("How many valid employees are in Engineering?", [{"column": "department", "operator": "eq", "value": "Engineering"}], [],
     {"function": "count_distinct", "column": "employee_id"}),
    ("How many female employees are there?", [{"column": "gender", "operator": "eq", "value": "Female"}], [],
     {"function": "count_distinct", "column": "employee_id"}),
    ("How many remote employees do we have?", [{"column": "work_mode", "operator": "eq", "value": "Remote"}], [],
     {"function": "count_distinct", "column": "employee_id"}),
    ("How many IT employees are there?", [{"column": "department", "operator": "eq", "value": "IT"}], [],
     {"function": "count_distinct", "column": "employee_id"}),
    ("How many employees are managers?", [{"column": "job_role", "operator": "eq", "value": "Manager"}], [],
     {"function": "count_distinct", "column": "employee_id"}),
    ("How many employees are older than 40?", [{"column": "age", "operator": "gt", "value": "40"}], [],
     {"function": "count_distinct", "column": "employee_id"}),
    ("Count valid employees by department", [], ["department"],
     {"function": "count_distinct", "column": "employee_id"}),
])
def test_conditioned_employee_counts_preserve_intent_filters_grouping_and_distinct_id(question, filters, group_by, metric):
    expected_plan = PlannerAnalysisPlan(
        operation="group_by" if group_by else "aggregate",
        columns=[],
        group_by=group_by,
        metrics=[metric],
        filters=filters,
        having=[],
        date_granularity="month",
        bands=[],
        steps=[],
    )
    model = _RecordingPlanner([expected_plan])
    nodes = AnalystNodes(
        tools=_StubTools(),
        config=AnalystConfig(provider="groq", model="openai/gpt-oss-20b", groq_api_key="test"),
        model=model,
    )
    result = nodes.understand_question({
        "question": question,
        "batch_id": BATCH_ID,
        "dataset_context": _sample_context(),
    })
    assert result.get("intent") not in {"employee_count", "valid_employee_count"}
    assert result.get("model_status") != "deterministic_schema_count"
    assert len(model.calls) in {0, 1}  # Simple group plans may be compiled deterministically.
    assert result["analysis_plan"]["operation"] == ("group_by" if group_by else "aggregate")
    assert result["analysis_plan"]["group_by"] == group_by
    assert result["analysis_plan"]["metrics"][0]["function"] == "count_distinct"
    assert result["analysis_plan"]["metrics"][0]["column"] == "employee_id"
    assert [(item["column"], item["value"]) for item in result["analysis_plan"].get("filters", [])] == [
        (item["column"], item["value"]) for item in filters
    ]
    assert result.get("error_code") in {None, ""}


@pytest.mark.parametrize("question", [
    "How many valid employees are in Engineering?",
    "How many female employees are there?",
    "How many remote employees are in the dataset?",
    "How many employees are managers?",
])
def test_provider_failure_never_falls_back_to_whole_dataset_employee_count(question):
    model = _RecordingPlanner([RuntimeError("Provider temporary failure")])
    nodes = AnalystNodes(
        tools=_StubTools(),
        config=AnalystConfig(provider="groq", model="openai/gpt-oss-20b", groq_api_key="test"),
        model=model,
    )
    result = nodes.understand_question({
        "question": question,
        "batch_id": BATCH_ID,
        "dataset_context": _sample_context(),
    })
    assert result.get("intent") not in {"employee_count", "valid_employee_count"}
    assert result.get("model_status") != "fallback"


def test_provider_503_uses_sdk_code_and_does_not_log_exception_text():
    class ProviderServerError(Exception):
        code = 503

    model = _RecordingPlanner([ProviderServerError("synthetic-sensitive-error-text")])
    nodes = AnalystNodes(
        tools=_StubTools(),
        config=AnalystConfig(provider="groq", model="openai/gpt-oss-20b", groq_api_key="test"),
        model=model,
    )
    log_stream = io.StringIO()
    handler = logging.StreamHandler(log_stream)
    logger = logging.getLogger("langgraph_ai.nodes")
    logger.addHandler(handler)
    try:
        nodes.understand_question({
            "question": "How many employees are managers?",
            "batch_id": BATCH_ID,
            "dataset_context": _sample_context(),
        })
    finally:
        logger.removeHandler(handler)

    log_output = log_stream.getvalue()
    assert "status_code=503" in log_output
    assert "synthetic-sensitive-error-text" not in log_output


def test_planner_payload_excludes_sensitive_fields_and_retries_on_validation_error():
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
    good_plan = PlannerAnalysisPlan(
        operation="aggregate",
        columns=[],
        group_by=[],
        metrics=[{"function": "count_distinct", "column": "employee_id"}],
        filters=[{"column": "gender", "operator": "eq", "value": "Female"}],
        having=[],
        date_granularity="month",
        bands=[],
        steps=[],
    )
    model = _RecordingPlanner([bad_plan, good_plan])
    nodes = AnalystNodes(
        tools=_StubTools(),
        config=AnalystConfig(provider="groq", model="openai/gpt-oss-20b", groq_api_key="test"),
        model=model,
    )
    result = nodes.understand_question({
        "question": "How many female employees are there?",
        "batch_id": BATCH_ID,
        "dataset_context": _sample_context(),
    })
    assert len(model.calls) == 2
    payload = json.loads(model.calls[0][-1].content)
    assert "categorical_values" not in payload
    assert "outcome_values" not in payload
    assert "batch_id" not in payload
    assert "file_name" not in payload
    assert result["analysis_plan"]["operation"] == "aggregate"
    assert result["analysis_plan"]["filters"] == [{"column": "gender", "operator": "eq", "value": "Female"}]


def test_categorical_profiling_excludes_sensitive_hr_values():
    captured = {}
    tools = object.__new__(SnowflakeAnalystTools)
    tools._rows = lambda _sql, params: captured.setdefault("params", params) and []

    SnowflakeAnalystTools.get_categorical_values(
        tools,
        BATCH_ID,
        [
            {"name": "department", "stored_types": ["VARCHAR"]},
            {"name": "salary", "stored_types": ["NUMBER"]},
            {"name": "gender", "stored_types": ["VARCHAR"]},
            {"name": "employee_email", "stored_types": ["VARCHAR"]},
            {"name": "bank_account", "stored_types": ["VARCHAR"]},
            {"name": "medical_condition", "stored_types": ["VARCHAR"]},
            {"name": "work_mode", "stored_types": ["VARCHAR"]},
        ],
    )

    profiled_columns = list(captured["params"][2:-1])
    assert profiled_columns == ["department", "work_mode"]


def test_planner_question_redacts_direct_identifiers():
    from langgraph_ai.nodes import _redact_planner_question

    redacted = _redact_planner_question(
        "Find the salary for John Doe, employee ID EID-10827, "
        "email john.doe@example.test, and phone 555-123-4567."
    )

    assert "John Doe" not in redacted
    assert "EID-10827" not in redacted
    assert "john.doe@example.test" not in redacted
    assert "555-123-4567" not in redacted


def test_legacy_answer_does_not_send_evidence_to_llm():
    class MustNotCallModel:
        called = False

        def invoke(self, _messages):
            self.called = True
            raise AssertionError("row-level evidence must not be sent to LLM")

    model = MustNotCallModel()
    nodes = AnalystNodes(
        tools=_StubTools(),
        config=AnalystConfig(provider="groq", model="openai/gpt-oss-20b", groq_api_key="test"),
        model=model,
    )
    result = nodes.response({
        "intent": "custom_legacy_analysis",
        "question": "Summarize this result",
        "batch_id": BATCH_ID,
        "supporting_data": {
            "batch_id": BATCH_ID,
            "rows": [{"employee_email": "synthetic@example.test"}],
        },
    })

    assert "synthetic@example.test" not in result["answer"]
    assert model.called is False


@pytest.mark.parametrize(("question", "expected_filters"), [
    ("How many female employees are there?", [("gender", "Female")]),
    ("How many male employees are in IT?", [("gender", "Male"), ("department", "IT")]),
    ("How many female employees are in Finance?", [("gender", "Female"), ("department", "Finance")]),
    ("How many active female employees are in Finance?", [
        ("gender", "Female"), ("department", "Finance"), ("employment_status", "Active"),
    ]),
    ("How many remote employees do we have?", [("work_mode", "Remote")]),
])
def test_observed_category_filters_are_deterministically_completed_and_validated(question, expected_filters):
    context = _sample_context()
    assert not AnalystNodes._simple_schema_question(question)
    initial = {
        "operation": "aggregate",
        "metrics": [{"function": "count_distinct", "column": "employee_id"}],
        "filters": [],
    }
    completed = AnalystNodes._complete_observed_category_filters(question, initial, context)
    assert sorted((item["column"], item["value"]) for item in completed["filters"]) == sorted(expected_filters)
    nodes = AnalystNodes(_StubTools(context), AnalystConfig(provider="none"), model=None)
    assert nodes._validate_plan_semantics(question, completed, context) is None


def test_missing_observed_category_filter_is_rejected_instead_of_answering_generic_count():
    context = _sample_context()
    question = "How many female employees are in Finance?"
    incomplete = {"operation": "aggregate", "metrics": [
        {"function": "count_distinct", "column": "employee_id"},
    ], "filters": [{"column": "department", "operator": "eq", "value": "Finance"}]}
    nodes = AnalystNodes(_StubTools(context), AnalystConfig(provider="none"), model=None)
    error = nodes._validate_plan_semantics(question, incomplete, context)
    assert error and "gender = Female" in error


def test_conflicting_category_filter_is_rejected_not_silently_rewritten():
    context = _sample_context()
    question = "How many female employees are in Finance?"
    incorrect = {"operation": "aggregate", "metrics": [
        {"function": "count_distinct", "column": "employee_id"},
    ], "filters": [
        {"column": "gender", "operator": "eq", "value": "Male"},
        {"column": "department", "operator": "eq", "value": "Finance"},
    ]}
    completed = AnalystNodes._complete_observed_category_filters(question, incorrect, context)
    assert completed["filters"] == incorrect["filters"]
    nodes = AnalystNodes(_StubTools(context), AnalystConfig(provider="none"), model=None)
    error = nodes._validate_plan_semantics(question, completed, context)
    assert error and "gender = Female" in error


def test_observed_category_bound_to_wrong_column_is_rejected():
    context = _sample_context()
    question = "How many employees are in Finance?"
    incorrect = {"operation": "aggregate", "metrics": [
        {"function": "count_distinct", "column": "employee_id"},
    ], "filters": [{"column": "location", "operator": "eq", "value": "Finance"}]}
    completed = AnalystNodes._complete_observed_category_filters(question, incorrect, context)
    assert completed["filters"] == incorrect["filters"]
    nodes = AnalystNodes(_StubTools(context), AnalystConfig(provider="none"), model=None)
    error = nodes._validate_plan_semantics(question, completed, context)
    assert error and "department = Finance" in error


@pytest.mark.parametrize(("question", "column", "operator", "value"), [
    ("How many employees are older than 40?", "age", "gt", "40"),
    ("How many employees have more than 10 years of experience?", "total_working_years", "gt", "10"),
    ("How many employees earn above 70000 salary?", "monthly_salary", "gt", "70000"),
    ("How many employees have at least 20 training hours?", "training_hours", "gte", "20"),
])
def test_numeric_threshold_semantics_require_matching_schema_filter(question, column, operator, value):
    context = _sample_context()
    plan = {"operation": "aggregate", "metrics": [
        {"function": "count_distinct", "column": "employee_id"},
    ], "filters": [{"column": column, "operator": operator, "value": value}]}
    nodes = AnalystNodes(_StubTools(context), AnalystConfig(provider="none"), model=None)
    assert nodes._requested_numeric_condition(question, context) == (column, operator, value)
    assert nodes._validate_plan_semantics(question, plan, context) is None
    plan["filters"] = []
    error = nodes._validate_plan_semantics(question, plan, context)
    assert error and "numeric condition" in error


def test_date_filtering_requires_selected_schema_date_condition():
    context = _sample_context()
    question = "How many employees were hired after 2023?"
    plan = {"operation": "aggregate", "metrics": [
        {"function": "count_distinct", "column": "employee_id"},
    ], "filters": [{"column": "hire_date", "operator": "date_gte", "value": "2024-01-01"}]}
    nodes = AnalystNodes(_StubTools(context), AnalystConfig(provider="none"), model=None)
    assert nodes._validate_plan_semantics(question, plan, context) is None
    plan["filters"] = []
    error = nodes._validate_plan_semantics(question, plan, context)
    assert error and "hire-date filter" in error


@pytest.mark.parametrize("operation", ["aggregate", "group_by", "top_n"])
def test_employee_counts_require_distinct_discovered_identifier_for_every_aggregate_shape(operation):
    context = _sample_context()
    plan = {
        "operation": operation,
        "group_by": ["department"] if operation != "aggregate" else [],
        "metrics": [{"function": "count", "column": None}],
    }
    nodes = AnalystNodes(_StubTools(context), AnalystConfig(provider="none"), model=None)
    error = nodes._validate_plan_semantics("Count employees by department", plan, context)
    assert error and "employee_id" in error and "COUNT(*)" in error


def test_employee_count_identifier_can_be_resolved_from_validated_semantic_mapping():
    context = _sample_context()
    context["columns"] = [item for item in context["columns"] if item["name"] != "employee_id"]
    context["columns"].append({"name": "person_key_opaque", "stored_types": ["VARCHAR"]})
    context["semantic_mappings"] = [{
        "column_name": "person_key_opaque",
        "semantic_name": "Employee Identifier",
        "aliases": ["Staff ID"],
    }]
    plan = {"operation": "aggregate", "metrics": [
        {"function": "count_distinct", "column": "person_key_opaque"},
    ]}
    nodes = AnalystNodes(_StubTools(context), AnalystConfig(provider="none"), model=None)
    assert nodes._validate_plan_semantics("How many employees are there?", plan, context) is None


def test_employee_count_without_unambiguous_identifier_fails_explicitly():
    context = _sample_context()
    context["columns"] = [item for item in context["columns"] if item["name"] != "employee_id"]
    plan = {"operation": "aggregate", "metrics": [{"function": "count", "column": None}]}
    nodes = AnalystNodes(_StubTools(context), AnalystConfig(provider="none"), model=None)
    error = nodes._validate_plan_semantics("How many employees are there?", plan, context)
    assert error and "unambiguous employee identifier" in error


class _SQLCapturingClient:
    def __init__(self, rows=None):
        self.queries = []
        self.rows = rows if rows is not None else []

    def fetch_all(self, sql, params=()):
        self.queries.append((sql, params))
        if "COUNT_IF(" in sql and "TRY_TO_DOUBLE" in sql and "GROUP BY" not in sql:
            return [(10,)]
        return list(self.rows)


def test_execute_analysis_plan_applies_filters_to_extrema_and_other_operations():
    client = _SQLCapturingClient(rows=[("E101", "Engineering", 95000)])
    tools = SnowflakeAnalystTools(
        client=client,
        config=AnalystConfig(provider="groq", model="openai/gpt-oss-20b", groq_api_key="test"),
    )
    tools.cache_dataset_context(_sample_context())

    res = tools.execute_analysis_plan(BATCH_ID, {
        "operation": "extrema_records",
        "columns": ["employee_id", "department", "monthly_salary"],
        "sort_by": "monthly_salary",
        "sort_direction": "desc",
        "filters": [{"column": "department", "operator": "eq", "value": "Engineering"}],
    })
    assert res["rows"] == [{"employee_id": "E101", "department": "Engineering", "monthly_salary": 95000}]
    sql, params = client.queries[-1]
    assert "LOWER(TRIM(GET(C.CLEAN_DATA, %s)::STRING)) = %s" in sql
    assert "engineering" in params


def test_execute_analysis_plan_handles_records_without_columns_and_filter_without_metrics():
    client = _SQLCapturingClient(rows=[("E101", "Alice", "Engineering", "Remote", "Engineer", 95000, "New York", "No")])
    tools = SnowflakeAnalystTools(
        client=client,
        config=AnalystConfig(provider="groq", model="openai/gpt-oss-20b", groq_api_key="test"),
    )
    tools.cache_dataset_context(_sample_context())

    res = tools.execute_analysis_plan(BATCH_ID, {
        "operation": "filter",
        "columns": [],
        "metrics": [],
        "filters": [{"column": "department", "operator": "eq", "value": "Engineering"}],
    })
    assert res["operation"] == "records"
    assert len(res["columns"]) > 0
    assert len(res["rows"]) == 1
