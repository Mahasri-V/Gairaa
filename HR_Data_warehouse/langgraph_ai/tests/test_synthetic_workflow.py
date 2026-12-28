"""Offline synthetic end-to-end checks for the analyst plan and SQL path.

All records and warehouse responses in this module are fictional. Trace contexts
are replaced locally so these tests cannot submit anything to LangSmith.
"""

from __future__ import annotations

from contextlib import nullcontext
from uuid import uuid4

import pytest
from langsmith import tracing_context

from langgraph_ai import nodes as nodes_module
from langgraph_ai import tools as tools_module
from langgraph_ai.config import AnalystConfig
from langgraph_ai.graph import build_graph
from langgraph_ai.nodes import AnalysisPlan, AnalystNodes, PlannerAnalysisPlan
from langgraph_ai.tools import SnowflakeAnalystTools


BATCH = str(uuid4())
SYNTHETIC_SCHEMA = [
    {"name": "employee_id", "stored_types": ["VARCHAR"]},
    {"name": "employee_name", "stored_types": ["VARCHAR"]},
    {"name": "department", "stored_types": ["VARCHAR"]},
    {"name": "monthly_salary", "stored_types": ["NUMBER"]},
    {"name": "hire_date", "stored_types": ["DATE"]},
    {"name": "location", "stored_types": ["VARCHAR"]},
    {"name": "employment_status", "stored_types": ["VARCHAR"]},
]


class SyntheticCursor:
    """Returns only fixture rows and records the SQL contract for assertions."""

    def __init__(self):
        self.active_case = None
        self.calls = []
        self.rows = {
            "finance_count": [(2,)],
            "finance_records": [("SYN-01", "Fictional One", "Finance", 7200)],
            "salary_by_department": [("Finance", 7200.0), ("People", 6100.0)],
            "highest_paid": [
                (f"Fictional {n}", "Finance", 9000 - n * 100)
                for n in range(1, 6)
            ],
            "joined_before_2024": [(3,)],
            "salary_by_location": [("North", 5000, 9000, 7000.0), ("South", 4500, 8000, 6250.0)],
            "highest_avg_department": [("Finance", 7200.0)],
            "status_counts": [("Active", 4), ("Leave", 1), ("Exited", 1)],
        }

    def fetch_all(self, sql, params=()):
        self.calls.append((sql, tuple(params)))
        assert "SELECT" in sql.upper() or sql.lstrip().upper().startswith("WITH")
        assert "BATCH_ID = %s" in sql
        assert BATCH in params
        assert not any(word in sql.upper() for word in ("INSERT ", "UPDATE ", "DELETE ", "DROP ", "TRUNCATE "))
        return list(self.rows[self.active_case])


class SyntheticTools(SnowflakeAnalystTools):
    def __init__(self, cursor):
        self.config = AnalystConfig(provider="none", max_result_rows=100)
        self.client = cursor
        self._context_cache = {}
        self._context_cache_lock = __import__("threading").RLock()
        self.active_case = None

    def get_dataset_context(self, batch_id):
        return {"batch_id": batch_id, "dataset_type": "synthetic_people", "status": "SUCCEEDED",
                "columns": SYNTHETIC_SCHEMA, "semantic_mappings": []}

    def get_simple_dataset_context(self, batch_id):
        return self.get_dataset_context(batch_id)

    def execute_analysis_plan(self, batch_id, plan):
        self.client.active_case = self.active_case
        return super().execute_analysis_plan(batch_id, plan)


CASES = [
    ("finance_count", "How many employees are in Finance?",
     {"operation": "aggregate", "metrics": [{"function": "count_distinct", "column": "employee_id",
       "alias": "employee_count"}], "filters": [{"column": "department", "operator": "eq", "value": "Finance"}]}),
    ("finance_records", "List employees working in Finance.",
     {"operation": "records", "columns": ["employee_id", "employee_name", "department", "monthly_salary"],
      "filters": [{"column": "department", "operator": "eq", "value": "Finance"}]}),
    ("salary_by_department", "What is the average monthly salary by department?",
     {"operation": "group_by", "group_by": ["department"],
      "metrics": [{"function": "avg", "column": "monthly_salary", "alias": "average_salary"}],
      "chart_type": "bar"}),
    ("highest_paid", "Show the five highest-paid employees with names, departments and salaries.",
     {"operation": "records", "columns": ["employee_name", "department", "monthly_salary"],
      "sort_by": "monthly_salary", "sort_direction": "desc", "sort_kind": "numeric", "limit": 5}),
    ("joined_before_2024", "How many employees joined before 2024?",
     {"operation": "aggregate", "metrics": [{"function": "count_distinct", "column": "employee_id",
       "alias": "joined_count"}], "filters": [{"column": "hire_date", "operator": "date_lt", "value": "2024-01-01"}]}),
    ("salary_by_location", "Show the minimum, maximum and average salary by location.",
     {"operation": "group_by", "group_by": ["location"], "metrics": [
       {"function": "min", "column": "monthly_salary", "alias": "minimum_salary"},
       {"function": "max", "column": "monthly_salary", "alias": "maximum_salary"},
       {"function": "avg", "column": "monthly_salary", "alias": "average_salary"}]}),
    ("highest_avg_department", "Which department has the highest average salary?",
     {"operation": "top_n", "group_by": ["department"],
      "metrics": [{"function": "avg", "column": "monthly_salary", "alias": "average_salary"}],
      "sort_by": "metric_1", "sort_direction": "desc", "limit": 1}),
    ("status_counts", "How many employees are in each employment status?",
     {"operation": "group_by", "group_by": ["employment_status"],
      "metrics": [{"function": "count_distinct", "column": "employee_id", "alias": "employee_count"}]}),
]


@pytest.fixture(autouse=True)
def _offline_trace_contexts(monkeypatch):
    # No LangSmith callback or tracing context is invoked by the test path.
    monkeypatch.setattr(nodes_module, "trace_stage", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(tools_module, "trace_stage", lambda *_args, **_kwargs: nullcontext())


@pytest.mark.parametrize("case,question,plan", CASES)
def test_synthetic_analysis_plan_runs_validated_read_only_batch_query(case, question, plan):
    cursor = SyntheticCursor()
    tools = SyntheticTools(cursor)
    tools.active_case = case
    nodes = AnalystNodes(tools=tools, config=tools.config, model=None)
    plan = AnalysisPlan.model_validate(plan).model_dump(exclude_none=True)
    state = {"batch_id": BATCH, "question": question, "analysis_plan": plan,
             "intent": "dynamic_analysis", "dataset_context": tools.get_dataset_context(BATCH)}

    selected = nodes.tool_selection(state)
    assert selected["selected_tool"] == "execute_analysis_plan", selected
    state.update(selected)
    executed = nodes.analysis(state)
    assert executed.get("error_code") is None, executed
    state.update(executed)
    final = nodes.response(state)

    assert state["question"] == question
    assert state["analysis_plan"]["operation"] == plan["operation"]
    assert state["supporting_data"]["batch_id"] == BATCH
    assert state["supporting_data"]["rows"]
    assert final["answer"] and "could not be completed" not in final["answer"].lower()
    assert len(cursor.calls) == 1
    sql, params = cursor.calls[0]
    assert BATCH in params
    assert "APP_FACT_HR_RECORD" in sql
    if case == "finance_records":
        assert "FINANCE" not in sql.upper()  # comparison value is bound, never interpolated
        assert any(str(value).casefold() == "finance" for value in params)
    if case == "highest_paid":
        assert "ORDER BY" in sql and "LIMIT %s" in sql and 5 in params
    if case == "joined_before_2024":
        assert "TRY_TO_DATE" in sql and "2024-01-01" in params
    if case == "salary_by_department":
        assert "GROUP BY" in sql and "AVG(" in sql and state["supporting_data"]["chart_type"] == "bar"


def test_invalid_physical_column_is_rejected_before_sql_execution():
    cursor = SyntheticCursor()
    tools = SyntheticTools(cursor)
    nodes = AnalystNodes(tools=tools, config=tools.config, model=None)
    plan = {"operation": "group_by", "group_by": ["invented_department"],
            "metrics": [{"function": "count", "column": "employee_id"}]}
    with pytest.raises(Exception, match="invented_department"):
        tools.execute_analysis_plan(BATCH, plan)
    assert not cursor.calls


def test_snowflake_execution_failure_is_reported_not_replaced_with_generic_count():
    class BrokenCursor(SyntheticCursor):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, tuple(params)))
            raise RuntimeError("synthetic warehouse unavailable")

    cursor = BrokenCursor()
    tools = SyntheticTools(cursor)
    tools.active_case = "finance_count"
    nodes = AnalystNodes(tools=tools, config=tools.config, model=None)
    plan = AnalysisPlan.model_validate(CASES[0][2]).model_dump(exclude_none=True)
    state = {"batch_id": BATCH, "question": CASES[0][1], "analysis_plan": plan,
             "intent": "dynamic_analysis", "dataset_context": tools.get_dataset_context(BATCH)}
    state.update(nodes.tool_selection(state))
    state.update(nodes.analysis(state))
    assert state["error_code"] == "ANALYSIS_FAILED"
    final = nodes.response(state)
    assert "failed during query execution" in final["answer"]
    assert "employee count" not in final["answer"].lower()


def test_empty_result_and_malformed_record_projection_are_not_reported_as_success():
    empty = {"operation": "records", "columns": ["employee_name", "department"],
             "rows": [], "batch_id": BATCH, "source": "synthetic", "query_template": "SELECT 1",
             "query_parameter_count": 1}
    assert "no matching" in AnalystNodes._dynamic_answer(
        {"operation": "records", "columns": empty["columns"]}, empty).lower()
    malformed = {"operation": "records", "columns": ["employee_name"],
                 "rows": [{"department": "Finance"}], "batch_id": BATCH,
                 "source": "synthetic", "query_template": "SELECT 1", "query_parameter_count": 1}
    error = AnalystNodes._analysis_result_error(
        "List employee names", {"operation": "records", "columns": ["employee_name"]}, malformed, BATCH)
    assert error and "missing requested fields" in error


def test_unsupported_question_does_not_select_an_unrelated_analysis():
    nodes = AnalystNodes(tools=SyntheticTools(SyntheticCursor()), config=AnalystConfig(provider="none"), model=None)
    result = nodes.understand_question({"question": "Write a poem about the moon", "batch_id": BATCH,
                                       "dataset_context": {"columns": SYNTHETIC_SCHEMA}})
    assert result.get("analysis_plan", {}).get("operation") in {None, "unrelated"}
    assert result.get("intent") == "unsupported"


class _StructuredRunnable:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error

    def invoke(self, messages):
        self.messages = messages
        if self.error:
            raise self.error
        return self.result


class _SyntheticPlanner:
    def __init__(self, result=None, error=None):
        self.runnable = _StructuredRunnable(result, error)
        self.schema = None

    def with_structured_output(self, schema):
        self.schema = schema
        return self.runnable


def _planner_question():
    return "Quantify the arithmetic mean of monthly_salary, partitioning by department and location simultaneously."


def test_mocked_planner_receives_original_question_and_is_schema_validated():
    plan = PlannerAnalysisPlan(
        operation="group_by", group_by=["department", "location"],
        metrics=[{"function": "avg", "column": "monthly_salary", "alias": "average_salary"}],
        columns=[], having=[], date_granularity="month", bands=[], steps=[],
    )
    model = _SyntheticPlanner(plan)
    tools = SyntheticTools(SyntheticCursor())
    nodes = AnalystNodes(tools, AnalystConfig(provider="groq", model="synthetic"), model=model)
    result = nodes.understand_question({"question": _planner_question(), "batch_id": BATCH,
                                        "dataset_context": tools.get_dataset_context(BATCH)})
    assert model.schema is PlannerAnalysisPlan
    assert result["model_status"] == "planned"
    # The production repair layer may replace a model plan with a validated
    # deterministic plan; its selected plan must remain a supported operation.
    assert result["analysis_plan"]["operation"] in {"aggregate", "group_by"}
    payload = __import__("json").loads(model.runnable.messages[-1].content)
    assert payload["question"] == _planner_question()
    assert "batch_id" not in payload


def test_unavailable_provider_does_not_turn_specific_request_into_employee_count():
    model = _SyntheticPlanner(error=ConnectionError("synthetic provider unavailable"))
    tools = SyntheticTools(SyntheticCursor())
    nodes = AnalystNodes(tools, AnalystConfig(provider="groq", model="synthetic"), model=model)
    result = nodes.understand_question({"question": _planner_question(), "batch_id": BATCH,
                                        "dataset_context": tools.get_dataset_context(BATCH)})
    assert result.get("model_status") != "deterministic_schema_count"
    assert result.get("analysis_plan", {}).get("operation") != "row_count"
    assert result.get("intent") != "employee_count"


def test_missing_planner_required_fields_are_rejected_without_unrelated_fallback():
    def omitted_fields():
        return PlannerAnalysisPlan.model_validate({
            "operation": "aggregate",
            "metrics": [{"function": "avg", "column": "monthly_salary"}],
        })

    model = _SyntheticPlanner(error=ValueError("synthetic missing required wire fields"))
    # A provider parser failure is represented as a planner failure; it must not
    # be coerced into a count. Validate the wire schema's omission behavior too.
    with pytest.raises(Exception):
        omitted_fields()
    tools = SyntheticTools(SyntheticCursor())
    nodes = AnalystNodes(tools, AnalystConfig(provider="groq", model="synthetic"), model=model)
    result = nodes.understand_question({"question": _planner_question(), "batch_id": BATCH,
                                        "dataset_context": tools.get_dataset_context(BATCH)})
    assert result.get("intent") != "employee_count"
    assert result.get("analysis_plan", {}).get("operation") != "row_count"


def test_sql_compilation_rejects_invalid_column_before_touching_synthetic_cursor():
    cursor = SyntheticCursor()
    tools = SyntheticTools(cursor)
    with pytest.raises(Exception, match="not present in the selected upload"):
        tools.execute_analysis_plan(BATCH, {
            "operation": "aggregate", "metrics": [{"function": "avg", "column": "invented_salary"}],
        })
    assert cursor.calls == []


def test_compiled_langgraph_routes_one_synthetic_request_through_sql_and_response(monkeypatch):
    cursor = SyntheticCursor()
    tools = SyntheticTools(cursor)
    tools.active_case = "salary_by_department"
    planned = AnalysisPlan.model_validate(CASES[2][2]).model_dump(exclude_none=True)

    def use_synthetic_structured_plan(self, state):
        return {"intent": "dynamic_analysis", "analysis_plan": planned,
                "model_status": "synthetic_mocked_planner"}

    monkeypatch.setattr(AnalystNodes, "understand_question", use_synthetic_structured_plan)
    graph, _checkpointer = build_graph(tools=tools, config=tools.config, model=None)
    with tracing_context(enabled=False):
        result = graph.invoke(
            {"batch_id": BATCH, "question": CASES[2][1]},
            {"configurable": {"thread_id": str(uuid4())}},
        )
    assert result["question"] == CASES[2][1]
    assert result["batch_id"] == BATCH
    assert result["analysis_plan"]["group_by"] == ["department"]
    assert result["supporting_data"]["rows"] == [
        {"group_1": "Finance", "average_salary": 7200.0},
        {"group_1": "People", "average_salary": 6100.0},
    ]
    assert "Finance" in result["answer"] and "7,200.00" in result["answer"]
    assert cursor.calls and "GROUP BY" in cursor.calls[0][0]


EMPLOYEE_COUNT_CONTEXT = {
    "batch_id": BATCH,
    "dataset_type": "synthetic_employee_records",
    "status": "SUCCEEDED",
    "semantic_mappings": [],
    "columns": [
        {"name": "employee_id", "stored_types": ["VARCHAR"]},
        {"name": "department", "stored_types": ["VARCHAR"]},
        {"name": "employment_status", "stored_types": ["VARCHAR"]},
    ],
}


@pytest.mark.parametrize("department", ["Finance", "IT"])
def test_filtered_employee_row_count_repairs_to_distinct_count_and_applies_filter(department):
    question = f"How many employees are in {department}?"
    cursor = SyntheticCursor()
    tools = SyntheticTools(cursor)
    tools.active_case = "finance_count"
    nodes = AnalystNodes(tools, tools.config, model=None)
    state = {
        "batch_id": BATCH, "question": question,
        "dataset_context": EMPLOYEE_COUNT_CONTEXT,
        "analysis_plan": {"operation": "row_count", "filters": [
            {"column": "department", "operator": "eq", "value": department},
        ]},
    }
    selected = nodes.tool_selection(state)
    assert selected["selected_tool"] == "execute_analysis_plan", selected
    repaired = selected["analysis_plan"]
    assert repaired["operation"] == "aggregate"
    assert repaired["metrics"] == [{"function": "count_distinct", "column": "employee_id", "alias": "employee_count"}]
    assert repaired["filters"] == [{"column": "department", "operator": "eq", "value": department}]
    result = tools.execute_analysis_plan(BATCH, repaired)
    assert result["rows"] == [{"employee_count": 2}]
    sql, params = cursor.calls[0]
    assert "BATCH_ID = %s" in sql and BATCH in params
    assert any(str(value).casefold() == department.casefold() for value in params)
    assert any(str(value).casefold() == "department" for value in params)


def test_fictional_employee_wording_does_not_allow_unfiltered_source_row_count():
    question = "How many fictional employees are in Finance?"
    cursor = SyntheticCursor()
    tools = SyntheticTools(cursor)
    tools.active_case = "finance_count"
    nodes = AnalystNodes(tools, tools.config, model=None)
    state = {
        "batch_id": BATCH, "question": question,
        "dataset_context": EMPLOYEE_COUNT_CONTEXT,
        "analysis_plan": {"operation": "row_count", "filters": [
            {"column": "department", "operator": "eq", "value": "Finance"},
        ]},
    }
    selected = nodes.tool_selection(state)
    assert selected["selected_tool"] == "execute_analysis_plan", selected
    repaired = selected["analysis_plan"]
    assert repaired["operation"] == "aggregate"
    assert repaired["metrics"] == [{"function": "count_distinct", "column": "employee_id", "alias": "employee_count"}]
    assert repaired["filters"] == [{"column": "department", "operator": "eq", "value": "Finance"}]
    result = tools.execute_analysis_plan(BATCH, repaired)
    assert result["rows"] == [{"employee_count": 2}]
    sql, params = cursor.calls[0]
    assert "COUNT(DISTINCT" in sql.upper()
    assert "BATCH_ID = %s" in sql and BATCH in params
    assert any(str(value).casefold() == "finance" for value in params)


def test_fictional_employee_row_count_without_filter_fails_closed():
    nodes = AnalystNodes(SyntheticTools(SyntheticCursor()), AnalystConfig(provider="none"), model=None)
    result = nodes.tool_selection({
        "batch_id": BATCH,
        "question": "How many fictional employees are in Finance?",
        "dataset_context": EMPLOYEE_COUNT_CONTEXT,
        "analysis_plan": {"operation": "row_count", "filters": []},
    })
    assert result["error_code"] == "ANALYSIS_PLAN_INVALID"


def test_distinct_employee_wording_uses_discovered_identifier():
    question = "How many distinct employees are in Finance?"
    nodes = AnalystNodes(SyntheticTools(SyntheticCursor()), AnalystConfig(provider="none"), model=None)
    result = nodes.tool_selection({
        "batch_id": BATCH, "question": question, "dataset_context": EMPLOYEE_COUNT_CONTEXT,
        "analysis_plan": {"operation": "row_count", "filters": [
            {"column": "department", "operator": "eq", "value": "Finance"},
        ]},
    })
    assert result["analysis_plan"]["operation"] == "aggregate"
    assert result["analysis_plan"]["metrics"][0]["function"] == "count_distinct"
    assert result["analysis_plan"]["metrics"][0]["column"] == "employee_id"


def test_employee_count_preserves_department_and_active_filters():
    question = "Count employees in Finance and filter by Active status."
    cursor = SyntheticCursor()
    tools = SyntheticTools(cursor)
    tools.active_case = "finance_count"
    nodes = AnalystNodes(tools, AnalystConfig(provider="none"), model=None)
    result = nodes.tool_selection({
        "batch_id": BATCH, "question": question, "dataset_context": EMPLOYEE_COUNT_CONTEXT,
        "analysis_plan": {"operation": "row_count", "filter_logic": "and", "filters": [
            {"column": "department", "operator": "eq", "value": "Finance"},
            {"column": "employment_status", "operator": "eq", "value": "Active"},
        ]},
    })
    assert result["selected_tool"] == "execute_analysis_plan", result
    assert result["analysis_plan"]["operation"] == "aggregate"
    assert result["analysis_plan"]["filter_logic"] == "and"
    assert [(item["column"], item["value"]) for item in result["analysis_plan"]["filters"]] == [
        ("department", "Finance"), ("employment_status", "Active"),
    ]
    evidence = tools.execute_analysis_plan(BATCH, result["analysis_plan"])
    assert evidence["batch_id"] == BATCH and evidence["rows"] == [{"employee_count": 2}]
    sql, params = cursor.calls[0]
    assert "BATCH_ID = %s" in sql and BATCH in params
    assert any(str(value).casefold() == "finance" for value in params)
    assert any(str(value).casefold() == "active" for value in params)


def test_filtered_employee_count_is_not_routed_to_whole_batch_fast_path():
    question = "How many employees are in Finance?"
    assert AnalystNodes._has_explicit_count_scope(question)
    assert not AnalystNodes._simple_schema_question(question)
    model = _SyntheticPlanner(PlannerAnalysisPlan(
        operation="aggregate",
        metrics=[{"function": "count_distinct", "column": "employee_id", "alias": "employee_count"}],
        filters=[{"column": "department", "operator": "eq", "value": "Finance"}],
        columns=[], group_by=[], having=[], date_granularity="month", bands=[], steps=[],
    ))
    tools = SyntheticTools(SyntheticCursor())
    nodes = AnalystNodes(tools, AnalystConfig(provider="groq", model="synthetic"), model=model)
    result = nodes.understand_question({"question": question, "batch_id": BATCH,
                                        "dataset_context": tools.get_dataset_context(BATCH)})
    assert model.runnable.messages
    assert result["intent"] == "dynamic_analysis"
    assert result["analysis_plan"]["operation"] == "aggregate"
    assert result["analysis_plan"]["filters"] == [
        {"column": "department", "operator": "eq", "value": "Finance"},
    ]


def test_semantic_validator_rejects_filtered_count_when_any_requested_value_is_omitted():
    nodes = AnalystNodes(SyntheticTools(SyntheticCursor()), AnalystConfig(provider="none"), model=None)
    question = "Count employees in Finance and filter by Active status."
    plan = {"operation": "aggregate", "metrics": [
        {"function": "count_distinct", "column": "employee_id"},
    ], "filters": [{"column": "employment_status", "operator": "eq", "value": "Active"}]}
    error = nodes._validate_plan_semantics(question, plan, EMPLOYEE_COUNT_CONTEXT)
    assert error and "finance" in error.lower()


def test_semantic_validator_accepts_filtered_count_only_when_all_requested_values_are_retained():
    nodes = AnalystNodes(SyntheticTools(SyntheticCursor()), AnalystConfig(provider="none"), model=None)
    question = "Count employees in Finance and filter by Active status."
    plan = {"operation": "aggregate", "metrics": [
        {"function": "count_distinct", "column": "employee_id"},
    ], "filter_logic": "and", "filters": [
        {"column": "department", "operator": "eq", "value": "Finance"},
        {"column": "employment_status", "operator": "eq", "value": "Active"},
    ]}
    assert nodes._validate_plan_semantics(question, plan, EMPLOYEE_COUNT_CONTEXT) is None


def test_total_dataset_row_count_remains_row_count_without_employee_filters():
    question = "How many rows are in the entire dataset?"
    nodes = AnalystNodes(SyntheticTools(SyntheticCursor()), AnalystConfig(provider="none"), model=None)
    result = nodes.tool_selection({
        "batch_id": BATCH, "question": question, "dataset_context": EMPLOYEE_COUNT_CONTEXT,
        "analysis_plan": {"operation": "row_count", "filters": []},
    })
    assert result["selected_tool"] == "execute_analysis_plan"
    assert result["analysis_plan"]["operation"] == "row_count"


def test_employee_row_count_plan_fails_closed_without_unique_identifier_or_preserved_filter():
    no_identifier_context = {**EMPLOYEE_COUNT_CONTEXT, "columns": [
        {"name": "department", "stored_types": ["VARCHAR"]},
        {"name": "employment_status", "stored_types": ["VARCHAR"]},
    ]}
    nodes = AnalystNodes(SyntheticTools(SyntheticCursor()), AnalystConfig(provider="none"), model=None)
    no_id = nodes.tool_selection({
        "batch_id": BATCH, "question": "How many employees are in Finance?",
        "dataset_context": no_identifier_context,
        "analysis_plan": {"operation": "row_count", "filters": [
            {"column": "department", "operator": "eq", "value": "Finance"},
        ]},
    })
    assert no_id["error_code"] == "ANALYSIS_PLAN_INVALID"
    assert "employee count" in no_id["error_message"].lower() or "identifier" in no_id["error_message"].lower()

    missing_filter = nodes.tool_selection({
        "batch_id": BATCH, "question": "How many employees are in Finance?",
        "dataset_context": EMPLOYEE_COUNT_CONTEXT,
        "analysis_plan": {"operation": "row_count", "filters": []},
    })
    assert missing_filter["error_code"] == "ANALYSIS_PLAN_INVALID"
    assert "source-row count" in missing_filter["error_message"].lower()
