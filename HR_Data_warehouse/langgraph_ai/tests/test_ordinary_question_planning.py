import pytest

from langgraph_ai.nodes import AnalystNodes
from langgraph_ai.agent import AnalystAgent
from langgraph_ai.config import AnalystConfig
from langgraph_ai.tools import FACT, SnowflakeAnalystTools
from uuid import uuid4


@pytest.fixture
def employee_context():
    return {
        "batch_id": "synthetic-batch-a",
        "dataset_type": "employee",
        "status": "SUCCEEDED",
        "columns": [
            {"name": "employee_id", "stored_types": ["INTEGER"]},
            {"name": "employee_name", "stored_types": ["VARCHAR"]},
            {"name": "department", "stored_types": ["VARCHAR"]},
            {"name": "job_satisfaction", "stored_types": ["INTEGER"]},
            {"name": "hire_date", "stored_types": ["DATE"]},
            {"name": "salary", "stored_types": ["NUMBER"]},
            {"name": "total_working_years", "stored_types": ["INTEGER"]},
            {"name": "date_of_birth", "stored_types": ["DATE"]},
            {"name": "location", "stored_types": ["VARCHAR"]},
        ],
        "semantic_mappings": [],
    }


def _plan(question, context):
    result = AnalystNodes(tools=None, config=None, model=None).understand_question({
        "question": question,
        "dataset_context": context,
        "messages": [],
    })
    return result["analysis_plan"]


@pytest.mark.parametrize(("question", "direction", "limit"), [
    ("Show the 5 highest-paid employees", "desc", 5),
    ("Show the 5 employees with the lowest salaries", "asc", 5),
])
def test_top_and_bottom_employee_requests_return_n_ordered_records(
    employee_context, question, direction, limit,
):
    plan = _plan(question, employee_context)
    assert plan["operation"] == "records"
    assert plan["sort_by"] == "salary"
    assert plan["sort_direction"] == direction
    assert plan["limit"] == limit
    assert {"employee_id", "employee_name", "salary"} <= set(plan["columns"])
    assert not plan.get("metrics")


def test_list_filter_returns_identity_requested_field_and_filter(employee_context):
    plan = _plan("List employees with job satisfaction below 3", employee_context)
    assert plan["operation"] == "records"
    assert {"employee_id", "employee_name", "job_satisfaction"} <= set(plan["columns"])
    assert plan["filters"] == [{"column": "job_satisfaction", "operator": "lt", "value": "3"}]


def test_department_value_list_preserves_finance_filter_and_details(employee_context):
    plan = _plan("List employees in Finance", employee_context)
    assert plan["operation"] == "records"
    assert {"employee_id", "employee_name", "department", "location", "salary"} <= set(plan["columns"])
    assert plan["filters"] == [{"column": "department", "operator": "eq", "value": "Finance"}]


def test_record_validator_rejects_projection_that_loses_employee_identity_or_filter(employee_context):
    question = "List employees working in Finance department"
    context = {**employee_context, "columns": [
        *employee_context["columns"],
        {"name": "job_title", "stored_types": ["VARCHAR"]},
    ]}
    incomplete_projection = {
        "operation": "records", "columns": ["department", "location", "salary"],
        "filters": [{"column": "department", "operator": "eq", "value": "Finance"}],
    }
    assert "identity or detail fields" in AnalystNodes._validate_plan_semantics(
        question, incomplete_projection, context,
    )

    missing_filter = {
        "operation": "records",
        "columns": ["employee_id", "employee_name", "department", "job_title", "location", "salary"],
        "filters": [],
    }
    assert "omitted the requested department filter" in AnalystNodes._validate_plan_semantics(
        question, missing_filter, context,
    )


def test_count_filter_preserves_equal_to_value_and_distinct_employee_id(employee_context):
    plan = _plan("Count employees with job satisfaction equal to 5", employee_context)
    assert plan["operation"] == "aggregate"
    assert plan["metrics"] == [{"function": "count_distinct", "column": "employee_id"}]
    assert plan["filters"] == [{"column": "job_satisfaction", "operator": "eq", "value": "5"}]


@pytest.mark.parametrize(("question", "expected_filters"), [
    ("How many employees joined before 2024?", [
        {"column": "hire_date", "operator": "date_lt", "value": "2024-01-01"},
    ]),
    ("Count employees who joined in 2025", [
        {"column": "hire_date", "operator": "date_gte", "value": "2025-01-01"},
        {"column": "hire_date", "operator": "date_lt", "value": "2026-01-01"},
    ]),
])
def test_hire_year_counts_preserve_half_open_date_filters(employee_context, question, expected_filters):
    plan = _plan(question, employee_context)
    assert plan["operation"] == "aggregate"
    assert plan["metrics"] == [{"function": "count_distinct", "column": "employee_id"}]
    assert plan["filters"] == expected_filters


def test_recently_hired_list_and_date_sort_keep_record_projection(employee_context):
    plan = _plan("List the 5 most recently hired employees", employee_context)
    assert plan["operation"] == "records"
    assert plan["sort_by"] == "hire_date"
    assert plan["sort_direction"] == "desc"
    assert plan["sort_kind"] == "date"
    assert plan["limit"] == 5
    assert {"employee_id", "employee_name", "hire_date"} <= set(plan["columns"])


def test_sort_all_employees_does_not_add_an_unrequested_limit(employee_context):
    plan = _plan("Sort all employees by hire date, newest first", employee_context)
    assert plan["operation"] == "records"
    assert plan["sort_by"] == "hire_date"
    assert plan["sort_direction"] == "desc"
    assert plan.get("limit") is None


def test_average_total_working_years_is_one_average_metric(employee_context):
    plan = _plan("Show the average total working years", employee_context)
    assert plan["operation"] == "aggregate"
    assert plan["metrics"] == [{"function": "avg", "column": "total_working_years"}]
    assert AnalystNodes._ranking_plan_error(
        "Calculate average total working years", plan, employee_context,
    ) is None


def test_employee_count_by_department_uses_grouped_records(employee_context):
    plan = _plan("Show the number of employees in each department", employee_context)
    assert plan["operation"] in {"group_by", "top_n"}
    assert plan["group_by"] == ["department"]
    assert plan["metrics"][0]["function"] in {"count", "count_distinct"}


def test_department_salary_ranking_uses_average_not_max(employee_context):
    plan = _plan("Find the department with the highest average salary", employee_context)
    assert plan["operation"] == "top_n"
    assert plan["group_by"] == ["department"]
    assert plan["metrics"][0]["function"] == "avg"
    assert plan["metrics"][0]["column"] == "salary"
    assert plan["sort_by"] == "metric_1"
    assert plan["sort_direction"] == "desc"
    assert plan.get("limit") in (None, 1)


def test_birth_range_returns_matching_employee_details(employee_context):
    plan = _plan("List employees born between 1995 and 2000", employee_context)
    assert plan["operation"] == "records"
    assert {"employee_id", "employee_name", "date_of_birth"} <= set(plan["columns"])
    assert plan["filters"] == [
        {"column": "date_of_birth", "operator": "date_gte", "value": "1995-01-01"},
        {"column": "date_of_birth", "operator": "date_lte", "value": "2000-12-31"},
    ]


def test_top_three_by_experience_is_not_max_scalar(employee_context):
    plan = _plan("Show the top 3 employees by total working years", employee_context)
    assert plan["operation"] == "records"
    assert plan["sort_by"] == "total_working_years"
    assert plan["sort_direction"] == "desc"
    assert plan["limit"] == 3
    assert {"employee_id", "total_working_years"} <= set(plan["columns"])


def test_missing_date_column_does_not_invent_hire_date():
    context = {
        "dataset_type": "employee",
        "columns": [{"name": "employee_id", "stored_types": ["INTEGER"]}],
        "semantic_mappings": [],
    }
    assert AnalystNodes._schema_grounded_ordinary_plan(
        "Count employees who joined before 2024", context
    ) is None


def test_joined_before_year_uses_schema_plan_without_calling_llm(employee_context):
    class UnexpectedPlanner:
        def with_structured_output(self, _schema):
            raise AssertionError("The unambiguous date count should use the schema-grounded fast path.")

    result = AnalystNodes(tools=None, config=AnalystConfig(provider="groq"), model=UnexpectedPlanner()).understand_question({
        "question": "How many employees joined before 2024?",
        "dataset_context": employee_context,
        "batch_id": employee_context["batch_id"],
        "messages": [],
    })
    assert result["model_status"] == "deterministic_schema_plan"
    assert result["analysis_plan"]["operation"] == "aggregate"
    assert result["analysis_plan"]["filters"] == [
        {"column": "hire_date", "operator": "date_lt", "value": "2024-01-01"},
    ]


def test_semantic_mappings_resolve_alternate_employee_and_compensation_fields():
    context = {
        "dataset_type": "employee",
        "columns": [
            {"name": "worker_key", "stored_types": ["VARCHAR"]},
            {"name": "display_name", "stored_types": ["VARCHAR"]},
            {"name": "monthly_earnings", "stored_types": ["NUMBER"]},
        ],
        "semantic_mappings": [
            {"column_name": "worker_key", "semantic_name": "worker identifier", "aliases": ["employee ID"]},
            {"column_name": "display_name", "semantic_name": "person name", "aliases": ["employee name"]},
            {"column_name": "monthly_earnings", "semantic_name": "compensation", "aliases": ["salary", "pay"]},
        ],
    }
    plan = AnalystNodes._schema_grounded_ordinary_plan(
        "Show the top 3 workers by compensation", context
    )
    assert plan["operation"] == "records"
    assert plan["columns"] == ["worker_key", "display_name", "monthly_earnings"]
    assert plan["sort_by"] == "monthly_earnings"
    assert plan["limit"] == 3


def test_result_validation_rejects_missing_detail_fields_and_wrong_batch():
    plan = {"operation": "records", "columns": ["employee_id", "salary"], "limit": 2}
    assert AnalystNodes._analysis_result_error(
        "Show the top 2 employees by salary",
        plan,
        {"batch_id": "batch-a", "columns": ["employee_id"], "rows": [{"employee_id": "x"}]},
        "batch-a",
    ) == "The warehouse result omitted requested record fields: salary."
    assert AnalystNodes._analysis_result_error(
        "Show the top 2 employees by salary",
        plan,
        {"batch_id": "batch-b", "columns": ["employee_id", "salary"], "rows": []},
        "batch-a",
    ) == "The warehouse result does not belong to the selected batch."


def test_result_validation_rejects_rows_that_do_not_match_department_filter():
    plan = {
        "operation": "records", "columns": ["employee_id", "department"],
        "filters": [{"column": "department", "operator": "eq", "value": "Finance"}],
    }
    evidence = {
        "batch_id": "batch-a", "columns": ["employee_id", "department"],
        "rows": [{"employee_id": 1, "department": "Sales"}],
    }
    assert AnalystNodes._analysis_result_error(
        "List employees working in Finance department", plan, evidence, "batch-a",
    ) == "A returned record does not satisfy the requested filter conditions."


def test_result_validation_rejects_unsorted_top_n_and_missing_sql_limit():
    plan = {
        "operation": "records", "columns": ["employee_id", "salary"],
        "sort_by": "salary", "sort_direction": "desc", "sort_kind": "numeric", "limit": 2,
    }
    unsorted = {
        "batch_id": "batch-a", "columns": ["employee_id", "salary"],
        "rows": [{"employee_id": 1, "salary": 10}, {"employee_id": 2, "salary": 20}],
    }
    assert "not ordered" in AnalystNodes._analysis_result_error(
        "Show the top 2 employees by salary", plan, unsorted, "batch-a",
    )
    unordered_query = {
        **unsorted,
        "rows": [{"employee_id": 1, "salary": 20}, {"employee_id": 2, "salary": 10}],
        "query_template": "SELECT employee_id, salary FROM employee_rows",
    }
    assert "did not preserve" in AnalystNodes._analysis_result_error(
        "Show the top 2 employees by salary", plan, unordered_query, "batch-a",
    )


def test_short_top_n_result_is_not_described_as_fully_satisfied():
    answer = AnalystNodes._dynamic_answer(
        {"operation": "records", "columns": ["employee_id", "salary"], "sort_by": "salary",
         "sort_direction": "desc", "limit": 5},
        {"operation": "records", "columns": ["employee_id", "salary"],
         "rows": [{"employee_id": 1, "salary": "10"}, {"employee_id": 2, "salary": "9"}]},
    )
    assert "request was for 5 rows" in answer
    assert "only 2 matching valid records exist" in answer


def test_top_five_plan_executes_as_batch_scoped_ordered_record_query(monkeypatch, employee_context):
    batch_id = str(uuid4())
    employee_context["batch_id"] = batch_id
    tools = SnowflakeAnalystTools(config=AnalystConfig())
    monkeypatch.setattr(tools, "get_simple_dataset_context", lambda _batch: employee_context)
    calls = []

    def query(sql, params=()):
        calls.append((sql, params))
        return [(f"employee-{index}", f"Person {index}", str(100 - index)) for index in range(5)]

    monkeypatch.setattr(tools, "_rows", query)
    monkeypatch.setattr(tools, "_one", lambda _sql, _params=(): (1,))
    plan = _plan("Show the 5 highest-paid employees", employee_context)
    result = tools.execute_analysis_plan(batch_id, plan)

    assert result["source"] == FACT
    assert len(result["rows"]) == 5
    assert result["columns"] == ["employee_id", "employee_name", "salary"]
    sql, params = calls[0]
    assert "ORDER BY" in sql
    assert " DESC " in sql
    assert "LIMIT %s" in sql
    assert batch_id in params
    assert "VALID" in params
    assert params[-1] == 5


@pytest.mark.parametrize("question", [
    "Show the 5 highest-paid employees",
    "Show the 5 employees with the lowest salaries",
    "List employees in Finance",
    "List employees with job satisfaction below 3",
    "Count employees with job satisfaction equal to 5",
    "Count employees who joined before 2024",
    "Count employees who joined in 2025",
    "List the 5 most recently hired employees",
    "Sort all employees by hire date, newest first",
    "Calculate average total working years",
    "Show employee count in each department",
    "Find the department with the highest average salary",
    "List employees born between 1995 and 2000",
    "Show the top 3 employees by total working years",
])
def test_ordinary_questions_flow_through_compiled_agent_graph(question, employee_context):
    """Exercise the production graph path from request to the selected analysis tool."""
    batch_id = str(uuid4())
    employee_context["batch_id"] = batch_id

    class WorkflowTools:
        def __init__(self):
            self.executed = []

        def get_simple_dataset_context(self, selected_batch):
            assert selected_batch == batch_id
            return employee_context

        def get_dataset_context(self, selected_batch):
            assert selected_batch == batch_id
            return employee_context

        def execute_analysis_plan(self, selected_batch, plan):
            assert selected_batch == batch_id
            self.executed.append(plan)
            if plan["operation"] == "records":
                columns = plan["columns"]
                rows = [{column: f"synthetic-{column}" for column in columns}]
            else:
                columns = [*plan.get("group_by", []), "metric_1"]
                rows = [{column: "synthetic" for column in columns}]
            return {
                "batch_id": selected_batch,
                "operation": plan["operation"],
                "columns": columns,
                "rows": rows,
                "group_by": plan.get("group_by", []),
                "source": "synthetic fixture",
            }

    tools = WorkflowTools()
    response = AnalystAgent(
        tools=tools,
        config=AnalystConfig(provider="none"),
        model=None,
    ).ask(batch_id, question)

    assert not response["error_code"], response
    assert response["batch_id"] == batch_id
    assert response["supporting_data"]["batch_id"] == batch_id
    assert len(tools.executed) == 1
    assert response["supporting_data"]["operation"] == tools.executed[0]["operation"]


def test_department_filter_executes_as_parameterized_batch_scoped_records(monkeypatch, employee_context):
    batch_id = str(uuid4())
    employee_context["batch_id"] = batch_id
    tools = SnowflakeAnalystTools(config=AnalystConfig())
    monkeypatch.setattr(tools, "get_simple_dataset_context", lambda _batch: employee_context)
    calls = []
    monkeypatch.setattr(
        tools, "_rows",
        lambda sql, params=(): calls.append((sql, params)) or [("201", "Example", "Finance", "50000", "Chennai")],
    )
    plan = _plan("List employees working in Finance department", employee_context)
    result = tools.execute_analysis_plan(batch_id, plan)

    assert result["rows"] == [{
        "employee_id": "201", "employee_name": "Example", "department": "Finance",
        "salary": "50000", "location": "Chennai",
    }]
    sql, params = calls[0]
    assert "WHERE" in sql and "ORDER BY" not in sql
    assert batch_id in params
    assert "finance" in params
