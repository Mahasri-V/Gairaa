from uuid import uuid4
import pytest

from langgraph_ai.agent import AnalystAgent
from langgraph_ai.config import AnalystConfig
from langgraph_ai.snowflake_client import validate_readonly_sql


class _MockHRTools:
    def __init__(self):
        self.plans = []

    def get_batch_metadata(self, batch_id):
        return {"batch_id": batch_id, "dataset_type": "hr", "status": "SUCCEEDED"}

    def get_dataset_context(self, batch_id):
        return {
            "batch_id": batch_id,
            "file_name": "hr.csv",
            "file_format": "csv",
            "dataset_type": "hr",
            "status": "SUCCEEDED",
            "total_rows": 100,
            "bronze_rows": 100,
            "valid_rows": 86,
            "rejected_rows": 14,
            "duplicate_rows": 0,
            "gold_rows": 86,
            "columns": [
                {"name": "employee_id", "stored_types": ["VARCHAR"]},
                {"name": "first_name", "stored_types": ["VARCHAR"]},
                {"name": "department", "stored_types": ["VARCHAR"]},
                {"name": "location", "stored_types": ["VARCHAR"]},
                {"name": "salary", "stored_types": ["NUMBER"]},
                {"name": "hire_date", "stored_types": ["DATE"]},
                {"name": "date_of_birth", "stored_types": ["DATE"]},
                {"name": "employment_status", "stored_types": ["VARCHAR"]},
                {"name": "training_hours", "stored_types": ["NUMBER"]},
                {"name": "total_working_years", "stored_types": ["NUMBER"]},
                {"name": "job_satisfaction", "stored_types": ["NUMBER"]},
            ],
            "column_count": 9,
            "semantic_mappings": [],
            "outcome_values": {},
        }

    def get_simple_dataset_context(self, batch_id):
        return self.get_dataset_context(batch_id)

    def execute_analysis_plan(self, batch_id, plan):
        self.plans.append(plan)
        op = plan.get("operation")
        if op == "records":
            return {
                "batch_id": batch_id,
                "operation": "records",
                "columns": ["employee_id", "first_name", "hire_date"],
                "rows": [{"employee_id": "E001", "first_name": "Asha", "hire_date": "2025-03-10"}],
                "limit": None,
                "population": "valid Silver records",
                "source": "WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD",
                "chart_type": None,
                "query_template": "SELECT ... WHERE C.BATCH_ID = %s AND C.ROW_STATUS = %s",
            }
        return {
            "batch_id": batch_id,
            "operation": op,
            "group_by": plan.get("group_by") or [],
            "column_labels": {},
            "columns": ["hires"],
            "rows": [{"hires": 10}],
            "chart_type": None,
            "limit": plan.get("limit"),
            "source": "WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD",
            "population": "valid Silver records",
            "query_template": "SELECT COUNT(DISTINCT ...) FROM WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD",
        }


def test_hire_year_count_uses_date_filter_not_identifier_stats():
    tools = _MockHRTools()
    agent = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=None)
    result = agent.ask(str(uuid4()), "How many employees joined in 2025?")
    assert not result["error_code"]
    assert len(tools.plans) == 1
    plan = tools.plans[0]
    assert plan["operation"] == "aggregate"
    assert plan["filters"] == [
        {"column": "hire_date", "operator": "date_gte", "value": "2025-01-01"},
        {"column": "hire_date", "operator": "date_lt", "value": "2026-01-01"},
    ]
    assert "distinct nonblank values" not in result["answer"].lower()


def test_hire_year_list_uses_records_query_with_date_filter():
    tools = _MockHRTools()
    agent = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=None)
    result = agent.ask(str(uuid4()), "List employees who joined in 2025.")
    assert not result["error_code"]
    assert len(tools.plans) == 1
    plan = tools.plans[0]
    assert plan["operation"] == "records"
    assert plan["filters"] == [
        {"column": "hire_date", "operator": "date_gte", "value": "2025-01-01"},
        {"column": "hire_date", "operator": "date_lt", "value": "2026-01-01"},
    ]


def test_unrelated_question_is_rejected_without_llm():
    tools = _MockHRTools()

    class _FailingModel:
        last_failure_summary = "groq:OpenAIRateLimitError"

        def with_structured_output(self, *_a, **_kw):
            raise RuntimeError("rate limited")

    agent = AnalystAgent(tools=tools, config=AnalystConfig(provider="groq", model="openai/gpt-oss-20b"), model=_FailingModel())
    result = agent.ask(str(uuid4()), "What is Python?")
    assert result["error_code"] == "UNRELATED_QUESTION"
    assert "not related" in result["answer"].lower()


@pytest.mark.parametrize(
    ("exc_cls", "status_code", "expected_fragment"),
    [
        (RuntimeError, 429, "groq:RuntimeError (status 429)"),
        (PermissionError, 401, "groq:PermissionError (status 401)"),
        (ConnectionError, 503, "groq:ConnectionError (status 503)"),
    ],
)
def test_provider_failures_return_clear_error_when_no_fallback_succeeds(exc_cls, status_code, expected_fragment):
    class _FailingProvider:
        def invoke(self, *_a, **_kw):
            err = exc_cls("provider error")
            setattr(err, "status_code", status_code)
            raise err

        def with_structured_output(self, *_a, **_kw):
            return self

    tools = _MockHRTools()
    agent = AnalystAgent(
        tools=tools,
        config=AnalystConfig(provider="groq", model="openai/gpt-oss-20b"),
        model=_FailingProvider(),
    )
    result = agent.ask(str(uuid4()), "Correlate job_satisfaction with training_hours using custom regression")
    assert result["error_code"] == "DYNAMIC_ANALYSIS_UNAVAILABLE"
    assert expected_fragment in result["answer"]


@pytest.mark.parametrize(
    ("question", "expected_filters"),
    [
        (
            "How many employees were born between 1995 and 2000?",
            [
                {"column": "date_of_birth", "operator": "date_gte", "value": "1995-01-01"},
                {"column": "date_of_birth", "operator": "date_lte", "value": "2000-12-31"},
            ],
        ),
        (
            "How many employees were born between 1990 and 1999?",
            [
                {"column": "date_of_birth", "operator": "date_gte", "value": "1990-01-01"},
                {"column": "date_of_birth", "operator": "date_lte", "value": "1999-12-31"},
            ],
        ),
        (
            "How many employees were born after 2000?",
            [{"column": "date_of_birth", "operator": "date_gt", "value": "2000-12-31"}],
        ),
        (
            "How many employees were born before 1995?",
            [{"column": "date_of_birth", "operator": "date_lt", "value": "1995-01-01"}],
        ),
    ],
)
def test_birth_date_range_questions_use_date_of_birth_filters(question, expected_filters):
    tools = _MockHRTools()
    agent = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=None)
    result = agent.ask(str(uuid4()), question)
    assert not result["error_code"]
    assert tools.plans[0]["operation"] == "aggregate"
    assert tools.plans[0]["filters"] == expected_filters


@pytest.mark.parametrize(
    ("question", "expected_col", "expected_dir", "expected_limit"),
    [
        ("Show the top 3 employees by total working years", "total_working_years", "desc", 3),
        ("Show the top 5 employees by salary", "salary", "desc", 5),
        ("Show the bottom 3 employees by total working years", "total_working_years", "asc", 3),
        ("List the top 10 employees by training hours", "training_hours", "desc", 10),
    ],
)
def test_top_n_employee_ranking_queries(question, expected_col, expected_dir, expected_limit):
    tools = _MockHRTools()
    agent = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=None)
    result = agent.ask(str(uuid4()), question)
    assert not result["error_code"]
    plan = tools.plans[0]
    assert plan["operation"] == "records"
    assert plan["sort_by"] == expected_col
    assert plan["sort_direction"] == expected_dir
    assert plan["limit"] == expected_limit


def test_llm_filtered_plan_is_never_overwritten_by_unfiltered_general_plan():
    from langgraph_ai.nodes import AnalysisPlan

    class _FilteredLLM:
        def with_structured_output(self, *_a, **_kw):
            return self

        def invoke(self, *_a, **_kw):
            return AnalysisPlan(
                operation="aggregate",
                metrics=[{"function": "count_distinct", "column": "employee_id", "alias": "employees"}],
                filters=[
                    {"column": "date_of_birth", "operator": "date_gte", "value": "1995-01-01"},
                    {"column": "date_of_birth", "operator": "date_lte", "value": "2000-12-31"},
                ],
                filter_logic="and",
            )

    tools = _MockHRTools()
    agent = AnalystAgent(
        tools=tools,
        config=AnalystConfig(provider="groq", model="openai/gpt-oss-20b"),
        model=_FilteredLLM(),
    )
    result = agent.ask(str(uuid4()), "How many employees were born between 1995 and 2000?")
    assert not result["error_code"]
    assert tools.plans[0]["filters"] == [
        {"column": "date_of_birth", "operator": "date_gte", "value": "1995-01-01"},
        {"column": "date_of_birth", "operator": "date_lte", "value": "2000-12-31"},
    ]


def test_semantic_validation_rejects_unfiltered_born_between():
    from langgraph_ai.nodes import AnalystNodes

    ctx = _MockHRTools().get_dataset_context(str(uuid4()))
    assert AnalystNodes._validate_plan_semantics(
        "How many employees were born between 1995 and 2000?",
        {"operation": "aggregate", "metrics": [{"function": "count"}], "filters": []},
        ctx,
    )


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD",
        "DELETE FROM WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD",
        "SELECT * FROM WORKFORCE_HR_DW.BRONZE.APP_RAW_RECORD",
        "SELECT 1; SELECT 2",
    ],
)
def test_invalid_or_destructive_sql_is_rejected(bad_sql):
    with pytest.raises(ValueError):
        validate_readonly_sql(bad_sql)


def test_inactive_count_requires_status_filter():
    tools = _MockHRTools()
    agent = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=None)
    result = agent.ask(str(uuid4()), "How many employees are inactive?")
    assert not result["error_code"]
    plan = tools.plans[0]
    assert plan["operation"] == "aggregate"
    assert plan["filters"] == [{"column": "employment_status", "operator": "eq", "value": "inactive"}]


def test_born_after_2000_uses_date_of_birth_not_hire_date():
    tools = _MockHRTools()
    agent = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=None)
    res_count = agent.ask(str(uuid4()), "How many employees were born after 2000?")
    assert not res_count["error_code"]
    assert tools.plans[0]["filters"] == [{"column": "date_of_birth", "operator": "date_gt", "value": "2000-12-31"}]

    res_list = agent.ask(str(uuid4()), "List employees born after 2000.")
    assert not res_list["error_code"]
    assert tools.plans[1]["operation"] == "records"
    assert tools.plans[1]["filters"] == [{"column": "date_of_birth", "operator": "date_gt", "value": "2000-12-31"}]


def test_complex_multi_filter_record_queries():
    tools = _MockHRTools()
    agent = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=None)

    agent.ask(str(uuid4()), "List active employees in Chennai.")
    assert tools.plans[0]["operation"] == "records"
    assert tools.plans[0]["filters"] == [
        {"column": "employment_status", "operator": "eq", "value": "active"},
        {"column": "location", "operator": "eq", "value": "Chennai"},
    ]

    agent.ask(str(uuid4()), "Show employees in Finance earning above 80000.")
    assert tools.plans[1]["operation"] == "records"
    assert sorted(tools.plans[1]["filters"], key=lambda f: f["column"]) == [
        {"column": "department", "operator": "eq", "value": "Finance"},
        {"column": "salary", "operator": "gt", "value": "80000"},
    ]

    agent.ask(str(uuid4()), "List employees who joined after 2023 and earn above 70000.")
    assert tools.plans[2]["operation"] == "records"
    assert sorted(tools.plans[2]["filters"], key=lambda f: f["column"]) == [
        {"column": "hire_date", "operator": "date_gte", "value": "2024-01-01"},
        {"column": "salary", "operator": "gt", "value": "70000"},
    ]


def test_semantic_validation_rejects_mismatched_plans():
    from langgraph_ai.nodes import AnalystNodes

    ctx = _MockHRTools().get_dataset_context(str(uuid4()))
    assert AnalystNodes._validate_plan_semantics(
        "How many employees are active?",
        {"operation": "aggregate", "metrics": [{"function": "count"}], "filters": []},
        ctx,
    )
    assert AnalystNodes._validate_plan_semantics(
        "How many employees were born after 2000?",
        {"operation": "aggregate", "metrics": [{"function": "count"}], "filters": [{"column": "hire_date", "operator": "date_gt", "value": "2000-12-31"}]},
        ctx,
    )
    assert AnalystNodes._validate_plan_semantics(
        "Show average salary by location.",
        {"operation": "group_by", "group_by": ["department"], "metrics": [{"function": "count"}]},
        ctx,
    )
