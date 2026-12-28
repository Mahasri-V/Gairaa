"""Comprehensive verification suite for AI Analyst dynamic planning,
salary/currency detection, advanced HR analytics, and Silver cleaning rules.
"""

from __future__ import annotations

import uuid

import pytest

pytest.importorskip("langgraph")

from langgraph_ai import persistence
from langgraph_ai.agent import AnalystAgent
from langgraph_ai.config import AnalystConfig
from langgraph_ai.nodes import AnalystNodes
from langgraph_ai.snowflake_client import validate_readonly_sql
from langgraph_ai.tools import ColumnUnavailable, SnowflakeAnalystTools


@pytest.fixture(autouse=True)
def no_live_postgres_in_unit_tests(monkeypatch):
    monkeypatch.setattr(persistence, "load_mappings", lambda batch_id, schema: [])
    monkeypatch.setattr(persistence, "save_mappings", lambda batch_id, mappings, schema: None)
from snowflake_hr_app.processing.transform import (
    CleaningRuleConfig,
    clean_records_report,
    infer_schema,
    normalized_record,
    normalized_record_with_audit,
    validate_record,
)
from snowflake_hr_app.processing.pipeline import _decimal, _gold_values


HR_CONTEXT = {
    "batch_id": "11111111-1111-1111-1111-111111111111",
    "dataset_type": "employee",
    "status": "SUCCEEDED",
    "outcome_values": {"attrition": {"values": ["Yes", "No"], "category_count": 2}},
    "columns": [
        {"name": "employee_id", "stored_types": ["VARCHAR"]},
        {"name": "first_name", "stored_types": ["VARCHAR"]},
        {"name": "department", "stored_types": ["VARCHAR"]},
        {"name": "location", "stored_types": ["VARCHAR"]},
        {"name": "job_role", "stored_types": ["VARCHAR"]},
        {"name": "gender", "stored_types": ["VARCHAR"]},
        {"name": "employment_status", "stored_types": ["VARCHAR"]},
        {"name": "salary", "stored_types": ["VARCHAR"]},
        {"name": "attendance_days", "stored_types": ["NUMBER"]},
        {"name": "working_days", "stored_types": ["NUMBER"]},
        {"name": "absence_days", "stored_types": ["NUMBER"]},
        {"name": "hire_date", "stored_types": ["DATE"]},
        {"name": "attrition", "stored_types": ["VARCHAR"]},
    ],
    "semantic_mappings": [],
}


class MockSnowflakeClient:
    """In-memory mock recording every SQL query and returning realistic HR rows."""

    def __init__(self, columns, extra_handler=None):
        self.columns = columns
        self.extra_handler = extra_handler
        self.calls = []

    def fetch_all(self, sql, params=()):
        self.calls.append((sql, params))
        if "CONTROL.APP_UPLOAD_BATCH" in sql:
            return [(params[0], "hr_data.csv", "CSV", "employee", "SUCCEEDED", 10, 10, 9, 1, 0, 9)]
        if "TYPEOF(F.VALUE)" in sql:
            return [(c["name"], c["stored_types"][0], 10) for c in self.columns]
        if "COUNT(DISTINCT F.KEY::STRING)" in sql:
            return [(len(self.columns),)]
        if "COUNT_IF(" in sql and "IS NOT NULL)" in sql and "GROUP BY" not in sql:
            return [(9,)]
        if self.extra_handler:
            handled = self.extra_handler(sql, params)
            if handled is not None:
                return handled
        return []


# ---------------------------------------------------------------------------
# 1. Silver Layer Data Cleaning & Currency Parsing
# ---------------------------------------------------------------------------

def test_silver_auto_strips_repeated_trailing_junk_without_damaging_meaningful_chars():
    rows = [
        {
            "employee_id": "E001",
            "first_name": "Ana-María O'Neil",
            "email": "Ana+hr@example.com",
            "department": "Customer Support / R&D",
            "location": "Chennai??",
            "job_title": "Senior Engineer!!!",
            "salary": "₹75,000",
        },
        {
            "employee_id": "E002",
            "first_name": "Ravi Kumar",
            "email": "ravi@example.com",
            "department": "Sales###",
            "location": "Bengaluru***",
            "job_title": "Lead Analyst~~~",
            "salary": "82000 INR",
        },
    ]
    schema = infer_schema(rows)
    assert schema["salary"] == "INTEGER"

    r1, a1 = normalized_record_with_audit(rows[0], schema)
    assert r1["location"] == "Chennai"
    assert r1["job_title"] == "Senior Engineer"
    assert r1["department"] == "Customer Support / R&D"
    assert r1["first_name"] == "Ana-María O'Neil"
    assert r1["email"] == "Ana+hr@example.com"
    assert r1["salary"] == 75000
    assert any(
        item["column_name"] == "location"
        and "stripped_trailing_special_characters" in item["transformation"]
        and item["validation_status"] == "CORRECTED"
        for item in a1
    )

    r2, _ = normalized_record_with_audit(rows[1], schema)
    assert r2["department"] == "Sales"
    assert r2["location"] == "Bengaluru"
    assert r2["job_title"] == "Lead Analyst"
    assert r2["salary"] == 82000


def test_silver_configurable_rule_strips_single_trailing_special_character():
    cfg = CleaningRuleConfig(
        strip_trailing_special=True,
        strip_leading_special=True,
        column_rules={"department": {"strip_trailing_special": True}},
    )
    cleaned, audit = normalized_record_with_audit(
        {
            "employee_id": "E010",
            "department": "Finance@",
            "location": "@Mumbai!",
            "email": "user+tag@example.com",
            "first_name": "Dr. A. P. Jr.",
        },
        {"employee_id": "STRING", "department": "STRING", "location": "STRING", "email": "STRING", "first_name": "STRING"},
        cleaning_config=cfg,
    )
    assert cleaned["department"] == "Finance"
    assert cleaned["location"] == "Mumbai"
    assert cleaned["email"] == "user+tag@example.com"
    assert cleaned["first_name"] == "Dr. A. P. Jr."
    assert any(a["column_name"] == "department" and a["validation_status"] == "CORRECTED" for a in audit)


def test_silver_preserves_punctuation_only_invalid_department_for_rejection():
    schema = {"employee_id": "STRING", "department": "STRING"}
    cleaned = normalized_record(
        {"employee_id": "E099", "department": "???"},
        schema,
        cleaning_config=CleaningRuleConfig(strip_trailing_special=True),
    )
    assert cleaned["department"] == "???"
    assert "invalid_department" in validate_record(cleaned, "employee", schema)


def test_silver_clean_records_report_summarizes_changes():
    rows = [
        {"employee_id": "E1", "location": "Chennai??", "department": "IT", "salary": "95000 INR"},
        {"employee_id": "E2", "location": "hyderabad", "department": "HR$$$", "salary": "₹60,500"},
    ]
    report = clean_records_report(rows)
    assert report["records_processed"] == 2
    assert report["values_corrected"] >= 4
    assert report["changes_by_column"]["location"] == 2
    assert report["changes_by_rule"]["stripped_trailing_special_characters"] == 2
    assert report["changes_by_column"]["department"] == 1
    assert report["cleaned_records"][0]["location"] == "Chennai"
    assert report["cleaned_records"][0]["salary"] == 95000
    assert report["cleaned_records"][1]["location"] == "Hyderabad"
    assert report["cleaned_records"][1]["department"] == "Human Resources"
    assert report["cleaned_records"][1]["salary"] == 60500


def test_pipeline_decimal_and_gold_values_support_currency_codes_and_ctc():
    assert str(_decimal("₹75,000.50", "salary")) == "75000.50"
    assert str(_decimal("99999 INR", "salary")) == "99999"
    assert str(_decimal("USD 85,000", "ctc")) == "85000"
    assert str(_decimal("€50,000", "gross_pay")) == "50000"
    gold = _gold_values({"employee_id": "E1", "department": "IT", "annual_ctc": "1200000 INR"}, "employee")
    assert str(gold["salary"]) == "1200000"


# ---------------------------------------------------------------------------
# 2. Salary Column Detection & Currency-Formatted VARCHAR Salaries
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("col_name", [
    "salary", "monthly_salary", "annual_salary", "monthly_income",
    "ctc", "annual_ctc", "basic_pay", "gross_pay", "net_pay", "base_pay", "remuneration",
])
def test_salary_statistics_detects_salary_aliases_even_when_stored_as_varchar(col_name):
    batch_id = str(uuid.uuid4())
    cols = [{"name": "employee_id", "stored_types": ["VARCHAR"]}, {"name": col_name, "stored_types": ["VARCHAR"]}]

    def handler(sql, params):
        if "MEDIAN(" in sql:
            return [(col_name, 5, 40000.0, 90000.0, 65000.0, 64000.0)]
        return None

    client = MockSnowflakeClient(cols, extra_handler=handler)
    result = SnowflakeAnalystTools(client=client).get_salary_statistics(batch_id)
    assert result["analyzed_columns"] == [col_name]
    assert result["by_source_column"][0]["average"] == 65000.0
    stat_sql = next(sql for sql, _ in client.calls if "MEDIAN(" in sql)
    assert "REGEXP_REPLACE" in stat_sql
    validate_readonly_sql(stat_sql)


def test_salary_statistics_reports_missing_column_honestly_when_absent():
    batch_id = str(uuid.uuid4())
    cols = [{"name": "employee_id", "stored_types": ["VARCHAR"]}, {"name": "department", "stored_types": ["VARCHAR"]}]
    client = MockSnowflakeClient(cols)
    with pytest.raises(ColumnUnavailable, match="Available columns"):
        SnowflakeAnalystTools(client=client).get_salary_statistics(batch_id)


# ---------------------------------------------------------------------------
# 3. Dynamic Natural-Language Business Questions (All 10 Examples + Variations)
# ---------------------------------------------------------------------------

def test_location_wise_salary_analysis_plans_and_executes_grouped_salary_query():
    batch_id = str(uuid.uuid4())

    def handler(sql, params):
        if "GROUP BY" in sql and "AVG(" in sql:
            return [("chennai", 5, 78000.0, 390000.0), ("bengaluru", 4, 92000.0, 368000.0)]
        return None

    client = MockSnowflakeClient(HR_CONTEXT["columns"], extra_handler=handler)
    tools = SnowflakeAnalystTools(client=client)
    agent = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"))

    result = agent.ask(batch_id, "Give me a location-wise salary analysis.")
    assert result["error_code"] in {None, ""}, result
    assert result["supporting_data"]["group_by"] == ["location"]
    assert result["supporting_data"]["chart_type"] == "bar"
    assert len(result["supporting_data"]["rows"]) == 2
    assert "chennai" in result["answer"].lower()
    assert "bengaluru" in result["answer"].lower()
    sql = next(s for s, _ in client.calls if "GROUP BY" in s and "AVG(" in s)
    assert "REGEXP_REPLACE" in sql
    validate_readonly_sql(sql)


def test_advanced_hr_questions_compile_accurate_schema_grounded_plans():
    # 1. Location-wise salary distribution and compare average salary across locations
    p1 = AnalystNodes._simple_schema_plan(
        "Show location-wise salary distribution and compare average salary across locations.", HR_CONTEXT
    )
    assert p1["operation"] == "group_by" and p1["group_by"] == ["location"]
    assert any(m["function"] == "avg" and m["column"] == "salary" for m in p1["metrics"])

    # 2. Which department has the highest average salary?
    p2 = AnalystNodes._simple_schema_plan("Which department has the highest average salary?", HR_CONTEXT)
    assert p2["operation"] == "top_n" and p2["group_by"] == ["department"]
    assert p2["metrics"][0]["function"] == "avg" and p2["sort_direction"] == "desc" and p2["limit"] == 1

    # 3. Top three highest-paid employees in each department (window function)
    p3 = AnalystNodes._simple_schema_plan("Find the top three highest-paid employees in each department.", HR_CONTEXT)
    assert p3["operation"] == "top_n_per_group"
    assert p3["group_by"] == ["department"] and p3["sort_by"] == "salary" and p3["limit"] == 3

    # 4. Monthly hiring and attrition trends
    p4 = AnalystNodes._simple_schema_plan("Show monthly hiring and attrition trends.", HR_CONTEXT)
    assert p4["operation"] == "multi_step" and len(p4["steps"]) == 2
    assert p4["steps"][0]["operation"] == "date_trend" and p4["steps"][0]["columns"] == ["hire_date"]

    # 5. Compare employee headcount across locations
    p5 = AnalystNodes._simple_schema_plan("Compare employee headcount across locations.", HR_CONTEXT)
    assert p5["operation"] == "group_by" and p5["group_by"] == ["location"]
    assert p5["metrics"][0]["function"] == "count_distinct"

    # 6. Identify departments with low attendance
    p6 = AnalystNodes._simple_schema_plan("Identify departments with low attendance.", HR_CONTEXT)
    assert p6["operation"] == "group_by" and p6["group_by"] == ["department"]
    assert p6["sort_direction"] == "asc"
    assert any(m["function"] == "percentage" for m in p6["metrics"])

    # 7. Calculate salary expenditure by department and location (multi-dimensional)
    p7 = AnalystNodes._simple_schema_plan("Calculate salary expenditure by department and location.", HR_CONTEXT)
    assert p7["operation"] == "group_by"
    assert set(p7["group_by"]) == {"department", "location"}
    assert p7["metrics"][0]["function"] == "sum" and p7["metrics"][0]["column"] == "salary"

    # 8. Compare employee salary against the average salary of their department
    p8 = AnalystNodes._simple_schema_plan(
        "Compare employee salary against the average salary of their department.", HR_CONTEXT
    )
    assert p8["operation"] == "compare_to_group_avg"
    assert p8["group_by"] == ["department"] and p8["sort_by"] == "salary"

    # 9. Identify workforce trends and unusual patterns / complete HR business performance report
    assert AnalystNodes._is_overall_insights_request("Identify workforce trends and unusual patterns.")
    assert AnalystNodes._is_overall_insights_request("Provide a complete HR business performance report.")


def test_top_n_per_group_and_compare_to_group_avg_sql_execution():
    batch_id = str(uuid.uuid4())

    def handler(sql, params):
        if "QUALIFY GROUP_RANK" in sql:
            return [("sales", "E1", "Alice", 95000, 1), ("sales", "E2", "Bob", 88000, 2)]
        if "DIFF_FROM_GROUP_AVG" in sql:
            return [("E1", "sales", 95000, 80000, 15000, 18.75), ("E2", "sales", 65000, 80000, -15000, -18.75)]
        return None

    client = MockSnowflakeClient(HR_CONTEXT["columns"], extra_handler=handler)
    tools = SnowflakeAnalystTools(client=client)

    res_top = tools.execute_analysis_plan(batch_id, {
        "operation": "top_n_per_group",
        "group_by": ["department"],
        "columns": ["employee_id", "first_name", "salary"],
        "sort_by": "salary",
        "sort_direction": "desc",
        "limit": 2,
    })
    assert len(res_top["rows"]) == 2
    assert res_top["rows"][0]["group_rank"] == 1
    top_sql = next(s for s, _ in client.calls if "QUALIFY GROUP_RANK" in s)
    validate_readonly_sql(top_sql)
    assert top_sql.count("%s") == len(next(p for s, p in client.calls if "QUALIFY GROUP_RANK" in s))

    res_cmp = tools.execute_analysis_plan(batch_id, {
        "operation": "compare_to_group_avg",
        "group_by": ["department"],
        "columns": ["employee_id", "salary"],
        "sort_by": "salary",
    })
    assert len(res_cmp["rows"]) == 2
    cmp_sql = next(s for s, _ in client.calls if "DIFF_FROM_GROUP_AVG" in s)
    validate_readonly_sql(cmp_sql)
    assert cmp_sql.count("%s") == len(next(p for s, p in client.calls if "DIFF_FROM_GROUP_AVG" in s))

    answer = AnalystNodes._dynamic_answer({"operation": "compare_to_group_avg", "group_by": ["department"]}, res_cmp)
    assert "1 above average" in answer and "1 below average" in answer


def test_followup_detection_recognizes_natural_followups():
    assert AnalystNodes._is_contextual_followup("What about by location?")
    assert AnalystNodes._is_contextual_followup("And for sales?")
    assert AnalystNodes._is_contextual_followup("Now show the bottom 5")
    assert AnalystNodes._is_contextual_followup("Compare that by department")
    assert not AnalystNodes._is_contextual_followup("Give me a location-wise salary analysis.")
