"""Regression tests for all 15 HR analytical questions, dynamic column aliases,
tie handling, multi-section HR report, Warehouse Explorer routes, and Silver cleaning.
"""
from __future__ import annotations

import uuid
import pytest

from langgraph_ai.nodes import AnalystNodes
from langgraph_ai.intent import classify_question
from langgraph_ai.tools import SnowflakeAnalystTools
from snowflake_hr_app.processing.transform import (
    infer_schema,
    normalized_record_with_audit,
)


STD_CTX = {
    "batch_id": "8e7768d0-ca8f-451d-9502-9ecea4c5afde",
    "dataset_type": "employee",
    "status": "SUCCEEDED",
    "outcome_values": {},
    "columns": [
        {"name": "employee_id", "stored_types": ["VARCHAR"]},
        {"name": "first_name", "stored_types": ["VARCHAR"]},
        {"name": "last_name", "stored_types": ["VARCHAR"]},
        {"name": "email", "stored_types": ["VARCHAR"]},
        {"name": "department", "stored_types": ["VARCHAR"]},
        {"name": "location", "stored_types": ["VARCHAR"]},
        {"name": "job_title", "stored_types": ["VARCHAR"]},
        {"name": "gender", "stored_types": ["VARCHAR"]},
        {"name": "employment_status", "stored_types": ["VARCHAR"]},
        {"name": "salary", "stored_types": ["NUMBER"]},
        {"name": "hire_date", "stored_types": ["DATE"]},
        {"name": "attendance_days", "stored_types": ["NUMBER"]},
        {"name": "leave_days", "stored_types": ["NUMBER"]},
    ],
    "semantic_mappings": [],
}

ALT_CTX = {
    "batch_id": str(uuid.uuid4()),
    "dataset_type": "employee",
    "status": "SUCCEEDED",
    "outcome_values": {},
    "columns": [
        {"name": "employee_number", "stored_types": ["VARCHAR"]},
        {"name": "emp_name", "stored_types": ["VARCHAR"]},
        {"name": "dept", "stored_types": ["VARCHAR"]},
        {"name": "city", "stored_types": ["VARCHAR"]},
        {"name": "monthly_salary", "stored_types": ["NUMBER"]},
        {"name": "date_of_joining", "stored_types": ["DATE"]},
    ],
    "semantic_mappings": [],
}


def test_all_15_required_questions_produce_exact_plans():
    p1 = AnalystNodes._simple_schema_plan("Show the employee count for each location.", STD_CTX)
    assert p1["operation"] == "group_by" and p1["group_by"] == ["location"]
    assert p1["metrics"][0]["function"] == "count_distinct"

    intent2, _ = classify_question("How many active and inactive employees are there?")
    assert intent2 == "employee_status"

    p3 = AnalystNodes._simple_schema_plan("Show the department-wise employee distribution as percentages.", STD_CTX)
    assert p3["operation"] == "group_by" and p3["group_by"] == ["department"]
    assert any(m["function"] == "percentage" and m.get("denominator_scope") == "selected_batch" for m in p3["metrics"])

    p4 = AnalystNodes._simple_schema_plan("Show the total number of employees hired each year.", STD_CTX)
    assert p4["operation"] == "date_trend" and p4["date_granularity"] == "year" and p4["columns"] == ["hire_date"]

    p5 = AnalystNodes._simple_schema_plan("Which year had the highest number of hires?", STD_CTX)
    assert p5["operation"] == "date_trend" and p5["date_granularity"] == "year" and p5.get("include_ties") is True

    p6 = AnalystNodes._simple_schema_plan("Find the employee with the highest salary.", STD_CTX)
    assert p6["operation"] == "extrema_records" and p6["sort_direction"] == "desc" and p6.get("include_ties") is True
    assert "employee_id" in p6["columns"] and "first_name" in p6["columns"] and "salary" in p6["columns"]

    p7 = AnalystNodes._simple_schema_plan("Find the employee with the lowest salary.", STD_CTX)
    assert p7["operation"] == "extrema_records" and p7["sort_direction"] == "asc" and p7.get("include_ties") is True

    p8 = AnalystNodes._simple_schema_plan("Show minimum, maximum, and average salary for each location.", STD_CTX)
    assert p8["operation"] == "group_by" and p8["group_by"] == ["location"]
    assert [m["function"] for m in p8["metrics"]] == ["min", "max", "avg"]

    p9 = AnalystNodes._simple_schema_plan("Compare average salaries between different departments.", STD_CTX)
    assert p9["operation"] == "group_by" and p9["group_by"] == ["department"]
    assert p9["metrics"][0]["function"] == "avg"

    p10 = AnalystNodes._simple_schema_plan("Identify employees earning above the company-wide average salary.", STD_CTX)
    assert p10["operation"] == "above_global_avg" and "salary" in p10["columns"] and "employee_id" in p10["columns"]

    p11 = AnalystNodes._simple_schema_plan("Show the top five departments by average salary.", STD_CTX)
    assert p11["operation"] == "top_n" and p11["group_by"] == ["department"]
    assert p11["limit"] == 5 and p11["sort_by"] == "metric_1" and p11["sort_direction"] == "desc"

    p12 = AnalystNodes._simple_schema_plan("Calculate total salary expenditure for each location.", STD_CTX)
    assert p12["operation"] == "group_by" and p12["group_by"] == ["location"] and p12["metrics"][0]["function"] == "sum"

    p13 = AnalystNodes._simple_schema_plan("Show average attendance by department.", STD_CTX)
    assert p13["operation"] == "group_by" and p13["group_by"] == ["department"]
    assert p13["metrics"][0]["function"] == "avg" and p13["metrics"][0]["column"] == "attendance_days"

    p14 = AnalystNodes._simple_schema_plan("Find salary outliers.", STD_CTX)
    assert p14["operation"] == "outliers" and p14["columns"] == ["salary"]

    assert AnalystNodes._is_overall_insights_request("Generate a complete HR analytics report.") is True


def test_alternative_column_names_resolve_dynamically():
    p_dept = AnalystNodes._simple_schema_plan("Show top 3 departments by average salary.", ALT_CTX)
    assert p_dept["group_by"] == ["dept"] and p_dept["metrics"][0]["column"] == "monthly_salary" and p_dept["limit"] == 3

    p_high = AnalystNodes._simple_schema_plan("Find the employee with the highest salary.", ALT_CTX)
    assert p_high["operation"] == "extrema_records"
    assert "employee_number" in p_high["columns"] and "emp_name" in p_high["columns"] and "dept" in p_high["columns"]

    p_hire = AnalystNodes._simple_schema_plan("Show the total number of employees hired each year.", ALT_CTX)
    assert p_hire["operation"] == "date_trend" and p_hire["columns"] == ["date_of_joining"]


def test_hr_insights_report_includes_all_required_sections():
    tools = SnowflakeAnalystTools(client=object())
    steps = tools._automatic_insight_steps(STD_CTX)
    labels = " | ".join(s["label"].lower() for s in steps)
    assert "data quality" in labels
    assert "headcount" in labels
    assert "department" in labels
    assert "location" in labels
    assert "salary" in labels
    assert "expenditure" in labels
    assert "attendance" in labels
    assert "hiring" in labels


def test_silver_cleaning_required_exact_examples():
    schema = {"location": "STRING", "department": "STRING", "employment_status": "STRING"}
    expected = [
        ("location", "chennai??", "Chennai"),
        ("location", "chenai", "Chennai"),
        ("location", "banglore", "Bengaluru"),
        ("employment_status", "Actve", "Active"),
        ("department", "Human Resouces", "Human Resources"),
        ("department", "Finan@ce", "Finance"),
    ]
    for col, raw, want in expected:
        cleaned, audit = normalized_record_with_audit({col: raw}, schema)
        assert cleaned[col] == want, f"{col}: {raw!r} -> {cleaned[col]!r}"
        assert any(a["validation_status"] == "CORRECTED" for a in audit)


def test_warehouse_explorer_routes_registered():
    import sys
    from pathlib import Path
    app_dir = str(Path(__file__).resolve().parents[2] / "snowflake_hr_app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    from backend import main as api
    paths = {r.path for r in api.app.routes}
    assert "/api/warehouse/tables" in paths
    assert "/api/warehouse/tables/{schema}/{table_name}" in paths
    assert "/api/warehouse/compare-bronze-silver" in paths


def test_column_labels_and_ties_returned_for_group_by_and_extrema():
    class MockClient:
        def fetch_all(self, sql, params=()):
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "hr.csv", "CSV", "employee", "SUCCEEDED", 4, 4, 4, 0, 0, 4)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("employee_id", "VARCHAR", 4), ("department", "VARCHAR", 4), ("salary", "NUMBER", 4)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(3,)]
            if "EXTREMA_RANK" in sql:
                return [("E1", "Sales", "90000"), ("E2", "IT", "90000")]
            return [("sales", 2), ("it", 2)]

    bid = str(uuid.uuid4())
    tools = SnowflakeAnalystTools(client=MockClient())
    gb = tools.execute_analysis_plan(bid, {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [{"function": "count_distinct", "column": "employee_id", "alias": "employee_count"}],
    })
    assert gb["column_labels"] == {"group_1": "department"}

    ex = tools.execute_analysis_plan(bid, {
        "operation": "extrema_records", "columns": ["employee_id", "department", "salary"],
        "sort_by": "salary", "sort_direction": "desc", "include_ties": True,
    })
    assert ex["operation"] == "extrema_records"
    assert len(ex["rows"]) == 2
    assert "2 tied records" in AnalystNodes._dynamic_answer({}, ex)


def test_four_planner_unavailable_fallback_questions_and_model_name():
    """Verify deterministic SQL fallback handles multi-metric compare, comma salary, year-only hire_date, and word experience."""
    from langgraph_ai.agent import AnalystAgent
    from langgraph_ai.config import AnalystConfig
    ctx = {
        "batch_id": str(uuid.uuid4()),
        "dataset_type": "employee",
        "columns": [
            {"name": "employee_id", "stored_types": ["VARCHAR"]},
            {"name": "first_name", "stored_types": ["VARCHAR"]},
            {"name": "department", "stored_types": ["VARCHAR"]},
            {"name": "salary", "stored_types": ["NUMBER"]},
            {"name": "hire_date", "stored_types": ["DATE"]},
            {"name": "total_working_years", "stored_types": ["NUMBER"]},
            {"name": "training_hours", "stored_types": ["NUMBER"]},
            {"name": "job_satisfaction", "stored_types": ["NUMBER"]},
        ],
        "semantic_mappings": [],
        "outcome_values": {},
    }

    p1 = AnalystNodes._simple_schema_plan("Compare training hours and job satisfaction by department.", ctx)
    assert p1 is not None and p1["operation"] == "group_by" and p1["group_by"] == ["department"]
    assert [(m["function"], m["column"]) for m in p1["metrics"]] == [("avg", "training_hours"), ("avg", "job_satisfaction")]

    p2 = AnalystNodes._deterministic_record_filter_plan("Show employees earning above 280,000.", ctx)
    assert p2 is not None and p2["operation"] == "records"
    assert p2["filters"] == [{"column": "salary", "operator": "gt", "value": "280000"}]

    p3 = AnalystNodes._deterministic_record_filter_plan("List employees who joined after 2023.", ctx)
    assert p3 is not None and p3["operation"] == "records"
    assert p3["filters"] == [{"column": "hire_date", "operator": "date_gte", "value": "2024-01-01"}]

    p4 = AnalystNodes._deterministic_record_filter_plan("Find employees with more than ten years of experience.", ctx)
    assert p4 is not None and p4["operation"] == "records"
    assert p4["filters"] == [{"column": "total_working_years", "operator": "gt", "value": "10"}]

    class MockTools:
        def get_dataset_context(self, batch_id): return {**ctx, "batch_id": batch_id}
        def get_simple_dataset_context(self, batch_id): return {**ctx, "batch_id": batch_id}
        def cache_dataset_context(self, _c): pass
        def execute_analysis_plan(self, batch_id, _plan):
            return {"batch_id": batch_id, "operation": "records", "columns": ["employee_id", "salary"], "rows": []}

    class UnavailableModel:
        def invoke(self, *_a, **_kw): raise RuntimeError("unavailable")
        def with_structured_output(self, *_a, **_kw): return self

    agent = AnalystAgent(tools=MockTools(), config=AnalystConfig(provider="groq", model="openai/gpt-oss-20b"), model=UnavailableModel())
    res = agent.ask(ctx["batch_id"], "Show employees earning above 280,000.")
    assert res["error_code"] in (None, "")
    assert res["model_status"] == "deterministic_schema_filter"
    assert res["model_name"] == "deterministic"
