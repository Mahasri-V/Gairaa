import pytest

from langgraph_ai.intent import classify_question
from langgraph_ai.nodes import AnalystNodes


def test_data_quality_question_routes_to_missing_values_tool():
    assert classify_question("How many missing values are there?")[0] == "missing_values"
    assert classify_question("How many invalid values are present?")[0] == "invalid_values"
    assert classify_question("Show duplicate records.")[0] == "duplicates"
    assert classify_question("How many missing value?")[0] == "missing_values"


@pytest.mark.parametrize("question", [
    "How many employees are there?",
    "Give me the total employee count.",
    "Count all employees.",
    "How many unique employees exist?",
])
def test_employee_count_variations_share_the_schema_aware_count_intent(question):
    assert classify_question(question)[0] == "employee_count"


def test_valid_employee_total_uses_valid_identifier_count_intent():
    assert classify_question("What is the total number of valid employees?")[0] == "valid_employee_count"


def test_valid_and_invalid_record_wording_routes_to_pipeline_quality_counts():
    assert classify_question("How many valid data in a dataset?")[0] == "valid_records"
    assert classify_question("How many invalid records are there?")[0] == "invalid_records"


def test_dataset_and_hr_questions_route_to_supported_tools():
    assert classify_question("Give me a dataset summary.")[0] == "summary"
    assert classify_question("How many records were uploaded?")[0] == "total_rows"
    assert classify_question("How many records are in this dataset?")[0] == "total_rows"
    assert classify_question("Tell me about this dataset")[0] == "summary"
    assert classify_question("Which department has the highest employee count?")[0] == "department_summary"
    assert classify_question("What is the average salary?")[0] == "salary_statistics"
    assert classify_question("Show employee statistics.")[0] == "employee_count"


def test_location_employee_counts_route_to_schema_aware_group_summary():
    intent, column = classify_question("How many employees are working in each location?")
    assert (intent, column) == ("location_summary", None)


def test_total_source_rows_takes_precedence_over_attendance_keyword_in_question():
    assert classify_question("How many total source records are present in this batch?")[0] == "total_rows"


def test_multi_metric_source_count_is_not_reduced_to_duplicate_only_intent():
    question = ("How many total source records are present in the uploaded dataset? "
                "Show the Bronze, Silver, rejected, and duplicate record counts.")
    assert classify_question(question)[0] == "total_rows"
    assert classify_question("How many duplicate employee IDs are present?")[0] == "duplicates"


def test_unique_department_wording_returns_group_listing_intent():
    assert classify_question("List all unique departments.")[0] == "department_summary"
    assert classify_question("Give me the attendance summary.")[0] == "attendance_summary"
    assert classify_question("What is the date range?")[0] == "date_range"


def test_follow_up_reuses_the_previous_analysis_family():
    intent, _ = classify_question("Which column has the highest number?", "missing_values")
    assert intent == "missing_by_column"


def test_named_column_is_extracted_for_column_analysis():
    assert classify_question("Show numeric statistics for Age")[1] == "age"
    assert classify_question("Show unique values in Department")[1] == "department"
    assert classify_question("Give me the Job role distribution")[1] == "job_role"


def test_failed_live_acceptance_wording_uses_deterministic_schema_routes():
    assert classify_question("Show invalid records")[0] == "invalid_records"
    assert classify_question("Give me attendance statistics")[0] == "attendance_summary"
    assert classify_question("How many active employees are there?")[0] == "employee_status"
    assert classify_question("Show employee details for employee ID 2014") == ("employee_lookup", "2014")


def test_unsupported_or_destructive_text_does_not_become_sql():
    assert classify_question("DROP TABLE APP_FACT_HR_RECORD")[0] == "unsupported"
    assert classify_question("Tell me a poem about this dataset")[0] == "unsupported"


def test_currently_working_is_not_inferred_from_active_status():
    question = "How many employees are currently working?"
    assert classify_question(question)[0] == "employee_status"
    analyst = AnalystNodes(tools=None, config=None, model=None)
    result = analyst.response({
        "intent": "employee_status", "question": question,
        "supporting_data": {"rows": [
            {"status": "active", "employees": 7}, {"status": "contract", "employees": 2},
        ]},
    })
    assert "no approved rule" in result["answer"].lower()
    assert "active, contract" in result["answer"].lower()
    assert "There are 7 active employees" not in result["answer"]


def test_hr_acceptance_questions_compile_schema_grounded_plans_or_clarifications():
    context = {
        "dataset_type": "employee",
        "outcome_values": {"attrition": {"values": ["Yes", "No"], "category_count": 2}},
        "columns": [
            {"name": "employee_id", "stored_types": ["VARCHAR"]},
            {"name": "department", "stored_types": ["VARCHAR"]},
            {"name": "job_role", "stored_types": ["VARCHAR"]},
            {"name": "gender", "stored_types": ["VARCHAR"]},
            {"name": "employment_status", "stored_types": ["VARCHAR"]},
            {"name": "salary", "stored_types": ["NUMBER"]},
            {"name": "attendance_days", "stored_types": ["NUMBER"]},
            {"name": "working_days", "stored_types": ["NUMBER"]},
            {"name": "absence_days", "stored_types": ["NUMBER"]},
            {"name": "hire_date", "stored_types": ["DATE"]},
            {"name": "termination_date", "stored_types": ["DATE"]},
            {"name": "attrition", "stored_types": ["VARCHAR"]},
        ],
    }
    questions = [
        "How many employees are currently working?",
        "Provide department-wise employee count.",
        "Which department has the highest number of employees?",
        "Which department has the lowest number of employees?",
        "What percentage of employees belong to each department?",
        "How many employees work in each job role?",
        "What is the gender distribution?",
        "What is the employment-status distribution?",
        "What is the average salary?",
        "What is the highest and lowest salary?",
        "Provide department-wise average salary.",
        "Provide job-role-wise average salary.",
        "What is the total salary expenditure?",
        "Show employee counts in salary bands.",
        "Which department has the highest salary expenditure?",
        "What is the overall attendance percentage?",
        "Compare attendance percentages by department.",
        "How many employees have more than five absences?",
        "Show monthly employee joinings.",
        "How has headcount changed over time?",
        "What is the attrition rate?",
        "Compare headcount and salary expenditure by department.",
        "Which department has high headcount but low average salary?",
        "Identify departments with low attendance and high headcount.",
        "If 10 employees join IT, what will the new headcount be?",
        "Provide an overall HR summary.",
    ]
    plans = [AnalystNodes._simple_schema_plan(question, context)
             or AnalystNodes._general_schema_plan(question, context) for question in questions]

    assert classify_question(questions[0])[0] == "employee_status"
    assert classify_question(questions[1])[0] == "department_summary"
    assert plans[2]["operation"] == "top_n" and plans[2]["sort_direction"] == "desc"
    assert plans[3]["operation"] == "top_n" and plans[3]["sort_direction"] == "asc"
    assert plans[4]["metrics"][2]["denominator_scope"] == "selected_batch"
    assert plans[5]["group_by"] == ["job_role"] and plans[5]["metrics"][0]["function"] == "count_distinct"
    assert plans[6]["group_by"] == ["gender"] and plans[7]["group_by"] == ["employment_status"]
    assert plans[8]["metrics"][0]["function"] == "avg"
    assert [metric["function"] for metric in plans[9]["metrics"]] == ["max", "min"]
    assert plans[10]["group_by"] == ["department"] and plans[10]["metrics"][0]["function"] == "avg"
    assert plans[11]["group_by"] == ["job_role"] and plans[11]["metrics"][0]["function"] == "avg"
    assert plans[12]["metrics"][0]["function"] == "sum"
    assert plans[13]["operation"] == "range_bands" and plans[13]["band_method"] == "quartile"
    assert plans[14]["operation"] == "top_n" and plans[14]["metrics"][0]["function"] == "sum"
    assert plans[15]["metrics"][2]["function"] == "percentage"
    assert plans[16]["group_by"] == ["department"] and plans[16]["metrics"][2]["function"] == "percentage"
    assert plans[17]["filters"] == [{"column": "absence_days", "operator": "gt", "value": "5"}]
    assert plans[18]["operation"] == "date_trend" and plans[18]["columns"] == ["hire_date"]
    assert plans[19]["operation"] == "clarify"
    attrition = AnalystNodes._repairable_structured_plan(questions[20], context)
    assert attrition["metrics"][1]["condition"]["value"] == "Yes"
    assert plans[21]["group_by"] == ["department"] and len(plans[21]["metrics"]) == 2
    assert plans[22]["operation"] == "clarify" and plans[23]["operation"] == "clarify"
    assert plans[24]["hypothetical_delta"] == 10
    assert classify_question(questions[25])[0] == "summary"
