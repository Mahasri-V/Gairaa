from __future__ import annotations

import uuid
import sys
import types

import pytest

pytest.importorskip("langgraph")

from langgraph_ai.agent import AnalystAgent
from langgraph_ai.config import AnalystConfig
from langgraph_ai.nodes import AnalysisPlan, AnalysisStep, AnalystNodes, PlanMetric
from langgraph_ai.tools import PipelineNotComplete


def test_groq_provider_configuration_and_model_factory(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
    monkeypatch.setenv("AI_LLM_TIMEOUT_SECONDS", "20")
    captured = {}

    class StubGroq:
        def __init__(self, **kwargs):
            captured["groq"] = kwargs

        def invoke(self, prompt, **_kwargs):
            captured["prompt"] = prompt
            return type("Response", (), {"content": "OK"})()

    class StubOllama:
        def __init__(self, **kwargs):
            captured["ollama"] = kwargs

    monkeypatch.setitem(sys.modules, "langchain_groq", types.SimpleNamespace(ChatGroq=StubGroq))
    monkeypatch.setitem(sys.modules, "langchain_ollama", types.SimpleNamespace(ChatOllama=StubOllama))
    config = AnalystConfig.from_env()

    assert config.provider == "groq"
    assert config.model == "openai/gpt-oss-20b"
    assert config.fallback_provider == "ollama"
    assert config.fallback_model == "qwen2.5:3b"
    assert config.llm_configured
    from langgraph_ai.config import ProviderChatFacade, make_chat_model
    model = make_chat_model(config)
    assert isinstance(model, ProviderChatFacade)
    assert model.last_used_provider == "groq"
    assert model.last_used_model == "openai/gpt-oss-20b"
    assert model.invoke("synthetic prompt").content == "OK"
    assert captured["groq"]["request_timeout"] == 20
    assert captured["groq"]["max_retries"] == 0
    assert captured["ollama"]["model"] == "qwen2.5:3b"


def test_semantic_mapping_failure_does_not_drop_snowflake_context():
    batch_id = str(uuid.uuid4())

    class EnrichmentFailureTools(FakeTools):
        def get_dataset_context(self, selected_batch):
            return {
                **super().get_dataset_context(selected_batch),
                "columns": [{"name": "segment_z", "stored_types": ["VARCHAR"]}],
                "semantic_mappings": [],
            }

        def cache_dataset_context(self, _context):
            self.cached = True

    class EnrichmentFailureModel:
        def with_structured_output(self, _schema):
            raise TimeoutError("synthetic mapping provider failure")

    tools = EnrichmentFailureTools()
    nodes = AnalystNodes(
        tools=tools, config=AnalystConfig(provider="none"), model=EnrichmentFailureModel(),
    )

    result = nodes.dataset_context({"batch_id": batch_id, "question": "Interpret the observed batch fields."})

    assert result["dataset_context"]["batch_id"] == batch_id
    assert result.get("error_code") is None
    assert tools.cached is True


def test_semantic_mapping_receives_schema_without_sample_values():
    batch_id = str(uuid.uuid4())

    class MappingTools(FakeTools):
        profile_requested = False

        def get_dataset_context(self, selected_batch):
            return {
                **super().get_dataset_context(selected_batch),
                "columns": [{"name": "segment_z", "stored_types": ["VARCHAR"]}],
                "semantic_mappings": [],
            }

        def get_mapping_profile(self, _batch_id, _columns):
            self.profile_requested = True
            return [{"column": "segment_z", "values": ["synthetic-sensitive-value"]}]

        def cache_dataset_context(self, _context):
            pass

    class MappingModel:
        def __init__(self):
            self.payload = None

        def with_structured_output(self, _schema):
            return self

        def invoke(self, messages):
            self.payload = __import__("json").loads(messages[-1].content)
            return type("MappingResult", (), {"model_dump": lambda _self: {"mappings": []}})()

    tools = MappingTools()
    model = MappingModel()
    nodes = AnalystNodes(tools=tools, config=AnalystConfig(provider="none"), model=model)

    nodes.dataset_context({"batch_id": batch_id, "question": "Interpret the observed batch fields."})

    assert model.payload == {"schema": [{"name": "segment_z", "stored_types": ["VARCHAR"]}]}
    assert tools.profile_requested is False


def test_simple_employee_count_uses_discovered_identifier_without_calling_llm():
    batch_id = str(uuid.uuid4())

    class CountingTools(PlannedTools):
        def __init__(self):
            self.executed_plans = []

        def get_dataset_context(self, selected_batch):
            return {"batch_id": selected_batch, "dataset_type": "people", "status": "SUCCEEDED",
                    "columns": [{"name": "worker_ref", "stored_types": ["VARCHAR"]}],
                    "semantic_mappings": [{"column_name": "worker_ref", "semantic_name": "Staff Identifier",
                                           "aliases": ["Employee ID"]}]}

        def get_employee_count(self, selected_batch):
            self.executed_plans.append((selected_batch, "schema_count"))
            return {"batch_id": selected_batch, "employee_count": 1470,
                    "distinct_employee_ids": 1470, "valid_distinct_employee_ids": 1470,
                    "total_source_rows": 1470, "valid_rows": 1470,
                    "rejected_rows": 0, "pipeline_duplicate_extra_rows": 0,
                    "identifier_column": "worker_ref", "source": "selected batch Silver records"}

    class MustNotCallPlanner:
        def with_structured_output(self, _schema):
            raise AssertionError("simple count should not invoke Ollama")

    tools = CountingTools()
    result = AnalystAgent(tools=tools, config=AnalystConfig(provider="none", model="qwen2.5:3b"),
                          model=MustNotCallPlanner()).ask(batch_id, "How many employees are there?")

    assert result["error_code"] in {None, ""}, result
    assert result["model_status"] == "deterministic_schema_count"
    assert result["supporting_data"]["distinct_employee_ids"] == 1470
    assert len(tools.executed_plans) == 1
    selected_batch, plan = tools.executed_plans[0]
    assert selected_batch == batch_id
    assert plan == "schema_count"


def test_valid_employee_total_uses_valid_distinct_ids_without_calling_ollama():
    batch_id = str(uuid.uuid4())

    class ValidEmployeeTools(PlannedTools):
        def get_simple_dataset_context(self, selected_batch):
            return {"batch_id": selected_batch, "dataset_type": "people", "status": "SUCCEEDED",
                    "columns": [{"name": "worker_ref", "stored_types": ["VARCHAR"]}],
                    "semantic_mappings": []}

        def get_employee_count(self, selected_batch):
            return {"batch_id": selected_batch, "employee_count": 96,
                    "distinct_employee_ids": 96, "valid_distinct_employee_ids": 86,
                    "identifier_column": "worker_ref", "source": "Silver"}

    class MustNotCallPlanner:
        def with_structured_output(self, _schema):
            raise AssertionError("valid employee count is schema-resolved and must not call Ollama")

    result = AnalystAgent(
        tools=ValidEmployeeTools(), config=AnalystConfig(provider="none", model="qwen2.5:3b"),
        model=MustNotCallPlanner(),
    ).ask(batch_id, "What is the total number of valid employees?")

    assert result["analysis_type"] == "valid_employee_count"
    assert result["batch_id"] == batch_id
    assert result["model_status"] == "deterministic_schema_count"
    assert result["supporting_data"]["valid_distinct_employee_ids"] == 86
    assert "86 distinct employees with valid Silver records" in result["answer"]


def test_simple_average_age_and_department_count_resolve_from_non_ibm_schema():
    context = {"dataset_type": "student", "columns": [
        {"name": "participant_age", "stored_types": ["NUMBER"]},
        {"name": "academic_division", "stored_types": ["VARCHAR"]},
    ]}
    assert AnalystNodes._simple_schema_plan("What is the average age?", context)["metrics"] == [
        {"function": "avg", "column": "participant_age", "alias": "average_age"},
    ]
    assert AnalystNodes._simple_schema_plan("How many departments are there?", context)["metrics"] == [
        {"function": "count_distinct", "column": "academic_division", "alias": "distinct_groups"},
    ]


@pytest.mark.parametrize(("question", "dimension"), [
    ("How many employees are working in each department?", "department_name"),
    ("How many employees are working in each location?", "office_site"),
])
def test_employee_group_count_fast_plan_uses_schema_without_planner(question, dimension):
    context = {"columns": [
        {"name": dimension, "stored_types": ["VARCHAR"]},
        {"name": "worker_key", "stored_types": ["VARCHAR"]},
    ], "semantic_mappings": []}
    assert AnalystNodes._simple_schema_question(question)
    plan = AnalystNodes._simple_schema_plan(question, context)
    assert plan["operation"] == "group_by"
    assert plan["group_by"] == [dimension]
    # Headcount deduplicates the discovered employee key instead of counting source rows.
    assert plan["metrics"] == [{"function": "count_distinct", "column": "worker_key", "alias": "employee_count"}]
    assert plan["chart_type"] == "bar"


def test_grouped_employee_count_clarifies_without_discovered_identifier():
    context = {"columns": [
        {"name": "department_name", "stored_types": ["VARCHAR"]},
    ], "semantic_mappings": []}

    plan = AnalystNodes._simple_schema_plan(
        "Show employee count by department in a bar chart.", context,
    )

    assert plan["operation"] == "clarify"
    assert "unique employee identifier" in plan["clarification"]


def test_grouped_employee_count_fast_path_uses_distinct_discovered_identifier():
    context = {"columns": [
        {"name": "department_name", "stored_types": ["VARCHAR"]},
        {"name": "worker_key", "stored_types": ["VARCHAR"]},
    ], "semantic_mappings": []}

    plan = AnalystNodes._simple_schema_plan(
        "Show employee count by department in a bar chart.", context,
    )

    assert plan["operation"] == "group_by"
    assert plan["group_by"] == ["department_name"]
    assert plan["metrics"] == [
        {"function": "count_distinct", "column": "worker_key", "alias": "employee_count"},
    ]


def test_suggested_questions_match_discovered_schema():
    class SchemaTools:
        def get_simple_dataset_context(self, batch_id):
            return {
                "batch_id": batch_id,
                "dataset_type": "generic",
                "columns": [
                    {"name": "department_name", "stored_types": ["VARCHAR"]},
                    {"name": "revenue", "stored_types": ["NUMBER"]},
                ],
            }

    batch_id = str(uuid.uuid4())
    agent = AnalystAgent(tools=SchemaTools(), config=AnalystConfig(provider="none"))

    questions = agent.suggested_questions(batch_id)["suggested_questions"]

    assert any("department" in question.casefold() for question in questions)
    assert not any("salary" in question.casefold() for question in questions)
    assert not any("attendance" in question.casefold() for question in questions)


@pytest.mark.parametrize(("question", "intent"), [
    ("How many employees are working in each department?", "department_summary"),
    ("Which department has the highest number of employees?", "department_summary"),
    ("Show employee count by department in a bar chart.", "department_summary"),
    ("How many employees are in each location?", "location_summary"),
])
def test_grouped_employee_question_uses_schema_summary_and_returns_chart_table_without_planner(question, intent):
    batch_id = str(uuid.uuid4())

    class GroupTools(FakeTools):
        def __init__(self):
            self.summary_batch = None

        def get_simple_dataset_context(self, selected_batch):
            return {**self.get_dataset_context(selected_batch), "columns": [
                {"name": "department_name", "stored_types": ["VARCHAR"]},
                {"name": "worker_key", "stored_types": ["VARCHAR"]},
            ], "semantic_mappings": []}

        def get_department_summary(self, selected_batch):
            self.summary_batch=selected_batch
            return {"batch_id": selected_batch, "group_column": "department_name",
                    "identifier_column": "worker_key", "rows": [
                        {"department": "Engineering", "employees": 2,
                         "percent_of_employees": 100.0, "records": 2}],
                    "departments": [{"department": "Engineering", "employees": 2,
                                     "percent_of_employees": 100.0, "records": 2}],
                    "missing_department_employees": 0, "missing_department_records": 0,
                    "missing_department_count_type": "distinct valid identifiers",
                    "columns": ["department", "employees", "percent_of_employees", "records"],
                    "chart_type": "bar", "source": "WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD"}

        def get_location_summary(self, selected_batch):
            self.summary_batch=selected_batch
            return {"batch_id": selected_batch, "group_column": "office_site",
                    "identifier_column": "worker_key", "rows": [
                        {"value": "North", "employees": 2,
                         "percent_of_employees": 100.0, "records": 2}],
                    "groups": [{"value": "North", "employees": 2,
                                "percent_of_employees": 100.0, "records": 2}],
                    "columns": ["value", "employees", "percent_of_employees", "records"],
                    "chart_type": "bar", "source": "WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD"}

    class MustNotCallPlanner:
        def with_structured_output(self, _schema):
            raise AssertionError("plain grouped headcount must not invoke Ollama")

    tools = GroupTools()
    result = AnalystAgent(tools=tools, config=AnalystConfig(provider="none", model="qwen2.5:3b"),
                          model=MustNotCallPlanner()).ask(batch_id, question)
    assert result["error_code"] in {None, ""}, result
    assert result["batch_id"] == batch_id
    assert result["model_status"] == "deterministic_grouped_count"
    assert result["analysis_type"] == intent
    assert tools.summary_batch == batch_id
    assert result["supporting_data"]["chart_type"] == "bar"
    if intent == "department_summary":
        assert result["supporting_data"]["rows"][0]["department"] == "Engineering"
    else:
        assert result["supporting_data"]["rows"][0]["value"] == "North"


def test_department_summary_answer_explains_missing_department_group():
    answer=AnalystNodes._deterministic_answer('department_summary',{
        'batch_id':'batch-a','group_column':'division_name','source':'Silver',
        'rows':[{'department':'(Missing department)','employees':2,'percent_of_employees':10.0,'records':2}],
        'missing_department_employees':2,'missing_department_records':2,
        'missing_department_count_type':'distinct valid identifiers',
    })
    assert "'(Missing department)'" in answer
    assert 'not assigned to a named department' in answer
    assert '10.00% of valid distinct employees' in answer


def test_source_record_count_uses_deterministic_result_when_model_is_unavailable():
    class RowCountTools(FakeTools):
        def get_simple_dataset_context(self, batch_id):
            return self.get_dataset_context(batch_id)
        def get_total_rows(self, batch_id):
            return {"batch_id": batch_id, "total_rows": 100, "valid_rows": 85,
                    "rejected_rows": 12, "duplicate_rows": 3,
                    "distinct_employee_ids": 96, "identifier_column": "worker_id",
                    "source": ["BRONZE.APP_UPLOAD_RECORD", "SILVER.APP_CLEAN_RECORD"]}

    class MustNotCallModel:
        def with_structured_output(self, _schema):
            raise AssertionError("source row count must not depend on the LLM")

    result = AnalystAgent(tools=RowCountTools(), config=AnalystConfig(provider="none", model="qwen2.5:3b"),
                          model=MustNotCallModel()).ask(
        str(uuid.uuid4()), "How many total source records are present in the uploaded dataset? "
                           "Show the Bronze, Silver, rejected, and duplicate record counts.")
    assert result["analysis_type"] == "total_rows"
    assert "100 Bronze source rows" in result["answer"]
    assert "85 valid Silver rows" in result["answer"]
    assert "12 rejected rows" in result["answer"]
    assert "3 duplicate rows" in result["answer"]
    assert "attendance status" not in result["answer"].lower()
    assert result["supporting_data"]["distinct_employee_ids"] == 96


def test_supported_salary_ranking_falls_back_to_validated_plan_when_ollama_times_out():
    class UnavailablePlanner:
        def with_structured_output(self, _schema):
            class Structured:
                def invoke(self, _messages):
                    raise TimeoutError("local model timeout")
            return Structured()

    tools = RankingTools()
    result = AnalystAgent(tools=tools, config=AnalystConfig(provider="none", model="qwen2.5:3b"),
                          model=UnavailablePlanner()).ask(
        str(uuid.uuid4()), "Compare average monthly income by department and sort highest first.")

    assert result["error_code"] in {None, ""}
    assert result["model_status"] == "deterministic_schema_fallback"
    assert len(tools.executed_plans) == 1
    plan = tools.executed_plans[0][1]
    assert plan["operation"] == "top_n"
    assert plan["group_by"] == ["department"]
    assert plan["metrics"] == [{"function": "avg", "column": "monthly_income"}]
    assert plan["sort_by"] == "metric_1"
    assert plan["sort_direction"] == "desc"


def test_snowflake_count_failure_is_reported_separately_from_ollama_failure():
    class FailingAnalysisTools(PlannedTools):
        def execute_analysis_plan(self, _batch_id, _plan):
            raise TimeoutError("Snowflake query timeout")

    nodes = AnalystNodes(tools=FailingAnalysisTools(), config=AnalystConfig(provider="none"))
    state = {"batch_id": str(uuid.uuid4()), "selected_tool": "execute_analysis_plan",
             "analysis_plan": {"operation": "aggregate", "metrics": [{"function": "count"}]}}

    result = nodes.analysis(state)

    assert result["error_code"] == "ANALYSIS_FAILED"
    assert "read-only analysis query failed" in result["error_message"]


def test_groq_provider_without_key_fails_closed(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        AnalystConfig.from_env()

    monkeypatch.setenv("AI_PROVIDER", "openai")
    with pytest.raises(ValueError, match="AI_PROVIDER"):
        AnalystConfig.from_env()


class FakeTools:
    config = AnalystConfig(provider="none")

    def get_dataset_context(self, batch_id):
        return {"batch_id": batch_id, "file_name": "fixture.csv", "file_format": "CSV",
                "dataset_type": "employee", "status": "SUCCEEDED", "total_rows": 3,
                "column_count": 2, "columns": [{"name": "department"}, {"name": "employee_id"}]}

    def get_missing_values(self, batch_id):
        return {"batch_id": batch_id, "missing_values": 3, "by_column": [{"column": "department", "count": 2}]}

    def get_missing_values_by_column(self, batch_id):
        return {"batch_id": batch_id, "by_column": [{"column": "department", "count": 2}]}

    def get_valid_record_counts(self, batch_id):
        return {"batch_id": batch_id, "total_rows": 3, "valid_rows": 2, "rejected_rows": 1, "duplicate_rows": 0}

    def get_invalid_record_counts(self, batch_id):
        return {"batch_id": batch_id, "total_rows": 3, "valid_rows": 2, "rejected_rows": 1, "duplicate_rows": 0}

    def get_dataset_summary(self, batch_id):
        return {"batch_id": batch_id, "dataset": self.get_dataset_context(batch_id), "quality": {}}

    def get_total_rows(self, batch_id):
        return {"batch_id": batch_id, "total_rows": 3}


class PendingTools(FakeTools):
    def get_dataset_context(self, batch_id):
        raise PipelineNotComplete("This upload is SILVER_RUNNING. Analysis is available after processing succeeds.")


class BrokenTools(FakeTools):
    def get_dataset_context(self, batch_id):
        raise RuntimeError("internal connector detail")

    def execute_analysis_plan(self, batch_id, plan):
        raise AssertionError("unsupported requests must not reach an analysis tool")


class PlannedTools(FakeTools):
    def execute_analysis_plan(self, batch_id, plan):
        if plan["operation"] in {"multi_step", "insights"}:
            return {"batch_id": batch_id, "operation": plan["operation"], "steps": [
                {"label": step.get("label"), "plan": step, "result": {
                    "batch_id": batch_id, "operation": step.get("operation"), "group_by": step.get("group_by", []),
                    "rows": [{"group_1": "Engineering", "count_records": 2}],
                }} for step in plan["steps"]
            ]}
        return {"batch_id": batch_id, "operation": plan["operation"],
                "group_by": plan.get("group_by", []),
                "columns": ["group_1", "count_records"],
                "rows": [{"group_1": "Engineering", "count_records": 2}], "chart_type": "bar"}

    def get_total_rows(self, batch_id):
        return {"batch_id": batch_id, "total_rows": 3}


class StructuredPlanner:
    def __init__(self, owner):
        self.owner = owner

    def invoke(self, messages):
        payload = __import__("json").loads(messages[-1].content)
        self.owner.payloads.append(payload)
        if "poem" in payload["question"].lower():
            return AnalysisPlan(operation="unrelated")
        if "which one" in payload["question"].lower():
            return AnalysisPlan(operation="clarify", clarification="Which department or metric do you mean?")
        if "patterns" in payload["question"].lower():
            return AnalysisPlan(operation="insights", steps=[
                AnalysisStep(operation="group_by", label="Role counts", group_by=["department"], metrics=[{"function": "count"}]),
                AnalysisStep(operation="aggregate", label="Employee ID statistics", metrics=[{"function": "count_distinct", "column": "employee_id"}]),
            ])
        if len(self.owner.payloads) == 1:
            return AnalysisPlan(operation="group_by", group_by=["department"],
                                metrics=[{"function": "count"}], limit=5)
        return AnalysisPlan(operation="group_by", group_by=["department"],
                            metrics=[{"function": "count"}], limit=5)


class DynamicModel:
    def __init__(self):
        self.payloads = []

    def with_structured_output(self, _schema):
        return StructuredPlanner(self)

    def invoke(self, _messages):
        return type("Response", (), {"content": "Department counts are shown in the result table."})()


def agent(tools=None):
    return AnalystAgent(tools=tools or FakeTools(), config=AnalystConfig(provider="none"))


def test_graph_returns_evidence_for_selected_batch():
    batch_id = str(uuid.uuid4())
    result = agent().ask(batch_id, "How many missing values are there?")
    assert result["batch_id"] == batch_id
    assert result["analysis_type"] == "missing_values"
    assert result["supporting_data"]["missing_values"] == 3
    assert "Total missing cells recorded after pipeline standardization: 3" in result["answer"]


def test_missing_or_invalid_batch_is_rejected_before_graph_or_tools_run():
    class CallTrackingTools(FakeTools):
        context_calls = 0

        def get_dataset_context(self, batch_id):
            self.context_calls += 1
            return super().get_dataset_context(batch_id)

    tools = CallTrackingTools()
    analyst = agent(tools)
    missing = analyst.ask(None, "How many valid records are in this dataset?")
    invalid = analyst.ask("not-a-batch-id", "How many valid records are in this dataset?")
    assert missing["error_code"] == "NO_DATASET_SELECTED"
    assert invalid["error_code"] == "DATASET_NOT_FOUND"
    assert missing["supporting_data"] is None and invalid["supporting_data"] is None
    assert tools.context_calls == 0


def test_mismatched_supporting_evidence_is_discarded():
    class WrongBatchTools(FakeTools):
        def get_missing_values(self, batch_id):
            return {"batch_id": str(uuid.uuid4()), "missing_values": 999, "by_column": []}

    result = agent(WrongBatchTools()).ask(str(uuid.uuid4()), "How many missing values?")
    assert result["error_code"] == "EVIDENCE_BATCH_MISMATCH"
    assert result["supporting_data"] is None


def test_new_question_does_not_receive_previous_salary_metric_or_turns():
    batch_id = str(uuid.uuid4())

    class CapturingPlanner:
        def __init__(self):
            self.payloads = []

        def with_structured_output(self, _schema):
            owner = self
            class Structured:
                def invoke(inner_self, messages):
                    payload = __import__("json").loads(messages[-1].content)
                    owner.payloads.append(payload)
                    if "average salary" in payload["question"].lower():
                        return AnalysisPlan(operation="group_by", group_by=["department"],
                                            metrics=[{"function": "avg", "column": "salary"}])
                    return AnalysisPlan(operation="group_by", group_by=["department"],
                                        metrics=[{"function": "count", "column": None}])
            return Structured()

    class DepartmentSalaryTools(PlannedTools):
        executed = []

        def get_dataset_context(self, batch_id):
            return {**super().get_dataset_context(batch_id), "columns": [
                {"name": "department", "stored_types": ["VARCHAR"]},
                {"name": "salary", "stored_types": ["VARCHAR"]},
                {"name": "employee_number", "stored_types": ["VARCHAR"]},
            ]}

        def execute_analysis_plan(self, batch_id, plan):
            self.executed.append((batch_id, plan))
            return {"batch_id": batch_id, "operation": plan["operation"],
                    "group_by": plan["group_by"], "columns": ["group_1", "metric"],
                    "rows": [{"group_1": "Sales", "metric": 123}], "chart_type": "bar"}

    tools = DepartmentSalaryTools()
    model = CapturingPlanner()
    analyst = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=model)
    first = analyst.ask(batch_id, "Show average salary by department.")
    second = analyst.ask(batch_id, "Show employee count by department.", first["conversation_id"])

    assert all("batch_id" not in payload for payload in model.payloads)
    assert "previous_plan" not in model.payloads[1]
    assert "recent_turns" not in model.payloads[1]
    assert tools.executed[0][1]["metrics"][0]["function"] == "count_distinct"
    assert tools.executed[0][1]["metrics"][1]["function"] == "avg"
    assert tools.executed[1][1]["metrics"] == [
        {"function": "count_distinct", "column": "employee_number", "alias": "employee_count"}
    ]
    assert second["supporting_data"]["batch_id"] == batch_id


def test_employee_count_question_repairs_a_stale_average_salary_plan():
    stale_average_plan = {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [{"function": "avg", "column": "monthly_income"}],
        "sort_by": "metric_1", "sort_direction": "desc", "limit": 20,
    }

    class StalePlanner(DynamicModel):
        def with_structured_output(self, _schema):
            class Structured:
                def invoke(inner_self, _messages):
                    return AnalysisPlan.model_validate(stale_average_plan)
            return Structured()

    tools = RankingTools()
    result = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=StalePlanner()).ask(
        str(uuid.uuid4()), "Show employee count by department."
    )
    assert result["error_code"] in {None, ""}
    assert len(tools.executed_plans) == 1
    repaired = tools.executed_plans[0][1]
    assert repaired["metrics"] == [
        {"function": "count_distinct", "column": "employee_number", "alias": "employee_count"}
    ]


def test_switching_batches_uses_new_schema_and_discards_old_batch_context():
    batch_a, batch_b = str(uuid.uuid4()), str(uuid.uuid4())

    class BatchScopedTools(PlannedTools):
        def get_dataset_context(self, batch_id):
            names = (["department", "salary"] if batch_id == batch_a else ["team", "bonus"])
            return {**super().get_dataset_context(batch_id), "batch_id": batch_id,
                    "columns": [{"name": name, "stored_types": ["VARCHAR"]} for name in names]}

        def execute_analysis_plan(self, batch_id, plan):
            context = self.get_dataset_context(batch_id)
            names = {column["name"] for column in context["columns"]}
            assert all(name in names for name in plan.get("group_by", []))
            assert all(metric.get("column") in names for metric in plan.get("metrics", []) if metric.get("column"))
            return {"batch_id": batch_id, "operation": plan["operation"],
                    "group_by": plan["group_by"], "columns": ["group_1", "avg_salary"],
                    "rows": [{"group_1": "Sales", "avg_salary": 60000}], "chart_type": "bar"}

    class BatchAwareModel:
        def __init__(self):
            self.payloads = []

        def with_structured_output(self, _schema):
            owner = self
            class Structured:
                def invoke(inner_self, messages):
                    payload = __import__("json").loads(messages[-1].content)
                    owner.payloads.append(payload)
                    names = {item["name"] for item in payload["dataset_schema"]}
                    if {"department", "salary"}.issubset(names):
                        return AnalysisPlan(operation="group_by", group_by=["department"],
                                            metrics=[{"function": "avg", "column": "salary"}])
                    return AnalysisPlan(operation="clarify", clarification="This batch has no department or salary columns.")
            return Structured()

    model = BatchAwareModel()
    analyst = AnalystAgent(tools=BatchScopedTools(), config=AnalystConfig(provider="none"), model=model)
    first = analyst.ask(batch_a, "Show average salary by department.")
    second = analyst.ask(batch_b, "Show average salary by department.", first["conversation_id"])

    assert first["supporting_data"]["batch_id"] == batch_a
    assert second["conversation_id"] != first["conversation_id"]
    assert second["batch_id"] == batch_b and second["supporting_data"] is None
    assert all("batch_id" not in payload for payload in model.payloads)
    assert {item["name"] for item in model.payloads[1]["dataset_schema"]} == {"team", "bonus"}
    assert "previous_plan" not in model.payloads[1]
    assert "recent_turns" not in model.payloads[1]


def test_quality_wording_uses_quality_tools_even_if_llm_would_count_rows():
    class WrongPlanner:
        def with_structured_output(self, _schema):
            raise AssertionError("quality wording must not be sent to the general planner")

    batch_id = str(uuid.uuid4())
    analyst = AnalystAgent(tools=FakeTools(), config=AnalystConfig(provider="none"), model=WrongPlanner())
    missing = analyst.ask(batch_id, "How many missing value?")
    valid = analyst.ask(batch_id, "How many valid data in a dataset?")

    assert missing["analysis_type"] == "missing_values"
    assert missing["supporting_data"]["missing_values"] == 3
    assert "Total missing cells recorded after pipeline standardization: 3" in missing["answer"]
    assert valid["analysis_type"] == "valid_records"
    assert valid["supporting_data"]["valid_rows"] == 2
    assert "Valid records: 2" in valid["answer"]


def test_follow_up_uses_same_conversation_and_selected_batch():
    batch_id = str(uuid.uuid4())
    analyst = agent()
    first = analyst.ask(batch_id, "How many missing values are there?")
    second = analyst.ask(batch_id, "Which column has the highest number?", first["conversation_id"])
    assert first["conversation_id"] == second["conversation_id"]
    assert second["analysis_type"] == "missing_by_column"
    assert second["supporting_data"]["by_column"] == [{"column": "department", "count": 2}]


def test_follow_up_does_not_reuse_prior_turn_evidence():
    batch_id = str(uuid.uuid4())
    analyst = agent()
    first = analyst.ask(batch_id, "How many missing values are there?")
    second = analyst.ask(batch_id, "Tell me a poem about this dataset", first["conversation_id"])
    assert second["error_code"] == "UNSUPPORTED_QUESTION"
    assert second["supporting_data"] is None


def test_column_types_answer_includes_names_and_snowflake_observed_types():
    analyst = agent()
    analyst.tools.get_column_data_types = lambda batch_id: {
        "batch_id": batch_id,
        "columns": [
            {"column": "department", "stored_types": {"VARCHAR": 3}},
            {"column": "leave_days", "stored_types": {"INTEGER": 3}},
        ],
    }

    result = analyst.ask(str(uuid.uuid4()), "What are the column names and data types?")

    assert result["analysis_type"] == "column_types"
    assert "department (VARCHAR)" in result["answer"]
    assert "leave_days (INTEGER)" in result["answer"]


def test_switching_batch_starts_a_new_conversation():
    analyst = agent()
    first = analyst.ask(str(uuid.uuid4()), "Give me a dataset summary.")
    second = analyst.ask(str(uuid.uuid4()), "Give me a dataset summary.", first["conversation_id"])
    assert first["conversation_id"] != second["conversation_id"]


def test_dynamic_planner_uses_live_schema_and_returns_structured_results():
    model = DynamicModel()
    analyst = AnalystAgent(tools=PlannedTools(), config=AnalystConfig(provider="none"), model=model)
    batch_id = str(uuid.uuid4())
    first = analyst.ask(batch_id, "Give me the Job role distribution")
    second = analyst.ask(batch_id, "Sort it highest first.", first["conversation_id"])
    assert first["analysis_type"] == "dynamic_analysis"
    assert first["supporting_data"]["rows"][0]["count_records"] == 2
    assert "Engineering" in first["answer"] and "count records=2" in first["answer"]
    assert "batch_id" not in model.payloads[0]
    assert {item["name"] for item in model.payloads[0]["dataset_schema"]} == {"department", "employee_id"}
    assert "recent_turns" not in model.payloads[1]
    assert "previous_plan" not in model.payloads[1]
    assert first["conversation_id"] == second["conversation_id"]


def test_highest_average_department_followup_reuses_only_prior_metric():
    schema = {"columns": [
        {"name": "department", "stored_types": ["VARCHAR"]},
        {"name": "salary", "stored_types": ["VARCHAR"]},
    ]}
    previous = {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [{"function": "avg", "column": "salary"}],
    }

    assert AnalystNodes._is_contextual_followup("Which department has the highest average?")
    repaired = AnalystNodes._repairable_structured_plan(
        "Which department has the highest average?", schema, previous,
    )
    assert repaired["operation"] == "top_n"
    assert repaired["group_by"] == ["department"]
    assert repaired["metrics"] == [{"function": "avg", "column": "salary"}]
    assert repaired["sort_by"] == "metric_1"
    assert repaired["sort_direction"] == "desc"
    inherited = AnalystNodes._inherit_followup_ranking_plan(
        "Which department has the highest average?",
        {"operation": "top_n", "group_by": ["department"],
         "metrics": [{"function": "avg", "column": "employee_id"}]},
        previous,
        schema,
    )
    assert inherited["metrics"] == [{"function": "avg", "column": "salary"}]
    assert AnalystNodes._analysis_intent_error(
        "Which department has the highest average?", inherited, schema,
    ) is None


def test_dynamic_planner_returns_a_specific_reason_for_unrelated_question():
    analyst = AnalystAgent(tools=PlannedTools(), config=AnalystConfig(provider="none"), model=DynamicModel())
    result = analyst.ask(str(uuid.uuid4()), "Tell me a poem about this dataset")
    assert result["error_code"] == "UNRELATED_QUESTION"
    assert result["supporting_data"] is None
    assert result["answer"] == "This question is not related to the currently selected dataset. I can help you analyze the available data."


def test_dynamic_planner_clarifies_ambiguous_dataset_question():
    analyst = AnalystAgent(tools=PlannedTools(), config=AnalystConfig(provider="none"), model=DynamicModel())
    result = analyst.ask(str(uuid.uuid4()), "Which one is highest?")
    assert result["error_code"] == "CLARIFICATION_REQUIRED"
    assert result["answer"] == "Which department or metric do you mean?"
    assert result["supporting_data"] is None


def test_dynamic_insights_plan_runs_multiple_evidence_steps():
    analyst = AnalystAgent(tools=PlannedTools(), config=AnalystConfig(provider="none"), model=DynamicModel())
    result = analyst.ask(str(uuid.uuid4()), "What patterns can you identify in this dataset?")
    assert result["analysis_type"] == "dynamic_analysis"
    assert len(result["supporting_data"]["steps"]) == 2
    assert "Role counts" in result["answer"] and "Employee ID statistics" in result["answer"]


def test_overall_summary_uses_bounded_insights_without_a_model():
    class SummaryTools(FakeTools):
        def execute_analysis_plan(self, batch_id, plan):
            assert plan["operation"] == "insights"
            return {"batch_id": batch_id, "operation": "insights", "steps": [
                {"label": "Dataset size and quality", "plan": {"operation": "summary"},
                 "result": {"batch_id": batch_id, "dataset": {"file_name": "example.csv", "total_rows": 3,
                            "column_count": 2}, "quality": {"valid_rows": 2, "rejected_rows": 1, "duplicate_rows": 0}}},
                {"label": "Average salary", "plan": {"operation": "aggregate", "metrics": [{"function": "avg", "column": "salary"}]},
                 "result": {"batch_id": batch_id, "rows": [{"avg_salary": 50000}], "group_by": []}},
            ]}

    result = AnalystAgent(tools=SummaryTools(), config=AnalystConfig(provider="none"), model=FailingPlanner()).ask(
        str(uuid.uuid4()), "Give me an overall HR summary.",
    )
    assert result["model_status"] == "deterministic_schema_insights"
    assert "avg salary=50000" in result["answer"]
    assert len(result["supporting_data"]["steps"]) == 2


class FailingPlanner:
    def with_structured_output(self, _schema):
        class Failed:
            def invoke(self, _messages):
                raise RuntimeError("provider secrets must not leak")
        return Failed()


def test_provider_failure_uses_only_safe_deterministic_fallback():
    analyst = AnalystAgent(tools=FakeTools(), config=AnalystConfig(provider="none"), model=FailingPlanner())
    result = analyst.ask(str(uuid.uuid4()), "How many records are in this dataset?")
    assert result["analysis_type"] == "total_rows"
    assert result["supporting_data"]["total_rows"] == 3
    assert "provider secrets" not in result["answer"]


class MisroutingTools(FakeTools):
    def __init__(self):
        self.department_summary_called = False

    def get_department_summary(self, batch_id):
        self.department_summary_called = True
        return {"batch_id": batch_id, "rows": [{"department": "R&D", "employee_count": 961}]}


class RankingTools(PlannedTools):
    def __init__(self):
        self.executed_plans = []

    def get_dataset_context(self, batch_id):
        return {**super().get_dataset_context(batch_id), "columns": [
            {"name": "department", "stored_types": ["VARCHAR"]},
            {"name": "monthly_income", "stored_types": ["INTEGER"]},
            {"name": "employee_number", "stored_types": ["VARCHAR"]},
        ]}

    def execute_analysis_plan(self, batch_id, plan):
        self.executed_plans.append((batch_id, plan))
        return super().execute_analysis_plan(batch_id, plan)


class HRAggregationTools(PlannedTools):
    schema = [
        {"name": "attrition", "stored_types": ["VARCHAR"]},
        {"name": "jobrole", "stored_types": ["VARCHAR"]},
        {"name": "department", "stored_types": ["VARCHAR"]},
        {"name": "employee_number", "stored_types": ["INTEGER"]},
        {"name": "monthly_income", "stored_types": ["INTEGER"]},
        {"name": "overtime", "stored_types": ["VARCHAR"]},
        {"name": "location", "stored_types": ["VARCHAR"]},
    ]

    def __init__(self):
        self.executed_plans = []

    def get_dataset_context(self, batch_id):
        return {**super().get_dataset_context(batch_id), "columns": self.schema,
                "outcome_values": {"attrition": {"values": ["Yes", "No"], "category_count": 2}}}

    def execute_analysis_plan(self, batch_id, plan):
        self.executed_plans.append((batch_id, plan))
        return {
            "batch_id": batch_id, "operation": plan["operation"],
            "group_by": plan.get("group_by", []), "columns": [],
            "rows": [{"group_1": "Engineering"}], "chart_type": plan.get("chart_type"),
        }


class GroupedCountTools(PlannedTools):
    schema = [
        {"name": "department", "stored_types": ["VARCHAR"]},
        {"name": "business_travel", "stored_types": ["VARCHAR"]},
        {"name": "job_role", "stored_types": ["VARCHAR"]},
        {"name": "marital_status", "stored_types": ["VARCHAR"]},
        {"name": "education_field", "stored_types": ["VARCHAR"]},
        {"name": "over_time", "stored_types": ["BOOLEAN"]},
        {"name": "employee_number", "stored_types": ["VARCHAR"]},
        {"name": "employee_count", "stored_types": ["INTEGER"]},
    ]

    def __init__(self):
        self.executed_plans = []

    def get_dataset_context(self, batch_id):
        return {**super().get_dataset_context(batch_id), "columns": self.schema}

    def execute_analysis_plan(self, batch_id, plan):
        self.executed_plans.append((batch_id, plan))
        return {
            "batch_id": batch_id,
            "operation": plan["operation"],
            "group_by": plan.get("group_by", []),
            "columns": ["group_1", "count_records"],
            "rows": [],
            "chart_type": None,
            "limit": plan.get("limit"),
        }


@pytest.mark.parametrize(("question", "expected"), [
    ("Show the total number of employees in each department. Sort by employee count in descending order.", {
        "operation": "group_by", "group_by": ["department"],
        "sort_by": "metric_1", "sort_direction": "desc", "limit": None,
    }),
    ("Show the number of employees in each department, sorted from highest employee count to lowest.", {
        "operation": "group_by", "group_by": ["department"],
        "sort_by": "metric_1", "sort_direction": "desc", "limit": None,
    }),
    ("Show the number of employees for each BusinessTravel category, sorted by frequency.", {
        "operation": "group_by", "group_by": ["business_travel"],
        "sort_by": "metric_1", "sort_direction": "desc", "limit": None,
    }),
    ("How many employees are in each JobRole?", {
        "operation": "group_by", "group_by": ["job_role"],
        "sort_by": None, "sort_direction": "desc", "limit": None,
    }),
    ("Count employees by MaritalStatus.", {
        "operation": "group_by", "group_by": ["marital_status"],
        "sort_by": None, "sort_direction": "desc", "limit": None,
    }),
    ("Show employee frequency by EducationField.", {
        "operation": "group_by", "group_by": ["education_field"],
        "sort_by": None, "sort_direction": "desc", "limit": None,
    }),
    ("Which department has the most employees?", {
        "operation": "top_n", "group_by": ["department"],
        "sort_by": "metric_1", "sort_direction": "desc", "limit": 1,
    }),
    ("Which department has the fewest employees?", {
        "operation": "top_n", "group_by": ["department"],
        "sort_by": "metric_1", "sort_direction": "asc", "limit": 1,
    }),
    ("Show the top 5 JobRoles by employee count.", {
        "operation": "top_n", "group_by": ["job_role"],
        "sort_by": "metric_1", "sort_direction": "desc", "limit": 5,
    }),
    ("Show the number of employees in each OverTime category.", {
        "operation": "group_by", "group_by": ["over_time"],
        "sort_by": None, "sort_direction": "desc", "limit": None,
    }),
])
def test_employee_count_questions_repair_to_schema_bound_grouped_count(question, expected):
    class Planner(DynamicModel):
        def with_structured_output(self, _schema):
            class Structured:
                def invoke(inner_self, _messages):
                    if "total number" in question.lower():
                        return {
                            "operation": "group_by", "group_by": ["department"],
                            "metrics": [], "sort_by": "metric_1",
                        }
                    if "highest employee count to lowest" in question.lower():
                        return AnalysisPlan(
                            operation="group_by", group_by=["department"],
                            metrics=[{"function": "count"}], sort_by="employee_count",
                        )
                    if "businesstravel" in question.lower():
                        return AnalysisPlan(
                            operation="group_by", group_by=["business_travel"],
                            metrics=[], sort_by="frequency",
                        )
                    if "JobRole?" in question:
                        return AnalysisPlan(
                            operation="group_by", group_by=[],
                            metrics=[{"function": "count"}],
                        )
                    if "MaritalStatus" in question:
                        return {
                            "operation": "group_by", "group_by": ["marital_status"],
                            "metrics": [{"function": "unsupported_count"}],
                        }
                    if "EducationField" in question:
                        return AnalysisPlan(
                            operation="multi_step",
                            steps=[
                                AnalysisStep(operation="group_by", group_by=["education_field"],
                                             metrics=[{"function": "count"}]),
                                AnalysisStep(operation="aggregate", metrics=[{"function": "count"}]),
                            ],
                        )
                    if "most employees" in question.lower():
                        return AnalysisPlan(
                            operation="group_by", group_by=["department"],
                            metrics=[{"function": "count"}], sort_by="employee_count",
                        )
                    if "fewest employees" in question.lower():
                        return AnalysisPlan(
                            operation="top_n", group_by=["department"],
                            metrics=[{"function": "count"}], sort_by="metric_2",
                        )
                    if "top 5" in question.lower():
                        return AnalysisPlan(
                            operation="group_by", group_by=["job_role"],
                            metrics=[{"function": "count"}], sort_by="frequency",
                        )
                    return AnalysisPlan(
                        operation="group_by", group_by=["nonexistent"],
                        metrics=[{"function": "count"}],
                    )
            return Structured()

    batch_id = str(uuid.uuid4())
    tools = GroupedCountTools()
    result = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=Planner()).ask(
        batch_id, question,
    )

    assert result["analysis_type"] == "dynamic_analysis"
    assert result["error_code"] in {None, ""}
    executed_batch, plan = tools.executed_plans[0]
    assert executed_batch == batch_id == result["batch_id"]
    assert plan["operation"] == expected["operation"]
    assert plan["group_by"] == expected["group_by"]
    assert plan["metrics"] == [
        {"function": "count_distinct", "column": "employee_number", "alias": "employee_count"}
    ]
    assert plan.get("sort_by") == expected["sort_by"]
    assert plan["sort_direction"] == expected["sort_direction"]
    assert plan.get("limit") == expected["limit"]
    assert plan.get("filters", []) == []
    assert plan.get("steps", []) == []
    assert result["supporting_data"]["columns"] == ["group_1", "count_records"]
    assert result["supporting_data"]["rows"] == []


@pytest.mark.parametrize(("question", "expected"), [
    ("Show employee count by department.", {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [{"function": "count_distinct", "column": "employee_number", "alias": "employee_count"}],
        "sort_by": None, "limit": None, "chart_type": "auto",
    }),
    ("Show average monthly income by department.", {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [
            {"function": "count_distinct", "column": "employee_number", "alias": "employee_count"},
            {"function": "avg", "column": "monthly_income"},
        ],
        "sort_by": None, "limit": None, "chart_type": "auto",
    }),
    ("Show total monthly income by job role.", {
        "operation": "group_by", "group_by": ["jobrole"],
        "metrics": [{"function": "sum", "column": "monthly_income"}],
        "sort_by": None, "limit": None, "chart_type": "auto",
    }),
    ("Which department has the highest average monthly income?", {
        "operation": "top_n", "group_by": ["department"],
        "metrics": [{"function": "avg", "column": "monthly_income"}],
        "sort_by": "metric_1", "sort_direction": "desc", "limit": 1, "chart_type": "auto",
    }),
    ("Which job role has the highest attrition rate? Show the total employees, employees who left, and attrition percentage for each job role. Sort by attrition percentage in descending order and display a bar chart.", {
        "operation": "group_by", "group_by": ["jobrole"],
        "metrics": [
            {"function": "count_distinct", "column": "employee_number", "alias": "total_employees"},
            {"function": "count_distinct", "column": "employee_number",
             "condition": {"column": "attrition", "operator": "eq", "value": "Yes"},
             "alias": "employees_left"},
            {"function": "percentage", "numerator": "metric_2", "denominator": "metric_1",
             "alias": "attrition_percentage"},
        ],
        "sort_by": "metric_3", "sort_direction": "desc", "limit": None, "chart_type": "bar",
    }),
    ("Show total employees and employees who left for each department.", {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [
            {"function": "count_distinct", "column": "employee_number", "alias": "total_employees"},
            {"function": "count_distinct", "column": "employee_number",
             "condition": {"column": "attrition", "operator": "eq", "value": "Yes"},
             "alias": "employees_left"},
        ],
        "sort_by": None, "limit": None, "chart_type": "auto",
    }),
    ("Show attrition percentage by department.", {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [
            {"function": "count_distinct", "column": "employee_number", "alias": "total_employees"},
            {"function": "count_distinct", "column": "employee_number",
             "condition": {"column": "attrition", "operator": "eq", "value": "Yes"},
             "alias": "employees_left"},
            {"function": "percentage", "numerator": "metric_2", "denominator": "metric_1",
             "alias": "attrition_percentage"},
        ],
        "sort_by": None, "limit": None, "chart_type": "auto",
    }),
    ("Show the top 5 job roles by average monthly income.", {
        "operation": "top_n", "group_by": ["jobrole"],
        "metrics": [{"function": "avg", "column": "monthly_income"}],
        "sort_by": "metric_1", "sort_direction": "desc", "limit": 5, "chart_type": "auto",
    }),
    ("How many distinct job roles are there?", {
        "operation": "aggregate", "group_by": [],
        "metrics": [{"function": "count_distinct", "column": "jobrole"}],
        "sort_by": None, "limit": None, "chart_type": "auto",
    }),
    ("Compare employee attrition between overtime and non-overtime employees.", {
        "operation": "group_by", "group_by": ["overtime"],
        "metrics": [
            {"function": "count_distinct", "column": "employee_number", "alias": "total_employees"},
            {"function": "count_distinct", "column": "employee_number",
             "condition": {"column": "attrition", "operator": "eq", "value": "Yes"},
             "alias": "employees_left"},
            {"function": "percentage", "numerator": "metric_2", "denominator": "metric_1",
             "alias": "attrition_percentage"},
        ],
        "sort_by": None, "limit": None, "chart_type": "auto",
    }),
    ("Show minimum and maximum monthly income by department.", {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [
            {"function": "min", "column": "monthly_income"},
            {"function": "max", "column": "monthly_income"},
        ],
        "sort_by": None, "limit": None, "chart_type": "auto",
    }),
    ("Show the top 10 employees with the highest monthly income.", {
        "operation": "records", "columns": ["employee_number", "monthly_income"], "group_by": [],
        "metrics": [], "sort_by": "monthly_income", "sort_direction": "desc",
        "limit": 10, "chart_type": "auto",
    }),
])
def test_required_aggregation_questions_are_repaired_and_batch_scoped(question, expected):
    class Planner(DynamicModel):
        def with_structured_output(self, _schema):
            class Structured:
                def invoke(inner_self, _messages):
                    return AnalysisPlan(
                        operation="multi_step",
                        steps=[AnalysisStep(operation="aggregate")],
                    )
            return Structured()

    batch_id = str(uuid.uuid4())
    tools = HRAggregationTools()
    result = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=Planner()).ask(
        batch_id, question,
    )

    assert result["analysis_type"] == "dynamic_analysis"
    assert result["error_code"] in {None, ""}
    executed_batch, plan = tools.executed_plans[0]
    assert executed_batch == batch_id == result["batch_id"]
    for key, value in expected.items():
        assert plan.get(key) == value
    assert plan.get("filters", []) == []


def test_ambiguous_count_is_clarified_without_executing_a_plan():
    tools = HRAggregationTools()
    result = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=DynamicModel()).ask(
        str(uuid.uuid4()), "How many locations?",
    )

    assert result["error_code"] == "CLARIFICATION_REQUIRED"
    assert "records" in result["answer"] and "distinct" in result["answer"]
    assert tools.executed_plans == []


def test_unrecognized_plan_fields_are_repaired_only_from_clear_question_intent():
    class Planner(DynamicModel):
        def with_structured_output(self, _schema):
            class Structured:
                def invoke(inner_self, _messages):
                    return {"operation": "group_by", "unknown_operation": "sum"}
            return Structured()

    tools = HRAggregationTools()
    result = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=Planner()).ask(
        str(uuid.uuid4()), "Show average monthly income by department.",
    )

    assert result["error_code"] in {None, ""}
    assert tools.executed_plans[0][1]["group_by"] == ["department"]
    assert tools.executed_plans[0][1]["metrics"] == [
        {"function": "count_distinct", "column": "employee_number", "alias": "employee_count"},
        {"function": "avg", "column": "monthly_income"},
    ]


def test_missing_attrition_column_is_not_invented_during_plan_repair():
    class NoAttritionTools(HRAggregationTools):
        def get_dataset_context(self, batch_id):
            columns = [item for item in self.schema if item["name"] != "attrition"]
            return {**super(HRAggregationTools, self).get_dataset_context(batch_id), "columns": columns}

    class Planner(DynamicModel):
        def with_structured_output(self, _schema):
            class Structured:
                def invoke(inner_self, _messages):
                    return AnalysisPlan(operation="multi_step", steps=[AnalysisStep(operation="aggregate")])
            return Structured()

    tools = NoAttritionTools()
    result = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=Planner()).ask(
        str(uuid.uuid4()),
        "Which job role has the highest attrition rate? Show the total employees, employees who left, and attrition percentage for each job role.",
    )

    assert result["error_code"] == "ANALYSIS_PLAN_INVALID"
    assert tools.executed_plans == []


def test_attrition_repair_uses_selected_schema_boolean_type():
    context = {"columns": [
        {"name": "attrition", "stored_types": ["BOOLEAN"]},
        {"name": "job_role", "stored_types": ["VARCHAR"]},
        {"name": "employee_number", "stored_types": ["VARCHAR"]},
    ], "outcome_values": {"attrition": {"values": ["TRUE", "FALSE"], "category_count": 2}}}
    plan = AnalystNodes._repairable_structured_plan(
        "Show total employees and employees who left for each job role.", context,
    )

    assert plan["group_by"] == ["job_role"]
    assert plan["metrics"][1]["condition"] == {
        "column": "attrition", "operator": "eq", "value": True,
    }


def test_plan_repair_uses_per_batch_semantics_for_non_hr_revenue_schema():
    context = {"columns": [
        {"name": "sales_territory", "stored_types": ["VARCHAR"]},
        {"name": "net_amount", "stored_types": ["NUMBER"]},
    ], "semantic_mappings": [
        {"column_name": "net_amount", "semantic_name": "Revenue",
         "aliases": ["Sales Amount", "Transaction Value"]},
    ]}
    plan = AnalystNodes._repairable_structured_plan(
        "Show total revenue by sales territory.", context,
    )

    assert plan["operation"] == "group_by"
    assert plan["group_by"] == ["sales_territory"]
    assert plan["metrics"] == [{"function": "sum", "column": "net_amount"}]


def test_experience_metric_resolves_semantically_instead_of_using_age():
    context = {"columns": [
        {"name": "team", "stored_types": ["VARCHAR"]},
        {"name": "age_years", "stored_types": ["NUMBER"]},
        {"name": "years_total", "stored_types": ["NUMBER"]},
    ], "semantic_mappings": [
        {"column_name": "years_total", "semantic_name": "Work Experience",
         "aliases": ["Years of Service", "Experience"]},
    ]}
    plan = AnalystNodes._repairable_structured_plan(
        "Show average experience by team.", context,
    )

    assert plan["metrics"] == [{"function": "avg", "column": "years_total"}]


def test_overall_attrition_rate_uses_conditional_count_and_explicit_row_denominator():
    context = {"columns": [
        {"name": "employee_exit", "stored_types": ["VARCHAR"]},
    ], "semantic_mappings": [
        {"column_name": "employee_exit", "semantic_name": "Attrition Outcome", "aliases": ["Turnover"]},
    ], "outcome_values": {"employee_exit": {"values": ["Yes", "No"], "category_count": 2}}}
    plan = AnalystNodes._repairable_structured_plan("What is the attrition rate?", context)

    assert plan["operation"] == "aggregate"
    assert plan["metrics"][0].get("function") == "count"
    assert plan["metrics"][0].get("alias") == "total_records"
    assert plan["metrics"][1]["condition"]["column"] == "employee_exit"
    assert plan["metrics"][2] == {
        "function": "percentage", "numerator": "metric_2", "denominator": "metric_1",
        "alias": "outcome_rate",
    }


def test_outcome_rate_uses_an_observed_positive_category_not_a_default_yes_label():
    context = {"columns": [
        {"name": "exit_status", "stored_types": ["VARCHAR"]},
    ], "semantic_mappings": [
        {"column_name": "exit_status", "semantic_name": "Employment Outcome", "aliases": ["Turnover"]},
    ], "outcome_values": {"exit_status": {"values": ["Active", "Departed"], "category_count": 2}}}
    plan = AnalystNodes._repairable_structured_plan("What is the attrition rate?", context)

    assert plan["metrics"][1]["condition"] == {
        "column": "exit_status", "operator": "eq", "value": "Departed",
    }


def test_outcome_rate_clarifies_when_observed_categories_do_not_have_clear_polarity():
    context = {"columns": [
        {"name": "employment_outcome", "stored_types": ["VARCHAR"]},
    ], "semantic_mappings": [
        {"column_name": "employment_outcome", "semantic_name": "Employment Outcome", "aliases": ["Attrition"]},
    ], "outcome_values": {"employment_outcome": {"values": ["Group A", "Group B"], "category_count": 2}}}
    plan = AnalystNodes._repairable_structured_plan("What is the attrition rate?", context)

    assert plan["operation"] == "clarify"
    assert "Group A, Group B" in plan["clarification"]


def test_range_band_answer_explains_full_population_and_special_buckets():
    answer = AnalystNodes._dynamic_answer(
        {"operation": "range_bands", "columns": ["age_years"]},
        {"operation": "range_bands", "batch_id": "batch-A", "analyzed_columns": ["age_years"],
         "total_accounted_rows": 10, "rows": [{"band": "Missing values", "record_count": 2}]},
    )

    assert "classified 10 valid records by age_years" in answer
    assert "invalid numeric values" in answer
    assert "outside the configured ranges" in answer


def test_conditional_count_uses_question_value_and_resolved_physical_field():
    context = {"columns": [
        {"name": "exit_flag", "stored_types": ["VARCHAR"]},
    ], "semantic_mappings": [
        {"column_name": "exit_flag", "semantic_name": "Employment Outcome", "aliases": ["Exit Status"]},
    ]}
    plan = AnalystNodes._repairable_structured_plan(
        "Count records where exit status = 'Departed'.", context,
    )

    assert plan["metrics"] == [{
        "function": "count", "condition": {"column": "exit_flag", "operator": "eq", "value": "Departed"},
    }]


def test_salary_comparison_groups_by_the_selected_outcome_column():
    context = {"columns": [
        {"name": "employment_outcome", "stored_types": ["VARCHAR"]},
        {"name": "monthly_compensation", "stored_types": ["NUMBER"]},
    ], "semantic_mappings": [
        {"column_name": "employment_outcome", "semantic_name": "Attrition Outcome", "aliases": ["Turnover"]},
        {"column_name": "monthly_compensation", "semantic_name": "Compensation", "aliases": ["Salary", "Pay"]},
    ], "outcome_values": {"employment_outcome": {"values": ["Active", "Departed"], "category_count": 2}}}
    plan = AnalystNodes._repairable_structured_plan(
        "Compare average salary between employees who stayed and left.", context,
    )

    assert plan["group_by"] == ["employment_outcome"]
    assert plan["metrics"] == [
        {"function": "avg", "column": "monthly_compensation"},
        {"function": "count"},
    ]


def test_yes_answer_to_binary_clarification_keeps_original_question_for_planner():
    class CapturingModel:
        def __init__(self):
            self.payload = None

        def with_structured_output(self, _schema):
            return self

        def invoke(self, messages):
            import json
            self.payload = json.loads(messages[-1].content)
            return AnalysisPlan(operation="row_count")

    model = CapturingModel()
    tools = FakeTools()
    nodes = AnalystNodes(tools, AnalystConfig(provider="none"), model)
    state = {
        "question": "yes", "batch_id": str(uuid.uuid4()),
        "dataset_context": {"columns": [{"name": "sales", "stored_types": ["NUMBER"]}]},
        "previous_analysis_plan": {
            "operation": "clarify", "clarification": "Do you mean to calculate average sales?"
        },
        "pending_question": "Tell me about sales.", "messages": [],
    }

    update = nodes.understand_question(state)

    assert "Tell me about sales." in model.payload["question"]
    assert "User answered: yes" in model.payload["question"]
    assert update["analysis_plan"]["operation"] == "row_count"
    assert update["pending_question"] == ""


def test_yes_answer_does_not_resolve_a_non_binary_choice_clarification():
    class CapturingModel:
        def __init__(self):
            self.payload = None

        def with_structured_output(self, _schema):
            return self

        def invoke(self, messages):
            import json
            self.payload = json.loads(messages[-1].content)
            return AnalysisPlan(operation="unrelated")

    model = CapturingModel()
    nodes = AnalystNodes(FakeTools(), AnalystConfig(provider="none"), model)
    update = nodes.understand_question({
        "question": "yes", "batch_id": str(uuid.uuid4()), "dataset_context": {"columns": []},
        "previous_analysis_plan": {
            "operation": "clarify", "clarification": "Do you mean records or distinct values?"
        }, "pending_question": "How many product categories?", "messages": [],
    })

    assert update["analysis_plan"]["operation"] == "unrelated"
    assert update["pending_question"] == ""
    assert "Original request:" not in model.payload["question"]


@pytest.mark.parametrize("plan", [
    {"operation": "group_by", "group_by": ["department"], "metrics": [],
     "sort_by": "metric_1", "sort_direction": "desc", "limit": 5, "chart_type": "bar"},
    {"operation": "group_by", "group_by": ["department"],
     "metrics": [{"function": "count", "column": None}],
     "sort_by": "metric_1", "sort_direction": "desc", "limit": 5, "chart_type": "bar"},
    {"operation": "group_by", "group_by": ["department"],
     "metrics": [{"function": "avg", "column": "monthly_income"}],
     "sort_by": "avg_monthly_income DESC", "sort_direction": "desc", "limit": 5, "chart_type": "bar"},
    {"operation": "top_n", "group_by": ["department"],
     "metrics": [{"function": "avg", "column": "monthly_income"}],
     "sort_by": "metric_1", "sort_direction": "desc", "limit": 5, "chart_type": "auto",
     "steps": [{"operation": "group_by", "group_by": ["department"]}]},
])
def test_incomplete_salary_ranking_plan_is_repaired_from_explicit_question(plan):
    class Planner(DynamicModel):
        def with_structured_output(self, _schema):
            class Structured:
                def invoke(inner_self, _messages):
                    return AnalysisPlan.model_validate(plan)
            return Structured()

    tools = RankingTools()
    analyst = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=Planner())
    result = analyst.ask(
        "129dedfc-03e7-4790-ac25-435221bc0fe2",
        "Rank the departments by average MonthlyIncome, highest first, top five, and show a bar chart.",
    )

    assert result["error_code"] in {None, ""}
    assert len(tools.executed_plans) == 1
    repaired = tools.executed_plans[0][1]
    assert repaired["operation"] == "top_n"
    assert repaired["group_by"] == ["department"]
    assert repaired["metrics"] == [{"function": "avg", "column": "monthly_income"}]
    assert repaired["sort_by"] == "metric_1"
    assert repaired["sort_direction"] == "desc"
    assert repaired["limit"] == 5
    assert repaired["chart_type"] == "bar"


def test_valid_salary_ranking_plan_passes_plan_validation():
    valid_plan = {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [{"function": "avg", "column": "monthly_income"}],
        "sort_by": "metric_1", "sort_direction": "desc", "limit": 5, "chart_type": "bar",
    }

    class Planner(DynamicModel):
        def with_structured_output(self, _schema):
            class Structured:
                def invoke(inner_self, _messages):
                    return AnalysisPlan.model_validate(valid_plan)
            return Structured()

    tools = RankingTools()
    batch_id = "129dedfc-03e7-4790-ac25-435221bc0fe2"
    result = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=Planner()).ask(
        batch_id,
        "Rank the departments by average MonthlyIncome, highest first, top five, and show a bar chart.",
    )

    assert result["error_code"] in {None, ""}
    assert len(tools.executed_plans) == 1
    executed_batch, executed_plan = tools.executed_plans[0]
    assert executed_batch == batch_id
    assert {key: executed_plan[key] for key in valid_plan} == valid_plan
    assert result["supporting_data"]["chart_type"] == "bar"


def test_department_salary_ranking_uses_average_salary_and_descending_bar_data():
    batch_id = str(uuid.uuid4())

    class SalaryTools(PlannedTools):
        def get_dataset_context(self, selected_batch):
            return {**super().get_dataset_context(selected_batch), "columns": [
                {"name": "department", "stored_types": ["VARCHAR"]},
                {"name": "salary", "stored_types": ["VARCHAR"]},
            ]}

        def execute_analysis_plan(self, selected_batch, plan):
            return {"batch_id": selected_batch, "operation": plan["operation"],
                    "group_by": ["department"], "columns": ["group_1", "avg_salary"],
                    "rows": [{"group_1": "Sales", "avg_salary": 42000.0},
                             {"group_1": "HR", "avg_salary": 39000.0}],
                    "chart_type": plan["chart_type"]}

    ranking_plan = {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [{"function": "avg", "column": "salary"}],
        "sort_by": "metric_1", "sort_direction": "desc", "limit": 20, "chart_type": "bar",
    }

    class Planner(DynamicModel):
        def with_structured_output(self, _schema):
            class Structured:
                def invoke(inner_self, _messages):
                    return AnalysisPlan.model_validate(ranking_plan)
            return Structured()

    result = AnalystAgent(tools=SalaryTools(), config=AnalystConfig(provider="none"), model=Planner()).ask(
        batch_id, "Rank departments by average salary, highest first, and show a bar chart."
    )

    assert result["error_code"] in {None, ""}
    assert result["supporting_data"]["batch_id"] == batch_id
    assert result["supporting_data"]["rows"][0]["avg_salary"] > result["supporting_data"]["rows"][1]["avg_salary"]
    assert result["supporting_data"]["chart_type"] == "bar"
    assert "avg salary=42,000.00" in result["answer"]


def test_average_question_with_missing_metric_is_repaired_from_question_and_schema():
    invalid_plan = {
        "operation": "group_by", "group_by": ["department"], "metrics": [],
        "sort_by": None, "sort_direction": "desc", "limit": 20,
    }

    class Planner(DynamicModel):
        def with_structured_output(self, _schema):
            class Structured:
                def invoke(inner_self, _messages):
                    return AnalysisPlan.model_validate(invalid_plan)
            return Structured()

    tools = RankingTools()
    result = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=Planner()).ask(
        "129dedfc-03e7-4790-ac25-435221bc0fe2",
        "What is the average MonthlyIncome by department?",
    )

    assert result["error_code"] in {None, ""}
    assert len(tools.executed_plans) == 1
    repaired = tools.executed_plans[0][1]
    assert repaired["metrics"] == [{"function": "avg", "column": "monthly_income"}]


def test_explicit_bar_request_normalizes_only_chart_and_duplicate_identical_step():
    qwen_plan = {
        "operation": "top_n", "group_by": ["department"],
        "metrics": [{"function": "avg", "column": "monthly_income"}],
        "sort_by": "metric_1", "sort_direction": "desc", "limit": 5,
        "chart_type": "auto",
        "steps": [{
            "operation": "group_by", "group_by": ["department"],
            "metrics": [{"function": "avg", "column": "monthly_income"}],
            "filters": [], "sort_by": "metric_1", "sort_direction": "desc", "limit": 5,
        }],
    }

    class Planner(DynamicModel):
        def with_structured_output(self, _schema):
            class Structured:
                def invoke(inner_self, _messages):
                    return AnalysisPlan.model_validate(qwen_plan)
            return Structured()

    tools = RankingTools()
    batch_id = "129dedfc-03e7-4790-ac25-435221bc0fe2"
    result = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=Planner()).ask(
        batch_id,
        "Rank the departments by average MonthlyIncome, highest first, top five, and show a bar chart.",
    )

    assert result["error_code"] in {None, ""}
    assert len(tools.executed_plans) == 1
    executed_batch, executed_plan = tools.executed_plans[0]
    assert executed_batch == batch_id
    assert executed_plan["metrics"] == [{"function": "avg", "column": "monthly_income"}]
    assert executed_plan["sort_by"] == "metric_1"
    assert executed_plan["sort_direction"] == "desc"
    assert executed_plan["chart_type"] == "bar"
    assert executed_plan["steps"] == []
    assert result["supporting_data"]["chart_type"] == "bar"


@pytest.mark.parametrize("model", [None, FailingPlanner()])
def test_advanced_salary_ranking_fails_closed_when_dynamic_planner_unavailable(model):
    tools = MisroutingTools()
    analyst = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=model)

    result = analyst.ask(
        str(uuid.uuid4()),
        "Rank the departments by average MonthlyIncome, highest first, top five, and show a bar chart.",
    )

    assert result["error_code"] == "DYNAMIC_ANALYSIS_UNAVAILABLE"
    assert result["supporting_data"] is None
    assert "Dynamic analysis is currently unavailable" in result["answer"]
    assert tools.department_summary_called is False


def test_no_upload_is_a_clear_error_without_database_access():
    result = agent().ask(None, "Summarize this dataset")
    assert result["error_code"] == "NO_DATASET_SELECTED"
    assert "upload a file" in result["answer"].lower()


def test_unsupported_question_is_not_sent_to_a_tool():
    result = agent().ask(str(uuid.uuid4()), "Write a poem about mountains")
    assert result["error_code"] == "UNSUPPORTED_QUESTION"
    assert result["supporting_data"] is None


def test_pipeline_pending_and_snowflake_failure_are_safely_reported():
    pending = agent(PendingTools()).ask(str(uuid.uuid4()), "How many rows?")
    failed = agent(BrokenTools()).ask(str(uuid.uuid4()), "How many rows?")
    assert pending["error_code"] == "PIPELINE_NOT_COMPLETE"
    assert failed["error_code"] == "SNOWFLAKE_UNAVAILABLE"
    assert "internal connector detail" not in failed["answer"]


def test_ambiguous_location_and_manager_id_counts_ask_what_should_be_counted():
    context = {"columns": [{"name": "location"}, {"name": "manager_id"}]}
    assert AnalystNodes._ambiguous_count_clarification(
        "How many total number of location?", context
    ) == "Do you mean the number of records with a location, or the number of distinct location values?"
    assert AnalystNodes._ambiguous_count_clarification("How many manager IDs?", context)
    assert AnalystNodes._ambiguous_count_clarification("How many different locations?", context) is None
    assert AnalystNodes._ambiguous_count_clarification("How many populated manager IDs?", context) is None


def test_explicit_employee_id_date_lookup_builds_projection_without_aggregation():
    context = {"columns": [
        {"name": "employee_id"}, {"name": "date_of_birth"}, {"name": "first_name"},
        {"name": "last_name"}, {"name": "department"}, {"name": "salary"},
    ]}
    plan = AnalystNodes._explicit_record_lookup(
        "Show date_of_birth for employee whose employee ID is 2007.", context
    )
    assert plan["operation"] == "records"
    assert plan["columns"] == ["employee_id", "date_of_birth"]
    assert plan["filters"] == [{"column": "employee_id", "operator": "eq", "value": "2007"}]


def test_repair_plan_uses_semantic_salary_column_for_department_average():
    context = {"columns": [
        {"name": "division_name", "stored_types": ["VARCHAR"]},
        {"name": "base_pay", "stored_types": ["NUMBER"]},
    ], "semantic_mappings": [
        {"column_name": "division_name", "semantic_name": "department", "aliases": ["department", "team"]},
        {"column_name": "base_pay", "semantic_name": "salary", "aliases": ["salary", "compensation"]},
    ]}
    plan = AnalystNodes._repairable_structured_plan("Show average salary for every department", context)
    assert plan["operation"] == "group_by"
    assert plan["group_by"] == ["division_name"]
    assert plan["metrics"] == [
        {"function": "count", "alias": "employee_count"},
        {"function": "avg", "column": "base_pay"},
    ]


@pytest.mark.parametrize(
    ("question", "context", "expected_operation", "expected_groups", "expected_metrics"),
    [
        (
            "Show average salary for every department.",
            {"dataset_type": "employee", "columns": [
                {"name": "worker_ref", "stored_types": ["VARCHAR"]},
                {"name": "department_name", "stored_types": ["VARCHAR"]},
                {"name": "base_pay", "stored_types": ["NUMBER"]},
            ], "semantic_mappings": [
                {"column_name": "department_name", "semantic_name": "department", "aliases": ["team"]},
                {"column_name": "base_pay", "semantic_name": "salary", "aliases": ["compensation"]},
            ]},
            "group_by", ["department_name"], [
                {"function": "count", "alias": "employee_count"},
                {"function": "avg", "column": "base_pay"},
            ],
        ),
        (
            "What is average net sales by region?",
            {"dataset_type": "orders", "columns": [
                {"name": "order_key", "stored_types": ["VARCHAR"]},
                {"name": "region_name", "stored_types": ["VARCHAR"]},
                {"name": "net_sales", "stored_types": ["NUMBER"]},
            ]},
            "group_by", ["region_name"], [{"function": "avg", "column": "net_sales"}],
        ),
        (
            "Show the average exam score for each course.",
            {"dataset_type": "student", "columns": [
                {"name": "student_key", "stored_types": ["VARCHAR"]},
                {"name": "course_name", "stored_types": ["VARCHAR"]},
                {"name": "exam_score", "stored_types": ["FLOAT"]},
            ]},
            "group_by", ["course_name"], [{"function": "avg", "column": "exam_score"}],
        ),
    ],
)
def test_general_schema_planner_uses_only_selected_schema_and_batch_mappings(
    question, context, expected_operation, expected_groups, expected_metrics,
):
    plan = AnalystNodes._general_schema_plan(question, context)
    assert plan is not None
    assert plan["operation"] == expected_operation
    assert plan["group_by"] == expected_groups
    assert plan["metrics"] == expected_metrics


def test_general_schema_planner_compiles_two_parameterizable_record_filters():
    context = {"dataset_type": "orders", "columns": [
        {"name": "order_key", "stored_types": ["VARCHAR"]},
        {"name": "region_name", "stored_types": ["VARCHAR"]},
        {"name": "net_sales", "stored_types": ["NUMBER"]},
    ]}
    plan = AnalystNodes._general_schema_plan(
        "Show orders where net sales greater than 100 and region name is west", context,
    )
    assert plan["operation"] == "records"
    assert plan["filters"] == [
        {"column": "region_name", "operator": "eq", "value": "west"},
        {"column": "net_sales", "operator": "gt", "value": "100"},
    ]
    assert plan["columns"] == ["order_key", "region_name", "net_sales"]


def test_general_schema_planner_does_not_turn_source_count_into_numeric_sum():
    context = {"dataset_type": "orders", "columns": [
        {"name": "net_sales", "stored_types": ["NUMBER"]},
        {"name": "region_name", "stored_types": ["VARCHAR"]},
    ]}
    plan = AnalystNodes._general_schema_plan("How many total source records are present?", context)
    assert plan["operation"] == "aggregate"
    assert plan["metrics"] == [{"function": "count"}]


def test_general_schema_planner_ranks_metric_by_group_without_guessing_another_metric():
    context = {"dataset_type": "orders", "columns": [
        {"name": "region_name", "stored_types": ["VARCHAR"]},
        {"name": "net_sales", "stored_types": ["NUMBER"]},
        {"name": "order_count", "stored_types": ["NUMBER"]},
    ]}
    plan = AnalystNodes._general_schema_plan("Show top 5 highest net sales by region", context)
    assert plan["operation"] == "top_n"
    assert plan["group_by"] == ["region_name"]
    assert plan["metrics"] == [{"function": "max", "column": "net_sales"}]
    assert plan["sort_by"] == "metric_1"
    assert plan["sort_direction"] == "desc"
    assert plan["limit"] == 5


def test_general_schema_planner_understands_which_dimension_ranking_word_order():
    context = {"dataset_type": "orders", "columns": [
        {"name": "region_name", "stored_types": ["VARCHAR"]},
        {"name": "net_sales", "stored_types": ["NUMBER"]},
    ]}
    plan = AnalystNodes._general_schema_plan("Which region has the highest net sales?", context)
    assert plan["operation"] == "top_n"
    assert plan["group_by"] == ["region_name"]
    assert plan["metrics"] == [{"function": "max", "column": "net_sales"}]
    assert plan["limit"] == 1


def test_general_schema_planner_returns_top_entity_rows_sorted_by_discovered_metric():
    context = {"dataset_type": "orders", "columns": [
        {"name": "order_key", "stored_types": ["VARCHAR"]},
        {"name": "region_name", "stored_types": ["VARCHAR"]},
        {"name": "net_sales", "stored_types": ["NUMBER"]},
    ]}
    plan = AnalystNodes._general_schema_plan("Show the top 10 orders by net sales", context)
    assert plan["operation"] == "records"
    assert plan["columns"] == ["order_key", "region_name", "net_sales"]
    assert plan["sort_by"] == "net_sales"
    assert plan["sort_direction"] == "desc"
    assert plan["limit"] == 10


def test_general_schema_planner_rejects_ambiguous_group_names():
    context = {"columns": [
        {"name": "region_name", "stored_types": ["VARCHAR"]},
        {"name": "region_code", "stored_types": ["VARCHAR"]},
        {"name": "net_sales", "stored_types": ["NUMBER"]},
    ]}
    assert AnalystNodes._general_schema_plan("Average net sales by region", context) is None


def test_salary_alias_is_not_guessed_when_selected_schema_only_has_sales():
    context = {"columns": [
        {"name": "region_name", "stored_types": ["VARCHAR"]},
        {"name": "net_sales", "stored_types": ["NUMBER"]},
    ]}
    question = "What is average salary by region?"
    assert AnalystNodes._general_schema_plan(question, context) is None
    assert AnalystNodes._repairable_structured_plan(question, context) is None


def test_general_schema_plan_is_used_at_graph_planning_boundary_without_model():
    context = {"batch_id": "batch-A", "dataset_type": "orders", "columns": [
        {"name": "region_name", "stored_types": ["VARCHAR"]},
        {"name": "net_sales", "stored_types": ["NUMBER"]},
    ]}
    nodes = AnalystNodes(tools=object(), config=AnalystConfig(provider="none"), model=None)
    result = nodes.understand_question({
        "question": "What is average net sales by region?", "batch_id": "batch-A",
        "dataset_context": context, "messages": [],
    })
    assert result["model_status"] == "deterministic_schema_plan"
    assert result["analysis_plan"]["group_by"] == ["region_name"]
    assert result["analysis_plan"]["metrics"] == [{"function": "avg", "column": "net_sales"}]


def test_batch_schema_plan_repairs_wrong_structured_plan_without_running_wrong_metric():
    class WrongPlanner:
        def with_structured_output(self, _schema):
            class Structured:
                def invoke(self, _messages):
                    return AnalysisPlan(operation="aggregate", metrics=[
                        {"function": "sum", "column": "net_sales"},
                    ])
            return Structured()

    context = {"batch_id": "batch-orders", "dataset_type": "orders", "columns": [
        {"name": "region_name", "stored_types": ["VARCHAR"]},
        {"name": "net_sales", "stored_types": ["NUMBER"]},
    ]}
    nodes = AnalystNodes(tools=object(), config=AnalystConfig(provider="none"), model=WrongPlanner())
    result = nodes.understand_question({
        "question": "What is average net sales by region?", "batch_id": "batch-orders",
        "dataset_context": context, "messages": [],
    })
    assert result["analysis_plan"]["operation"] == "group_by"
    assert result["analysis_plan"]["group_by"] == ["region_name"]
    assert result["analysis_plan"]["metrics"] == [{"function": "avg", "column": "net_sales"}]


def test_explicit_employee_projection_can_include_requested_identifier_and_all_fields():
    context = {"columns": [{"name": "employee_id"}, {"name": "department"}, {"name": "salary"}]}
    selected = AnalystNodes._explicit_record_lookup(
        "Display employee_id, department and salary for employee 2007.", context
    )
    all_fields = AnalystNodes._explicit_record_lookup("Show all available details for employee ID 2007", context)
    employee_details = AnalystNodes._explicit_record_lookup(
        "Show the employee details for employee ID 2014.", context,
    )
    assert selected["columns"] == ["employee_id", "department", "salary"]
    assert all_fields["columns"] == ["employee_id", "department", "salary"]
    assert employee_details["columns"] == ["employee_id", "department", "salary"]


def test_unavailable_planner_uses_schema_validated_average_by_department_plan():
    batch_id = str(uuid.uuid4())

    class SalaryTools(PlannedTools):
        executed = []

        def get_dataset_context(self, selected_batch):
            return {"batch_id": selected_batch, "dataset_type": "employee", "status": "SUCCEEDED",
                    "columns": [{"name": "department", "stored_types": ["VARCHAR"]},
                                {"name": "salary", "stored_types": ["NUMBER"]}],
                    "semantic_mappings": []}

        def execute_analysis_plan(self, selected_batch, plan):
            self.executed.append((selected_batch, plan))
            return {"batch_id": selected_batch, "operation": plan["operation"],
                    "group_by": plan["group_by"], "columns": ["group_1", "avg_salary"],
                    "rows": [{"group_1": "IT", "avg_salary": 60000}], "chart_type": "bar"}

    tools = SalaryTools()
    result = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=None).ask(
        batch_id, "What is the average salary for each department?",
    )
    selected_batch, plan = tools.executed[0]
    assert selected_batch == batch_id
    assert plan["operation"] == "group_by"
    assert plan["group_by"] == ["department"]
    assert plan["metrics"] == [
        {"function": "avg", "column": "salary", "alias": "avg_salary"},
    ]
    assert result["error_code"] in {None, ""}
    assert result["supporting_data"]["batch_id"] == batch_id
    assert result["model_status"] == "deterministic_schema_plan"


def test_natural_location_filter_uses_discovered_column_and_returns_row_plan():
    context = {"columns": [
        {"name": "employee_id", "stored_types": ["VARCHAR"]},
        {"name": "first_name", "stored_types": ["VARCHAR"]},
        {"name": "work_site", "stored_types": ["VARCHAR"]},
    ], "semantic_mappings": [
        {"column_name": "work_site", "semantic_name": "Work Site", "aliases": ["Location", "Office"]},
    ]}
    plan = AnalystNodes._deterministic_record_filter_plan(
        "Display employees who work in Chennai.", context,
    )
    assert plan["operation"] == "records"
    assert plan["columns"] == ["employee_id", "first_name", "work_site"]
    assert plan["filters"] == [{"column": "work_site", "operator": "eq", "value": "Chennai"}]
    assert plan.get("limit") is None


def test_unavailable_planner_runs_safe_employee_record_lookup():
    batch_id = str(uuid.uuid4())

    class RecordTools(PlannedTools):
        executed = []

        def get_dataset_context(self, selected_batch):
            return {"batch_id": selected_batch, "dataset_type": "employee", "status": "SUCCEEDED",
                    "columns": [{"name": "employee_id", "stored_types": ["VARCHAR"]},
                                {"name": "department", "stored_types": ["VARCHAR"]},
                                {"name": "salary", "stored_types": ["NUMBER"]}],
                    "semantic_mappings": []}

        def execute_analysis_plan(self, selected_batch, plan):
            self.executed.append((selected_batch, plan))
            return {"batch_id": selected_batch, "operation": "records", "columns": plan["columns"],
                    "rows": [], "source": "Silver", "chart_type": None}

        def get_employee_records_by_id(self, selected_batch, value):
            self.executed.append((selected_batch, {"operation": "employee_lookup", "value": value}))
            return {"batch_id": selected_batch, "identifier_column": "employee_id", "identifier_value": value,
                    "columns": ["employee_id", "department", "salary"], "rows": [], "source": "Bronze"}

    tools = RecordTools()
    result = AnalystAgent(tools=tools, config=AnalystConfig(provider="none"), model=None).ask(
        batch_id, "Show the employee details for employee ID 2014.",
    )
    selected_batch, plan = tools.executed[0]
    assert selected_batch == batch_id
    assert plan == {"operation": "employee_lookup", "value": "2014"}
    assert result["error_code"] in {None, ""}


def test_metric_function_is_required_in_structured_plan():
    with pytest.raises(Exception):
        PlanMetric.model_validate({"column": "salary"})


def test_question_intent_validation_rejects_wrong_aggregations_and_accepts_supported_plans():
    context = {"columns": [
        {"name": "department"}, {"name": "salary"}, {"name": "location"},
        {"name": "manager_id"}, {"name": "hire_date"},
    ]}
    wrong_average = {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [{"function": "count", "column": None}],
    }
    assert "AVG" in AnalystNodes._analysis_intent_error(
        "Show average salary by department", wrong_average, context
    )

    valid_distinct = {
        "operation": "aggregate", "metrics": [{"function": "count_distinct", "column": "location"}],
    }
    assert AnalystNodes._analysis_intent_error(
        "How many different locations are there?", valid_distinct, context
    ) is None
    wrong_distinct = {"operation": "aggregate", "metrics": [{"function": "count", "column": "location"}]}
    assert "distinct-value count" in AnalystNodes._analysis_intent_error(
        "How many different locations are there?", wrong_distinct, context
    )

    valid_frequency = {
        "operation": "top_n", "group_by": ["hire_date"],
        "metrics": [{"function": "count", "column": None}],
        "sort_by": "metric_1", "sort_direction": "desc", "limit": 1,
    }
    assert AnalystNodes._analysis_intent_error(
        "Show the most common hire date", valid_frequency, context
    ) is None
    frequency_question = "Show the top 1 most common hire_date and its employee count."
    repaired_frequency = AnalystNodes._repairable_structured_plan(frequency_question, context)
    assert repaired_frequency["operation"] == "top_n"
    assert repaired_frequency["group_by"] == ["hire_date"]
    assert repaired_frequency["metrics"] == [{"function": "count"}]
    assert repaired_frequency["sort_by"] == "metric_1"
    assert repaired_frequency["sort_direction"] == "desc"
    assert repaired_frequency["limit"] == 1
    assert AnalystNodes._ranking_plan_error(frequency_question, repaired_frequency, context) is None
    assert AnalystNodes._analysis_intent_error(frequency_question, repaired_frequency, context) is None

    manager_frequency_question = "Show manager_id and its employee count, sorted by count descending."
    repaired_manager_frequency = AnalystNodes._repairable_structured_plan(
        manager_frequency_question, context,
    )
    assert repaired_manager_frequency["operation"] == "group_by"
    assert repaired_manager_frequency["group_by"] == ["manager_id"]
    assert repaired_manager_frequency["metrics"] == [{"function": "count"}]
    assert repaired_manager_frequency["sort_by"] == "metric_1"
    assert repaired_manager_frequency["sort_direction"] == "desc"
    assert repaired_manager_frequency.get("limit") is None
    assert AnalystNodes._ranking_plan_error(
        manager_frequency_question, repaired_manager_frequency, context,
    ) is None
    assert AnalystNodes._analysis_intent_error(
        manager_frequency_question, repaired_manager_frequency, context,
    ) is None

    nullable_identifier_count = {
        **repaired_frequency,
        "metrics": [{"function": "count", "column": "employee_id"}],
    }
    assert "count records" in AnalystNodes._analysis_intent_error(
        frequency_question, nullable_identifier_count, context,
    )

    populated_manager = AnalystNodes._repairable_structured_plan(
        "How many populated manager_id values are there?", context,
    )
    assert populated_manager["metrics"] == [{"function": "count", "column": "manager_id"}]
    assert AnalystNodes._ranking_plan_error("How many employees?", {"operation": "row_count"}, context) is None


def test_single_grouped_analysis_wrapper_is_normalized_but_distinct_requests_stay_multi_step():
    step = {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [{"function": "avg", "column": "salary"}],
        "filters": [], "sort_by": None, "sort_direction": "desc", "limit": 20,
    }
    wrapped = AnalystNodes._normalize_ranking_plan(
        "Show average salary by department.",
        {"operation": "multi_step", "steps": [step], "chart_type": "auto"},
    )
    assert wrapped["operation"] == "group_by"
    assert wrapped["metrics"] == step["metrics"]
    assert wrapped["steps"] == []

    parent_values_preserved = AnalystNodes._normalize_ranking_plan(
        "Show average salary by department.",
        {"operation": "multi_step", "group_by": ["department"],
         "metrics": [{"function": "avg", "column": "salary"}],
         "steps": [AnalysisStep(operation="aggregate").model_dump()]},
    )
    assert parent_values_preserved["operation"] == "aggregate"
    assert parent_values_preserved["group_by"] == ["department"]
    assert parent_values_preserved["metrics"] == [{"function": "avg", "column": "salary"}]

    ranking_step = {**step, "sort_by": "metric_1", "limit": 5}
    presentation = AnalystNodes._normalize_ranking_plan(
        "Rank departments by average salary, top five, and show a bar chart.",
        {"operation": "top_n", "group_by": ["department"], "metrics": step["metrics"],
         "sort_by": "metric_1", "sort_direction": "desc", "limit": 5,
         "steps": [ranking_step], "chart_type": "auto"},
    )
    assert presentation["steps"] == []
    assert presentation["chart_type"] == "bar"

    distinct = AnalystNodes._normalize_ranking_plan(
        "Compare average salary by department and total salary by department.",
        {"operation": "multi_step", "steps": [step]},
    )
    assert distinct["operation"] == "multi_step"
    assert distinct["steps"] == [step]


@pytest.mark.parametrize("question,function", [
    ("What is the average salary?", "avg"),
    ("What is the total salary expenditure?", "sum"),
])
def test_scalar_metric_does_not_inherit_legacy_measure_group(question, function):
    metric = {"function": function, "column": "salary"}
    legacy = {"operation": "group_by", "group_by": ["salary"], "metrics": [metric]}
    general = {"operation": "aggregate", "group_by": [], "metrics": [metric]}
    assert AnalystNodes._select_schema_fallback(question, legacy, general) == general


@pytest.mark.parametrize("question,operation,functions", [
    ("Which department contributes the highest salary expenditure?", "top_n", ["sum"]),
    ("Compare headcount and salary expenditure by department.", "group_by", ["count_distinct", "sum"]),
    ("What is the average number of working days attended?", "aggregate", ["avg"]),
])
def test_explicit_schema_plans_preserve_requested_calculation(question, operation, functions):
    context = {"columns": [
        {"name": "employee_id", "stored_types": ["VARCHAR"]},
        {"name": "department", "stored_types": ["VARCHAR"]},
        {"name": "salary", "stored_types": ["INTEGER"]},
        {"name": "attendance_days", "stored_types": ["INTEGER"]},
        {"name": "working_days", "stored_types": ["INTEGER"]},
    ]}
    plan = AnalystNodes._simple_schema_plan(question, context)
    assert plan["operation"] == operation
    assert [metric["function"] for metric in plan["metrics"]] == functions
    assert AnalystNodes._ranking_plan_error(question, plan, context) is None
    assert AnalystNodes._analysis_intent_error(question, plan, context) is None
