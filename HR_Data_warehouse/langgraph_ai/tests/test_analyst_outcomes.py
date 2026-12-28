from types import SimpleNamespace
from uuid import uuid4

import pytest

from langgraph_ai.agent import AnalystAgent
from langgraph_ai.config import AnalystConfig
from langgraph_ai.conversation import ConversationRegistry
from langgraph_ai.tools import FACT, SnowflakeAnalystTools


@pytest.mark.parametrize("result,expected", [
    ({"intent": "dynamic_analysis", "error_code": "ANALYSIS_FAILED"}, "FAILED"),
    ({"intent": "dynamic_analysis", "supporting_data": {"batch_id": "other"}}, "FAILED"),
    ({"intent": "dynamic_analysis", "model_status": "deterministic_schema_fallback"}, "INCOMPLETE"),
    ({"intent": "dynamic_analysis", "supporting_data": None}, "SUCCESS"),
])
def test_trace_outcome_matches_analysis_result(monkeypatch, result, expected):
    class Trace:
        enabled = False

        def __init__(self, *args, **kwargs):
            pass

        def finish(self, *, status, **kwargs):
            return {"execution_status": status.upper()}

        def stage_completed(self, *args, **kwargs):
            pass

    monkeypatch.setattr("langgraph_ai.agent.SafeGraphTrace", Trace)
    agent = AnalystAgent.__new__(AnalystAgent)
    agent.config = AnalystConfig()
    agent.registry = ConversationRegistry()
    agent.tools = SimpleNamespace()
    agent.model = None
    agent.graph = SimpleNamespace(invoke=lambda *args, **kwargs: result)
    assert agent.ask(str(uuid4()), "Synthetic analysis")['execution_status'] == expected


def test_grouped_analysis_uses_gold_and_retains_unknown_groups(monkeypatch):
    batch = str(uuid4())
    tools = SnowflakeAnalystTools(config=AnalystConfig())
    monkeypatch.setattr(tools, "get_simple_dataset_context", lambda _: {
        "batch_id": batch, "columns": [{"name": "team", "stored_types": ["VARCHAR"]}],
    })
    calls = []
    def query(sql, params=()):
        calls.append((sql, params))
        return [("Unknown", 2), ("Sales", 1)]
    monkeypatch.setattr(tools, "_rows", query)
    result = tools.execute_analysis_plan(batch, {
        "operation": "group_by", "group_by": ["team"], "metrics": [{"function": "count"}],
    })
    assert result["source"] == FACT
    assert result["rows"] == [{"group_1": "Unknown", "count_records": 2},
                              {"group_1": "Sales", "count_records": 1}]
    assert FACT in calls[0][0] and batch in calls[0][1]
