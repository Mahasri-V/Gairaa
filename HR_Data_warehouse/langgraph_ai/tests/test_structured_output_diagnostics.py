import json
from contextlib import contextmanager
import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from langgraph_ai.nodes import (
    AnalysisPlan,
    PlannerAnalysisPlan,
    _invoke_planner_with_local_diagnostics,
    _structured_output_diagnostic_summary,
)


FIELDS = ("having", "group_by", "date_granularity", "bands", "columns", "steps")


def _raw_message(arguments):
    return AIMessage(
        content="",
        additional_kwargs={"tool_calls": [{
            "type": "function",
            "function": {"name": "AnalysisPlan", "arguments": json.dumps(arguments)},
        }]},
    )


def test_omitted_fields_are_distinguished_from_null_and_parse_to_defaults(caplog):
    omitted = {"operation": "summary"}
    parsed = AnalysisPlan.model_validate(omitted)
    summary = _structured_output_diagnostic_summary({
        "raw": _raw_message(omitted), "parsed": parsed, "parsing_error": None,
    })

    for field in FIELDS:
        assert summary["raw_tool_arguments"][0][field] == {
            "present": False, "type": "missing", "is_null": False,
        }
        assert summary["parsed_fields"][field]["present"] is True
        assert summary["parsed_fields"][field]["is_null"] is False
    assert parsed.group_by == []
    assert parsed.date_granularity == "month"


def test_planner_wire_schema_requires_all_six_non_nullable_fields():
    from langchain_core.utils.function_calling import convert_to_openai_tool

    tool = convert_to_openai_tool(PlannerAnalysisPlan)
    parameters = tool["function"]["parameters"]
    assert set(FIELDS).issubset(set(parameters["required"]))
    for field in FIELDS:
        assert parameters["properties"][field]["type"] in {"array", "string"}

    omitted = {"operation": "summary"}
    with pytest.raises(ValidationError):
        PlannerAnalysisPlan.model_validate(omitted)
    for field in FIELDS:
        with pytest.raises(ValidationError):
            PlannerAnalysisPlan.model_validate({**omitted, **{name: [] for name in FIELDS if name != "date_granularity"},
                                                "date_granularity": "month", field: None})


@pytest.mark.parametrize("field", FIELDS)
def test_explicit_null_is_visible_in_raw_summary_and_rejected_by_pydantic(field):
    raw_arguments = {"operation": "summary", field: None}
    try:
        AnalysisPlan.model_validate(raw_arguments)
    except ValidationError as exc:
        parsing_error = exc
    else:
        pytest.fail("explicit null unexpectedly passed AnalysisPlan validation")

    summary = _structured_output_diagnostic_summary({
        "raw": _raw_message(raw_arguments), "parsed": None,
        "parsing_error": parsing_error,
    })
    field_summary = summary["raw_tool_arguments"][0][field]
    assert field_summary == {"present": True, "type": "null", "is_null": True}
    assert summary["parsed_fields"][field]["present"] is False
    assert summary["parsing_error_type"] == "ValidationError"


def test_local_diagnostic_uses_raw_mode_empty_callbacks_and_logs_only_shape(monkeypatch):
    tracing_disabled = []

    @contextmanager
    def local_only_tracing_context(*, enabled):
        tracing_disabled.append(enabled is False)
        yield

    monkeypatch.setattr("langsmith.tracing_context", local_only_tracing_context)

    class FakeStructured:
        def invoke(self, _messages, *, config):
            assert config == {"callbacks": []}
            return {
                "raw": _raw_message({"operation": "summary", "group_by": None,
                                     "question_secret": "synthetic-private-value"}),
                "parsed": None,
                "parsing_error": ValueError("private parser detail"),
            }

    class FakeModel:
        def with_structured_output(self, schema, *, include_raw):
            assert schema is PlannerAnalysisPlan
            assert include_raw is True
            return FakeStructured()

    logged_messages = []
    monkeypatch.setattr("langgraph_ai.nodes.logger.warning", lambda *args: logged_messages.append(args))
    with pytest.raises(ValueError, match="Structured planner output failed validation"):
        _invoke_planner_with_local_diagnostics(FakeModel(), [])

    logged = " ".join(str(part) for item in logged_messages for part in item)
    assert tracing_disabled == [True]
    assert "group_by" in logged
    assert '"type": "null"' in logged
    assert "synthetic-private-value" not in logged
    assert "private parser detail" not in logged
