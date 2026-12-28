"""LangGraph nodes for intent, batch context, tool selection, analysis, and response."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from functools import wraps
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.messages import RemoveMessage
from pydantic import BaseModel, ConfigDict, Field

from .config import classify_llm_error, llm_error_status
from .intent import INTENTS, classify_question
from .prompts import DETERMINISTIC_NOTICE, PLANNER_PROMPT
from .snowflake_client import SQLValidationError
from .state import AnalystState
from .observability import trace_stage
from .diagnostics import current_diagnostic_context, diagnostic_context, sanitize_error_message
from .tools import (
    AnalystDataError, ColumnUnavailable, NoDatasetSelected, PipelineNotComplete,
    SnowflakeAnalystTools, UnsupportedAnalysis, resolve_positive_outcome,
)

logger = logging.getLogger(__name__)

_STRUCTURED_DIAGNOSTIC_FIELDS = (
    "having", "group_by", "date_granularity", "bands", "columns", "steps",
)


def _json_value_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, (int, float)):
        return "number"
    return "unknown"


def _field_shape(value: Any) -> dict[str, Any]:
    """Return type/presence only; never include a field's value."""
    if not isinstance(value, dict):
        return {name: {"present": False, "type": "unavailable", "is_null": False}
                for name in _STRUCTURED_DIAGNOSTIC_FIELDS}
    return {
        name: {
            "present": name in value,
            "type": _json_value_type(value[name]) if name in value else "missing",
            "is_null": name in value and value[name] is None,
        }
        for name in _STRUCTURED_DIAGNOSTIC_FIELDS
    }


def _raw_tool_argument_shapes(raw_message: Any) -> list[dict[str, Any]]:
    """Summarize the provider payload preserved on an AIMessage, without retaining it."""
    additional = getattr(raw_message, "additional_kwargs", None)
    calls = additional.get("tool_calls", []) if isinstance(additional, dict) else []
    shapes: list[dict[str, Any]] = []
    if not isinstance(calls, list):
        return shapes
    for call in calls:
        function = call.get("function", {}) if isinstance(call, dict) else {}
        arguments = function.get("arguments") if isinstance(function, dict) else None
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except (TypeError, ValueError):
                shapes.append({"arguments": "unparseable_json"})
                continue
        shapes.append(_field_shape(arguments))
    return shapes


def _structured_output_diagnostic_summary(result: Any) -> dict[str, Any]:
    """Allowlisted shape summary for include_raw results; contains no field values."""
    if not isinstance(result, dict):
        return {"result_shape": "unexpected", "raw_tool_arguments": [],
                "converted_tool_arguments": [], "parsed_fields": _field_shape(None),
                "parsing_error_type": None}
    raw = result.get("raw")
    converted_calls = getattr(raw, "tool_calls", [])
    converted = [
        _field_shape(call.get("args")) for call in converted_calls
        if isinstance(call, dict)
    ] if isinstance(converted_calls, list) else []
    parsed = result.get("parsed")
    if isinstance(parsed, BaseModel):
        parsed = parsed.model_dump(mode="python")
    return {
        "result_shape": "include_raw",
        "raw_tool_arguments": _raw_tool_argument_shapes(raw),
        "converted_tool_arguments": converted,
        "parsed_fields": _field_shape(parsed),
        "parsing_error_type": type(result["parsing_error"]).__name__
        if result.get("parsing_error") is not None else None,
    }


def _invoke_planner_with_local_diagnostics(planner: Any, messages: list[Any]) -> Any:
    """Opt-in local-only raw capture; bypasses the LangSmith stage wrapper."""
    started = time.perf_counter()
    try:
        diagnostic_planner = planner.with_structured_output(PlannerAnalysisPlan, include_raw=True)
        # This invocation bypasses _invoke_timed/trace_stage and explicitly
        # disables LangChain/LangSmith context tracing, including inherited runs.
        # If LangSmith is unavailable, fail closed instead of making a raw call.
        from langsmith import tracing_context

        with tracing_context(enabled=False):
            result = diagnostic_planner.invoke(messages, config={"callbacks": []})
        summary = _structured_output_diagnostic_summary(result)
        logger.warning("local_structured_output_diagnostic %s", json.dumps(summary, sort_keys=True))
        error = result.get("parsing_error") if isinstance(result, dict) else None
        if error is not None:
            # Do not propagate parser text: some SDK errors include the rejected
            # argument payload. The shape summary above is the complete diagnostic.
            raise ValueError("Structured planner output failed validation.") from None
        if not isinstance(result, dict) or result.get("parsed") is None:
            raise ValueError("Structured planner returned no parsed plan.")
        return result["parsed"]
    finally:
        logger.info("analyst_llm_stage stage=planner_local_diagnostic duration_ms=%d",
                    round((time.perf_counter() - started) * 1000))


def _redact_planner_question(question: str) -> str:
    """Remove common direct identifiers before a user question reaches the LLM."""
    value = str(question or "")
    value = re.sub(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "[redacted]", value, flags=re.I)
    value = re.sub(r"\b\d{3}[- ]?\d{2}[- ]?\d{4}\b", "[redacted]", value)
    value = re.sub(r"\b(?:\+?\d[\d(). -]{8,}\d)\b", "[redacted]", value)
    value = re.sub(
        r"\b((?:employee|staff|worker|person)\s+(?:id|identifier|number|key)\s*(?:is|=|:)?\s*)"
        r"[A-Z0-9][A-Z0-9_-]*\b",
        r"\1[redacted]",
        value,
        flags=re.I,
    )
    value = re.sub(
        r"\b(?:named|name is|for|of)\s+([A-Z][a-z]+(?:[-'][A-Za-z]+)?"
        r"(?:\s+[A-Z][a-z]+(?:[-'][A-Za-z]+)?){0,2})\b",
        "[redacted]",
        value,
    )
    return value


def _invoke_timed(stage: str, runnable, messages):
    started = time.perf_counter()
    try:
        trace_name = {"planner": "query_plan_generation", "semantic_mapping": "schema_discovery"}.get(stage, "answer_generation")
        with trace_stage(trace_name):
            return runnable.invoke(messages)
    finally:
        logger.info("analyst_llm_stage stage=%s duration_ms=%d",
                    stage, round((time.perf_counter() - started) * 1000))


def _timed_stage(stage: str):
    def decorate(function):
        @wraps(function)
        def wrapped(self, state):
            started = time.perf_counter()
            try:
                return function(self, state)
            except Exception as exc:
                context = current_diagnostic_context()
                logger.error(
                    "analyst_stage_failed request_id=%s batch_id=%s stage=%s error_type=%s",
                    context.get("request_id", ""), state.get("batch_id", ""),
                    stage, type(exc).__name__,
                )
                raise
            finally:
                logger.info("analyst_stage request_id=%s stage=%s duration_ms=%d batch_id=%s",
                            current_diagnostic_context().get("request_id", ""),
                            stage, round((time.perf_counter() - started) * 1000),
                            state.get("batch_id", ""))
        return wrapped
    return decorate


class PlanFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    column: str
    operator: Literal["eq", "ne", "gt", "gte", "lt", "lte", "date_gt", "date_gte", "date_lt", "date_lte", "contains", "is_null", "not_null"]
    value: bool | str | int | float | None = None


class PlanMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")

    function: Literal[
        "count", "count_distinct", "sum", "avg", "min", "max", "median", "stddev", "percentage",
    ] = Field(description="Required aggregation; percentage derives from earlier metrics.")
    column: str | None = Field(
        default=None, description="Exact selected-batch schema column; required except for row count or percentage."
    )
    condition: PlanFilter | None = Field(
        default=None, description="Optional row condition for a conditional count."
    )
    numerator: str | None = Field(default=None, description="Earlier metric_N alias for a percentage numerator.")
    denominator: str | None = Field(default=None, description="Earlier metric_N alias for a percentage denominator.")
    denominator_scope: Literal["group", "selected_batch"] | None = None
    alias: str | None = Field(
        default=None, pattern=r"^[a-z][a-z0-9_]{0,62}$",
        description="Optional output label; never used as an SQL identifier.",
    )


class PlanHaving(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric: str = Field(
        pattern=r"^metric_[1-9][0-9]*$",
        description="Metric alias such as metric_1 to filter grouped results after aggregation.",
    )
    operator: Literal["eq", "ne", "gt", "gte", "lt", "lte"]
    value: float


class PlanBand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str = Field(min_length=1, max_length=80)
    lower: float | None = None
    upper: float | None = None


class AnalysisStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: Literal["summary", "row_count", "schema", "quality", "distinct", "aggregate", "group_by", "top_n", "top_n_per_group", "compare_to_group_avg", "extrema_records", "above_global_avg", "filter", "date_trend", "correlation", "outliers", "range_bands", "records"]
    label: str | None = Field(default=None, max_length=100)
    columns: list[str] = Field(default_factory=list, max_length=250)
    group_by: list[str] = Field(default_factory=list, max_length=2, description="Exact dataset-schema columns used to form groups.")
    metrics: list[PlanMetric] = Field(default_factory=list, max_length=4)
    filters: list[PlanFilter] = Field(default_factory=list, max_length=3)
    filter_logic: Literal["and", "or"] = "and"
    having: list[PlanHaving] = Field(default_factory=list, max_length=3)
    sort_by: str | None = Field(
        default=None,
        description="For a grouped result sorted by its first metric, use metric_1. Never put SQL, aliases, or direction here.",
    )
    sort_direction: Literal["asc", "desc"] = Field(default="desc", description="Sort direction, separate from sort_by.")
    sort_kind: Literal["auto", "numeric", "text", "date"] = "auto"
    date_granularity: Literal["day", "week", "month", "quarter", "year"] = "month"
    chart_type: Literal["auto", "bar", "line", "pie", "table"] = Field(default="auto", description="Honor a chart explicitly requested by the user.")
    limit: int | None = Field(default=None, ge=1, le=100)
    bands: list["PlanBand"] = Field(default_factory=list, max_length=20)
    band_method: Literal["configured", "quartile"] | None = None
    count_column: str | None = None


class SemanticMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")
    column_name: str
    semantic_name: str
    aliases: list[str] = Field(default_factory=list, max_length=12)


class SemanticMappingSet(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mappings: list[SemanticMapping] = Field(default_factory=list, max_length=100)

class AnalysisPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: Literal["summary", "row_count", "schema", "quality", "distinct", "aggregate", "group_by", "top_n", "top_n_per_group", "compare_to_group_avg", "extrema_records", "above_global_avg", "filter", "date_trend", "correlation", "outliers", "range_bands", "records", "multi_step", "insights", "clarify", "unrelated"]
    columns: list[str] = Field(default_factory=list, max_length=250)
    group_by: list[str] = Field(default_factory=list, max_length=2, description="Exact dataset-schema columns used to form groups.")
    metrics: list[PlanMetric] = Field(default_factory=list, max_length=4)
    filters: list[PlanFilter] = Field(default_factory=list, max_length=3)
    filter_logic: Literal["and", "or"] = "and"
    having: list[PlanHaving] = Field(default_factory=list, max_length=3)
    sort_by: str | None = Field(
        default=None,
        description="For a grouped result sorted by its first metric, use metric_1. Never put SQL, aliases, or direction here.",
    )

    sort_direction: Literal["asc", "desc"] = Field(default="desc", description="Sort direction, separate from sort_by.")
    sort_kind: Literal["auto", "numeric", "text", "date"] = "auto"
    date_granularity: Literal["day", "week", "month", "quarter", "year"] = "month"
    chart_type: Literal["auto", "bar", "line", "pie", "table"] = Field(default="auto", description="Honor a chart explicitly requested by the user.")
    limit: int | None = Field(default=None, ge=1, le=100)
    bands: list[PlanBand] = Field(default_factory=list, max_length=20)
    band_method: Literal["configured", "quartile"] | None = None
    count_column: str | None = None
    hypothetical_delta: int | None = Field(default=None, ge=1, le=100000)
    hypothetical_description: str | None = Field(default=None, max_length=160)
    clarification: str | None = Field(default=None, max_length=500)
    steps: list[AnalysisStep] = Field(
        default_factory=list,
        max_length=4,
        description="Leave empty for one analysis. Use only when the user requests multiple distinct analysis steps.",
    )


class PlannerAnalysisPlan(AnalysisPlan):
    """Provider wire schema requiring fields that some models otherwise emit as null.

    The application-facing AnalysisPlan keeps its defaults. These fields are
    required only in the structured-output contract so the LLM must return their
    correct non-null JSON types instead of relying on omission/null behavior.
    """

    columns: list[str] = Field(max_length=250)
    group_by: list[str] = Field(max_length=2, description="Exact dataset-schema columns used to form groups.")
    having: list[PlanHaving] = Field(max_length=3)
    date_granularity: Literal["day", "week", "month", "quarter", "year"]
    bands: list[PlanBand] = Field(max_length=20)
    steps: list[AnalysisStep] = Field(
        max_length=4,
        description="Leave empty for one analysis. Use only when the user requests multiple distinct analysis steps.",
    )


class AnalystNodes:
    def __init__(self, tools: SnowflakeAnalystTools, config, model=None):
        self.tools = tools
        self.config = config
        self.model = model

    @staticmethod
    def _positive_outcome_value(context: dict[str, Any], column: str) -> Any | None:
        """Return one observed positive category, or None when semantics are unclear."""
        profile = (context.get("outcome_values") or {}).get(column, {})
        values = profile.get("values", []) if isinstance(profile, dict) else []
        item = next((entry for entry in context.get("columns", [])
                     if isinstance(entry, dict) and entry.get("name") == column), {})
        return resolve_positive_outcome(values, item.get("stored_types", []))

    @staticmethod
    def _has_count_qualifier(question: str, context: dict[str, Any] | None = None) -> bool:
        """Return True when an employee-count question has any filter, condition, attribute, or grouping."""
        text = re.sub(r"\s+", " ", str(question or "").strip().casefold())
        if not text:
            return False
        if AnalystNodes._has_explicit_count_scope(text):
            return True
        if re.search(
            r"\b(by|per|each|across|between|wise|top|bottom|rank|ranking|highest|lowest|most|fewest|least|"
            r"where|with|without|whose|who|that|which|having|than|over|under|above|below|at least|at most|"
            r"equal|equals|not|only|excluding|except|older|younger|more|less|fewer|greater)\b",
            text,
        ):
            return True
        if re.search(
            r"\b(joined|hired|join|hire|born|in\s+\d{4}|after\s+\d{4}|before\s+\d{4}|since\s+\d{4}|"
            r"active|inactive|status|on leave|leave of absence|earn|earning|salary|salaries|pay|income|compensation|"
            r"female|male|women|men|gender[- ]wise|by\s+gender|remote|hybrid|onsite|full[- ]?time|part[- ]?time|contract|"
            r"permanent|intern|manager|managers|overtime|resigned|left|attrition|attrited|"
            r"terminated|stayed|married|single|divorced|if|suppose|hypothetically)\b",
            text,
        ):
            return True
        ignored_pre_nouns = {
            "how", "many", "of", "the", "all", "total", "valid", "distinct", "unique",
            "number", "count", "current", "present", "available", "uploaded", "are",
            "there", "do", "we", "have", "and", "or", "in", "at", "from", "these", "those",
        }
        for match in re.finditer(r"\b([a-z0-9_-]+)\s+(?:employees?|staff|workers?|people)\b", text):
            if match.group(1) not in ignored_pre_nouns:
                return True
        if isinstance(context, dict):
            id_cols = {c.casefold() for c in AnalystNodes._infer_column_roles(context).get("identifiers", [])}
            for item in context.get("columns", []) or []:
                if not isinstance(item, dict) or not item.get("name"):
                    continue
                col_name = str(item["name"]).casefold()
                if col_name in id_cols:
                    continue
                phrase = re.sub(r"[^a-z0-9]+", " ", col_name).strip()
                if phrase and re.search(rf"\b{re.escape(phrase)}\b", text):
                    return True
        return False

    @staticmethod
    def _requires_dynamic_planner(question: str, fallback_intent: str) -> bool:
        """Avoid misrouting compound/advanced questions through legacy intents."""
        text = re.sub(r"\s+", " ", (question or "").strip().lower())
        if fallback_intent in {"employee_count", "valid_employee_count"} and AnalystNodes._has_count_qualifier(text):
            return True
        employee_count_request = AnalystNodes._is_employee_count_request(text)
        employee_ranking = employee_count_request and bool(re.search(
            r"\b(rank|ranking|top|highest|lowest|most|fewest|least)\b", text,
        ))
        employee_grouping = employee_count_request and bool(re.search(
            r"\b(by|per|each|across|between)\b", text,
        ))
        if employee_ranking or employee_grouping:
            return True
        advanced = re.search(
            r"\b(rank|ranking|top\s+\d+|compare|comparison|chart|plot|trend|over time|"
            r"correlation|relationship|outlier|unusual|highest first|lowest first|filter)\b",
            text,
        )
        if advanced:
            return True
        grouped = re.search(r"\b(by|each|per|across|between)\b", text)
        aggregated = re.search(r"\b(average|avg|mean|median|sum|min|minimum|max|maximum|stddev|standard deviation)\b", text)
        if grouped and fallback_intent != "department_summary":
            return True
        if grouped and aggregated:
            return True
        if " and " in text and re.search(r"\b(where|with|above|below|greater|less|salary|income)\b", text):
            return True
        return False

    @staticmethod
    def _is_employee_count_request(text: str) -> bool:
        return bool(re.search(
            r"\b(?:employee counts?|count (?:(?:all|of) )?employees|number (?:of )?(?:(?:valid|distinct|unique) )?employees|"
            r"(?:how many|number of|count of|count)\s+(?:distinct|unique)\s+employees|"
            r"how many (?:[a-z][a-z0-9_-]*\s+){0,2}employees|total employees|headcount|employee (?:frequency|distribution)|"
            r"frequency of employees|distribution of employees|distinct employee (?:ids?|identifiers?)|"
            r"unique employee (?:ids?|identifiers?)|most employees|fewest employees|"
            r"least employees)\b",
            text,
        ))

    @staticmethod
    def _has_explicit_count_scope(text: str) -> bool:
        """Whether a count is scoped to a named subset instead of the whole batch."""
        value = re.sub(r"\s+", " ", str(text or "").strip().casefold())
        return bool(re.search(
            r"\b(?:in|at|from|within|for)\s+(?!each\b|every\b|all\b|total\b|the\s+(?:entire|whole|selected)\s+"
            r"(?:dataset|batch|upload)\b|(?:this|the)\s+(?:dataset|batch|upload)\b|"
            r"(?:a|an)\s+(?:bar\s+chart|chart|table|list)\b|(?:ascending|descending)\s+order\b|"
            r"(?:highest|lowest|top|bottom|first|last|least)\b)"
            r"[a-z][a-z0-9 _-]*?(?=\s+(?:and|or|with|where|whose|having|earning|making)\b|[?.!,]|$)",
            value,
        ) or re.search(r"\b(?:status|department|division|team|location|site|office)\s+(?:is|equals?|of)\s+"
                       r"[a-z0-9][a-z0-9 _-]*?(?=\s+(?:and|or|with|where)\b|[?.!,]|$)", value))

    @staticmethod
    def _explicit_count_scope_values(question: str, context: dict[str, Any]) -> list[str]:
        """Extract literal count scopes that must appear in a validated plan filter."""
        text = re.sub(r"\s+", " ", str(question or "").strip().casefold())
        values: list[str] = []
        scope = re.search(
            r"\b(?:in|at|from|within|for)\s+(?!each\b|every\b|all\b|total\b|the\s+(?:entire|whole|selected)\s+"
            r"(?:dataset|batch|upload)\b|(?:this|the)\s+(?:dataset|batch|upload)\b|"
            r"(?:a|an)\s+(?:bar\s+chart|chart|table|list)\b|(?:ascending|descending)\s+order\b|"
            r"(?:highest|lowest|top|bottom|first|last|least)\b)"
            r"([a-z][a-z0-9 _-]*?)(?=\s+(?:and|or|with|where|whose|having|earning|making)\b|[?.!,]|$)",
            text,
        )
        if scope:
            value = re.sub(r"^the\s+", "", scope.group(1)).strip(" -")
            # Strip a schema dimension label when the user says e.g. "in Finance department".
            labels = ["department", "division", "team", "business unit", "location", "office", "site", "status"]
            for item in context.get("columns", []) or []:
                if not isinstance(item, dict):
                    continue
                labels.append(str(item.get("name", "")).replace("_", " ").casefold())
            for mapping in context.get("semantic_mappings", []) or []:
                if isinstance(mapping, dict):
                    labels.extend(str(label).casefold() for label in
                                  [mapping.get("semantic_name", ""), *(mapping.get("aliases", []) or [])])
            for label in sorted({label.strip() for label in labels if label.strip()}, key=len, reverse=True):
                value = re.sub(rf"\s+{re.escape(label)}$", "", value).strip()
            if value:
                values.append(value)

        # A value immediately qualifying a discovered status-like column is a second
        # independent condition (e.g. "in Finance and Active status").
        has_status = any(
            isinstance(item, dict) and re.search(r"\b(?:employment\s+)?status\b", str(item.get("name", "")).replace("_", " "), re.I)
            for item in context.get("columns", []) or []
        ) or any(
            isinstance(mapping, dict) and any(re.search(r"\bstatus\b", str(label), re.I)
                                               for label in [mapping.get("semantic_name", ""), *(mapping.get("aliases", []) or [])])
            for mapping in context.get("semantic_mappings", []) or []
        )
        if has_status:
            status_value = re.search(r"\b([a-z][a-z0-9_-]*)\s+(?:employment\s+)?status\b", text)
            if status_value:
                candidate = re.sub(r"^(?:and|or)\s+", "", status_value.group(1).strip())
                if candidate not in {"employment", "the", "by", "each"}:
                    values.append(candidate)
        return list(dict.fromkeys(value for value in values if value))

    @staticmethod
    def _observed_category_conditions(question: str, context: dict[str, Any]) -> list[tuple[str, str]]:
        """Find unambiguous literal category values actually profiled for this batch."""
        text = re.sub(r"[^a-z0-9]+", " ", str(question or "").casefold()).strip()
        schema = {str(item.get("name", "")).casefold(): item
                  for item in context.get("columns", []) or [] if isinstance(item, dict)}
        candidates: dict[str, set[str]] = {}
        for raw_column, raw_values in (context.get("categorical_values") or {}).items():
            column = str(raw_column).casefold()
            if column not in schema or not isinstance(raw_values, (list, tuple, set)):
                continue
            for raw_value in raw_values:
                value = str(raw_value).strip()
                normalized = re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()
                if not normalized or len(normalized) < 2:
                    continue
                if re.search(rf"(?<![a-z0-9]){re.escape(normalized)}(?![a-z0-9])", text):
                    candidates.setdefault(normalized, set()).add(column)
        conditions = []
        for normalized, columns in candidates.items():
            # Do not turn a shared label (e.g. "Active" in two unrelated fields)
            # into a guessed filter. The planner must clarify or choose an explicit field.
            if len(columns) != 1:
                continue
            column = next(iter(columns))
            values = (context.get("categorical_values") or {}).get(column, [])
            actual = next((str(value).strip() for value in values
                           if re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip() == normalized), None)
            if actual is not None:
                conditions.append((column, actual))
        return conditions

    @staticmethod
    def _complete_observed_category_filters(
        question: str, plan: dict[str, Any], context: dict[str, Any],
    ) -> dict[str, Any]:
        """Add only uniquely observed category literals whose schema field is absent from the plan."""
        if (not isinstance(plan, dict)
                or plan.get("operation") not in {"aggregate", "group_by", "top_n", "records", "filter"}
                or re.search(r"\bor\b", question or "", re.I)):
            return plan
        filters = [dict(item) for item in (plan.get("filters") or []) if isinstance(item, dict)]
        metrics = [item for item in (plan.get("metrics") or []) if isinstance(item, dict)]
        changed = False
        for column, value in AnalystNodes._observed_category_conditions(question, context):
            matching_metric = any(
                isinstance(metric.get("condition"), dict)
                and str(metric["condition"].get("column", "")).casefold() == column.casefold()
                and str(metric["condition"].get("value", "")).strip().casefold() == value.casefold()
                for metric in metrics
            )
            if matching_metric:
                continue
            same_column = [item for item in filters
                           if str(item.get("column", "")).casefold() == column.casefold()]
            if same_column:
                # Leave conflicting planner conditions intact so semantic validation
                # rejects them instead of converting them into an accidental AND.
                continue
            value_on_other_column = any(
                str(item.get("column", "")).casefold() != column.casefold()
                and str(item.get("value", "")).strip().casefold() == value.casefold()
                for item in filters
            )
            if value_on_other_column:
                # The planner selected the literal but bound it to another field.
                # Leave it visible for validation to reject; do not add a second
                # condition that could hide the incorrect projection.
                continue
            filters.append({"column": column, "operator": "eq", "value": value})
            changed = True
        if not changed:
            return plan
        updated = dict(plan)
        updated["filters"] = filters
        updated["filter_logic"] = "and"
        return updated

    @staticmethod
    def _requested_numeric_condition(question: str, context: dict[str, Any]) -> tuple[str, str, str] | None:
        """Resolve an explicit numeric threshold only when one schema field is unambiguous."""
        text = re.sub(r"\s+", " ", str(question or "").casefold())
        match = re.search(
            r"\b(older than|younger than|more than|greater than|above|over|at least|less than|below|under|at most)\s+"
            r"\$?([\d,]+(?:\.\d+)?)\b", text,
        )
        if not match:
            return None
        wording, raw_value = match.groups()
        operator = {
            "older than": "gt", "younger than": "lt", "more than": "gt", "greater than": "gt",
            "above": "gt", "over": "gt", "at least": "gte", "less than": "lt", "below": "lt",
            "under": "lt", "at most": "lte",
        }[wording]
        # Keep the comparator wording in the semantic window. Removing the
        # matched span made phrases like "older than 40" impossible to map
        # to an age column because neither side contained "older than".
        before = text[:match.start()]
        after = text[match.end():]
        semantic_text = f"{before} {wording} {after}"
        semantic_groups = [
            ({"age", "employeeage", "personage"}, ("age",), r"\bage\b|\bolder than\b|\byounger than\b"),
            ({"experience", "tenure", "totalworkingyears", "yearsofexperience"},
             ("experience", "tenure", "workingyears"), r"\bexperience\b|\btenure\b|\bworking years\b"),
            ({"salary", "pay", "income", "compensation", "wage"},
             ("salary", "income", "pay", "compensation", "wage"), r"\b(?:salary|salaries|pay|income|compensation|wage)\b"),
            ({"traininghours", "trainingtime", "training"}, ("training",), r"\btraining(?: hours?)?\b"),
            ({"attendance", "attendancedays", "daysattended", "absence", "leavedays"},
             ("attendance", "attended", "absence", "leavedays"), r"\b(?:attendance|attended|absence|leave)\b"),
        ]
        candidates: set[str] = set()
        schema = [item for item in context.get("columns", []) or [] if isinstance(item, dict) and item.get("name")]
        numeric = {"INTEGER", "DECIMAL", "DOUBLE", "FLOAT", "NUMBER", "FIXED", "REAL", "NUMERIC"}
        for concepts, physical_terms, phrase_pattern in semantic_groups:
            if not re.search(phrase_pattern, semantic_text):
                continue
            for item in schema:
                name = str(item["name"]).casefold()
                types = {str(value).upper() for value in item.get("stored_types", [])}
                if not types.intersection(numeric):
                    continue
                physical = re.sub(r"[^a-z0-9]+", "", name)
                matched = any(term in physical for term in physical_terms)
                for mapping in context.get("semantic_mappings", []) or []:
                    if str(mapping.get("column_name", "")).casefold() != name:
                        continue
                    labels = [mapping.get("semantic_name", ""), *(mapping.get("aliases", []) or [])]
                    if any(re.sub(r"[^a-z0-9]+", "", str(label).casefold()) in concepts for label in labels):
                        matched = True
                if matched:
                    candidates.add(name)
        if len(candidates) != 1:
            return None
        value = raw_value.replace(",", "")
        if value.endswith(".0"):
            value = value[:-2]
        return next(iter(candidates)), operator, value

    @staticmethod
    def _infer_column_roles(context: dict[str, Any]) -> dict[str, list[str]]:
        """Summarize likely column roles strictly from the discovered batch schema."""
        columns = [item for item in context.get("columns", [])
                   if isinstance(item, dict) and item.get("name")]
        roles: dict[str, list[str]] = {
            "identifiers": [], "salary_or_compensation": [], "departments": [],
            "locations": [], "job_roles": [], "dates": [], "attendance": [], "outcomes": [],
        }
        for item in columns:
            name = str(item["name"]).casefold()
            compact = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
            types = {str(v).upper() for v in item.get("stored_types", [])}
            if re.search(r"(?:^|_)(?:employee|person|staff|worker)_?(?:id|identifier|number|no|key|ref)$", compact):
                roles["identifiers"].append(name)
            if (any(tok in compact for tok in (
                "salary", "income", "ctc", "basic_pay", "gross_pay", "net_pay",
                "base_pay", "compensation", "remuneration", "package", "wage", "earning", "stipend", "pay",
            )) and not re.search(r"(?:^|_)(?:hike|percent|pct|rate|ratio|flag|date|id|code|type|period)$", compact)):
                roles["salary_or_compensation"].append(name)
            if any(tok in compact for tok in ("department", "division", "business_unit", "team")):
                roles["departments"].append(name)
            if any(tok in compact for tok in ("location", "office", "city", "site", "workplace", "region")):
                roles["locations"].append(name)
            if any(tok in compact for tok in ("job_role", "job_title", "designation", "role")):
                roles["job_roles"].append(name)
            if types.intersection({"DATE", "TIMESTAMP", "TIMESTAMP_NTZ", "TIMESTAMP_LTZ", "TIMESTAMP_TZ"}) or re.search(
                r"(?:^date$|_date$|hiredate|joiningdate|startdate|terminationdate|dob|birthdate)", compact
            ):
                roles["dates"].append(name)
            if any(tok in compact for tok in ("attendance", "absence", "leave_days", "working_days", "work_hours", "overtime")):
                roles["attendance"].append(name)
            if name in (context.get("outcome_values") or {}):
                roles["outcomes"].append(name)
        return {k: sorted(set(v)) for k, v in roles.items() if v}

    @staticmethod
    def _is_overall_insights_request(question: str) -> bool:
        text = re.sub(r"\s+", " ", (question or "").strip().casefold())
        return bool(re.search(
            r"\b(?:overall (?:[a-z]+ )?summary|key (?:dataset |hr |workforce )?insights|main findings|"
            r"(?:complete |full |overall |comprehensive )?(?:hr |workforce )?(?:business )?(?:performance |analytics )?report|"
            r"executive (?:hr |workforce )?(?:summary|report)|"
            r"workforce trends and unusual patterns)\b",
            text,
        ) and not re.search(r"\b(?:where|filter|compare|between|by|per|each)\b", text))

    @staticmethod
    def _simple_schema_question(question: str) -> bool:
        text = re.sub(r"\s+", " ", (question or "").strip().lower())
        if AnalystNodes._is_overall_insights_request(text):
            return True
        # Outcome questions need observed values, not the lightweight row context.
        if re.search(r"\b(resigned|resignations|attrition|turnover|departed|stayed|left)\b", text):
            return False
        # Any named subset needs the full safely profiled category context.
        if AnalystNodes._has_explicit_count_scope(text):
            return False
        # Qualified employee counts need mappings/profiles for qualifiers that
        # are not expressed as an "in <value>" phrase (e.g. female employees).
        if (AnalystNodes._is_employee_count_request(text) and AnalystNodes._has_count_qualifier(text)
                and not AnalystNodes._simple_grouped_employee_count_request(text)
                and not AnalystNodes._simple_ranked_employee_count_request(text)):
            return False
        grouped_employee_count = AnalystNodes._simple_grouped_employee_count_request(text)
        source_row_count = classify_question(text)[0] == "total_rows"
        simple_employee_count = (
            AnalystNodes._is_employee_count_request(text)
            and not AnalystNodes._has_count_qualifier(text)
        )
        hire_year_count = bool(
            re.search(r"\b(?:hired|joined|hire|join|hires|joinings?)\b", text)
            and re.search(r"\bin\s+\d{4}\b", text)
        )
        birth_year_count = bool(
            re.search(r"\b(how many|count|number of)\b", text)
            and re.search(r"\bborn\s+(?:after|before|in)\s+\d{4}\b|\bborn\s+between\s+\d{4}\s+and\s+\d{4}\b", text)
        )
        top_n_employees = bool(
            re.search(r"\b(?:top|bottom)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:employees?|staff|workers?|people)\s+(?:by|ordered by|sorted by)\b", text)
        )
        single_status_count = bool(
            re.search(r"\b(how many|count|number of)\b.*\bemployees?\b.*\b(active|inactive)\b", text)
            and not re.search(r"\bactive\s+and\s+inactive\b", text)
        )
        simple_average_age = bool(re.search(r"\b(avg|average|mean)\b", text)
                                  and re.search(r"\bage\b", text)
                                  and not re.search(r"\b(by|per|each|compare|trend|where|with)\b", text))
        simple_department_count = bool(re.search(r"\b(how many|number of|count|distinct)\b", text)
                                       and re.search(r"\b(departments?|divisions?|teams?|business units?)\b", text)
                                       and not re.search(r"\b(by|per|each|compare|where|with)\b", text))
        ranked_employee_count = AnalystNodes._simple_ranked_employee_count_request(text)
        simple_numeric_group = bool(
            re.search(r"\b(average|avg|mean|sum|total|highest|maximum|max|lowest|minimum|min)\b", text)
            and re.search(r"\b(by|per|each|across|wise)\b", text)
        )
        simple_numeric_scalar = bool(
            re.search(r"\b(average|avg|mean|sum|total|highest|maximum|max|lowest|minimum|min)\b", text)
            and re.search(r"\b(salary|salaries|income|pay|compensation|earnings|revenue|sales|amount)\b", text)
        )
        multi_extrema = bool(
            re.search(r"\b(highest|maximum|max)\b", text)
            and re.search(r"\b(lowest|minimum|min)\b", text)
        )
        banding = bool(re.search(r"\b(bands?|ranges?|brackets?)\b", text))
        hypothetical = bool(re.search(r"\b(if|suppose|hypothetically|projected|forecast|proposed)\b", text)
                            and re.search(r"\b(hire|hires|join|joins|employees?|salary|salaries|budget|increase|raise|hike)\b", text))
        data_derived = bool(re.search(
            r"\b(distribution|attrition rate|attendance percentages?|attendance percent|"
            r"monthly employee joinings|monthly hiring|yearly hiring|annual hiring|hiring trends?|"
            r"hired (?:each|per|every) year|which year.*hires?|hires?.*each year|"
            r"employees? earning above|employee with the (?:highest|lowest)|"
            r"active and inactive|outliers?|"
            r"headcount.*over time|over time.*headcount|"
            r"percentage of employees|share of employees|currently working|currently employed|"
            r"salary expenditure|high headcount|low attendance|more than .* absences?)\b", text,
        ))
        return (grouped_employee_count or ranked_employee_count or source_row_count
                or simple_employee_count or hire_year_count or birth_year_count or single_status_count
                or top_n_employees or simple_average_age or simple_department_count
                or simple_numeric_group or simple_numeric_scalar or multi_extrema or banding or hypothetical or data_derived)

    @staticmethod
    def _simple_grouped_employee_count_request(text: str) -> bool:
        """Fast-path uncomplicated grouped employee-count requests."""
        has_dimension = bool(re.search(
            r"\b(departments?|divisions?|teams?|business units?|locations?|offices?|sites?)\b", text,
        ))
        plain_grouped = bool(
            re.search(r"\bhow many(?:\s+[a-z][a-z0-9_-]*){0,3}\s+employees\b", text)
            and re.search(r"\b(?:in|for|at) each\b", text)
        )
        chart_grouped = bool(
            AnalystNodes._is_employee_count_request(text)
            and re.search(r"\bbar chart\b", text)
            and re.search(r"\b(by|per|each|across)\b", text)
        )
        return bool(
            has_dimension and AnalystNodes._is_employee_count_request(text)
            and (plain_grouped or chart_grouped)
            and not re.search(r"\b(average|avg|mean|sum|salary|income|compare|top|rank|filter|percentage|percent)\b", text)
        )

    @staticmethod
    def _simple_ranked_employee_count_request(text: str) -> bool:
        has_dimension = bool(re.search(
            r"\b(departments?|divisions?|teams?|business units?|locations?|offices?|sites?)\b", text,
        ))
        return bool(
            AnalystNodes._is_employee_count_request(text) and has_dimension
            and re.search(r"\b(which|what)\b", text)
            and re.search(r"\b(highest|lowest)\b", text)
            and re.search(r"\b(number of employees|employee count|employee headcount)\b", text)
            and not re.search(r"\b(average|avg|mean|sum|salary|income|percentage|percent)\b", text)
        )

    @staticmethod
    def _schema_grounded_ordinary_plan(question: str, context: dict[str, Any]) -> dict[str, Any] | None:
        """Compile common row, filter, date, and scalar requests from live schema metadata.

        Return only complete plans for unambiguous wording. This emits no SQL;
        the ordinary plan and column validators still run before execution.
        """
        text = re.sub(r"\s+", " ", str(question or "").strip().casefold())
        schema = [item for item in context.get("columns", [])
                  if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"].strip()]
        if not text or not schema:
            return None
        names = [str(item["name"]) for item in schema]
        types = {str(item["name"]): {str(t).upper() for t in (item.get("stored_types") or [])}
                 for item in schema}
        numeric = {"INTEGER", "DECIMAL", "DOUBLE", "FLOAT", "NUMBER", "FIXED", "REAL", "NUMERIC"}
        date_types = {"DATE", "DATETIME", "TIMESTAMP", "TIMESTAMP_NTZ", "TIMESTAMP_TZ", "TIMESTAMP_LTZ"}
        schema_keys = {name.casefold() for name in names}
        mappings = [m for m in context.get("semantic_mappings", []) or []
                    if isinstance(m, dict) and str(m.get("column_name", "")).casefold() in schema_keys]

        def compact(value: str) -> str:
            return re.sub(r"[^a-z0-9]+", "", str(value).casefold())

        def labels_for(name: str) -> set[str]:
            labels = {name, name.replace("_", " "), name.replace("-", " ")}
            for mapping in mappings:
                if str(mapping.get("column_name", "")).casefold() == name.casefold():
                    labels.update([mapping.get("semantic_name", ""), *(mapping.get("aliases", []) or [])])
            return {str(label).strip() for label in labels if str(label).strip()}

        def mentions(name: str) -> bool:
            for label in labels_for(name):
                phrase = re.sub(r"[^a-z0-9]+", " ", str(label).casefold()).strip()
                if not phrase:
                    continue
                pattern = re.escape(phrase).replace(r"\ ", r"[\s_-]+")
                if re.search(rf"(?<![a-z0-9]){pattern}(?![a-z0-9])", text):
                    return True
            return False

        def resolve_semantic(terms: set[str], token_terms: set[str], eligible=None) -> str | None:
            mapped = []
            for mapping in mappings:
                labels = [mapping.get("semantic_name", ""), *(mapping.get("aliases", []) or [])]
                if any(compact(label) in terms for label in labels):
                    name = next((n for n in names if n.casefold() == str(mapping.get("column_name", "")).casefold()), None)
                    if name and (eligible is None or eligible(name)):
                        mapped.append(name)
            if mapped:
                return mapped[0] if len(set(mapped)) == 1 else None
            candidates = [name for name in names
                          if any(term in compact(name) for term in token_terms)
                          and (eligible is None or eligible(name))]
            return candidates[0] if len(candidates) == 1 else None

        id_col = resolve_semantic(
            {"employeeid", "employeeidentifier", "employeenumber", "staffid", "staffnumber",
             "workerid", "personid", "studentid", "customerid"},
            {"employeeid", "employeeidentifier", "employeenumber", "staffid", "staffnumber",
             "workerid", "personid", "studentid", "customerid"},
            lambda n: bool(re.search(
                r"(?:employee|person|staff|worker|student|customer).*(?:id|identifier|number|key)$",
                compact(n),
            )),
        )

        def detail_columns(explicit: list[str] | None = None) -> list[str]:
            result = [id_col] if id_col else []
            for name in names:
                if compact(name) in {
                    "name", "fullname", "employeename", "personname", "staffname",
                    "workername", "studentname", "customername", "firstname", "lastname",
                } and name not in result:
                    result.append(name)
            for mapping in mappings:
                mapped_name = next((name for name in names
                                    if name.casefold() == str(mapping.get("column_name", "")).casefold()), None)
                mapped_labels = [mapping.get("semantic_name", ""), *(mapping.get("aliases", []) or [])]
                if mapped_name and any(
                    re.search(r"\b(?:name|full name|person name|employee name|staff name|worker name)\b",
                              str(label).casefold())
                    for label in mapped_labels
                ) and mapped_name not in result:
                    result.append(mapped_name)
            for name in explicit or []:
                if name in names and name not in result:
                    result.append(name)
            return result or names[:min(8, len(names))]

        asks_amount = bool(re.search(
            r"\b(?:salary|salaries|pay|paid|compensation|income|earnings|wage|wages|revenue|sales|amount)\b",
            text,
        ))
        amount_col = None
        if asks_amount:
            amount_col = resolve_semantic(
                {"salary", "salaries", "pay", "compensation", "income", "earnings",
                 "wage", "wages", "revenue", "sales", "amount"},
                {"salary", "income", "pay", "compensation", "earning", "wage", "revenue", "sales", "amount"},
                lambda n: bool(types.get(n, set()).intersection(numeric | {"VARCHAR", "TEXT", "STRING"})),
            )

        number_words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
        n_token = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
        n_match = re.search(
            rf"\b(?:top|bottom|first|last)\s+{n_token}\b|"
            rf"\b(?:show|list|display|return)\s+(?:the\s+)?{n_token}\s+"
            r"(?=(?:most|least|highest|lowest|recent|oldest|employees?|workers?|staff|people|persons?|students?|customers?))",
            text,
        )
        if n_match:
            token = n_match.group(1) or n_match.group(2)
        else:
            token = None
        requested_n = min(
            int(token) if token and token.isdigit()
            else number_words[token] if token else 0, 100,
        ) or None
        entity = bool(re.search(
            r"\b(?:employees?|workers?|staff|people|persons?|students?|customers?|records?|rows?)\b",
            text,
        ))
        rank_column = None
        if asks_amount and amount_col and re.search(
            r"\b(?:top|bottom|highest|lowest|most|least|paid|salary|salaries)\b", text,
        ):
            rank_column = amount_col
        hiring_question = bool(re.search(
            r"\b(?:hire|hired|hire date|joined|joining|recently hired|most recently hired)\b", text,
        ))
        if hiring_question:
            rank_column = resolve_semantic(
                {"hiredate", "dateofhire", "joiningdate", "dateofjoining", "startdate", "employmentstartdate"},
                {"hiredate", "dateofhire", "joiningdate", "dateofjoining", "employmentstartdate", "startdate"},
                lambda n: bool(types.get(n, set()).intersection(date_types)) or "date" in compact(n),
            )
        by_phrase = re.search(
            r"\b(?:by|ordered by|sorted by)\s+(?:their\s+)?([a-z][a-z0-9 _-]{1,60}?)"
            r"(?:\s+(?:newest|oldest|highest|lowest|ascending|descending).*)?(?:[?.!,;]|$)",
            text,
        )
        if by_phrase:
            selected = resolve_semantic({compact(by_phrase.group(1).strip())}, {compact(by_phrase.group(1).strip())})
            if selected:
                rank_column = selected
        if rank_column and entity and (
            requested_n or re.search(r"\b(?:sort|order|newest first|oldest first|highest first|lowest first)\b", text)
        ):
            if not id_col:
                return None
            explicit = [name for name in names if mentions(name)]
            sort_direction = "asc" if re.search(r"\b(?:bottom|lowest|least|oldest|ascending)\b", text) else "desc"
            rank_types = types.get(rank_column, set())
            sort_kind = (
                "date" if rank_types.intersection(date_types) or "date" in compact(rank_column)
                else "numeric" if rank_types.intersection(numeric) else "auto"
            )
            return AnalysisPlan(
                operation="records", columns=detail_columns([*explicit, rank_column]),
                sort_by=rank_column, sort_direction=sort_direction,
                sort_kind=sort_kind,
                limit=requested_n, chart_type="table",
            ).model_dump(exclude_none=True)

        filters: list[dict[str, Any]] = []
        for item in schema:
            name = str(item["name"])
            for label in sorted(labels_for(name), key=len, reverse=True):
                phrase = re.escape(label).replace(r"\ ", r"[\s_-]+")
                field = re.search(
                    rf"(?<![a-z0-9]){phrase}(?![a-z0-9])\s+"
                    r"(?:is\s+)?(equal(?:s)?(?:\s+to)?|equals?|is|below|under|less than|at most|above|over|greater than|more than|at least)"
                    r"\s+['\"]?([^,;.!?]+)",
                    text, re.I,
                )
                if field:
                    op_text, value = field.group(1).casefold(), field.group(2).strip().strip("'\" ")
                    if op_text in {"below", "under", "less than"}:
                        operator = "lt"
                    elif op_text == "at most":
                        operator = "lte"
                    elif op_text in {"above", "over", "greater than", "more than"}:
                        operator = "gt"
                    elif op_text == "at least":
                        operator = "gte"
                    else:
                        operator = "eq"
                    filters = [{"column": name, "operator": operator, "value": value}]
                    break
            if filters:
                break

        in_match = re.search(r"\b(?:in|at)\s+(?:the\s+)?([a-z][a-z0-9 _-]{1,40}?)(?:[?.!,;]|$)", text)
        if (not filters and in_match
                and not re.match(r"\s*(?:each|every|all)\b", in_match.group(1))):
            value = in_match.group(1).strip()
            dimension_candidates = []
            for name in names:
                key = compact(name)
                if any(token in key for token in ("department", "division", "team", "location", "city", "site", "role", "status")) and mentions(name):
                    dimension_candidates.append(name)
            if len(dimension_candidates) == 1:
                dimension = dimension_candidates[0]
                # In phrases like “in the Finance department”, the final
                # dimension label describes the column; it is not part of the
                # category value to bind to Snowflake.
                normalized_value = re.sub(r"\s+", " ", value).strip()
                for label in sorted(labels_for(dimension), key=len, reverse=True):
                    suffix = re.sub(r"[^a-z0-9]+", " ", str(label).casefold()).strip()
                    if suffix and normalized_value.casefold().endswith(" " + suffix):
                        normalized_value = normalized_value[:-(len(suffix) + 1)].strip()
                        break
                filters = [{"column": dimension, "operator": "eq", "value": normalized_value or value}]

        year_range = re.search(
            r"\b(?:joined|hired|started|born|date)\b.*?\bbetween\s+(\d{4})\s+and\s+(\d{4})\b", text,
        )
        year_condition = re.search(r"\b(?:joined|hired|started|born)\b.*?\b(before|after|in)\s+(\d{4})\b", text)
        if year_range or year_condition:
            birth = bool(re.search(r"\bborn\b", text))
            concepts = (
                {"dateofbirth", "dob", "birthdate"} if birth
                else {"hiredate", "dateofhire", "joiningdate", "dateofjoining", "startdate", "employmentstartdate"}
            )
            date_col = resolve_semantic(
                concepts, concepts,
                lambda n: bool(types.get(n, set()).intersection(date_types)) or "date" in compact(n),
            )
            if date_col:
                if year_range:
                    start, end = sorted((int(year_range.group(1)), int(year_range.group(2))))
                    filters = [
                        {"column": date_col, "operator": "date_gte", "value": f"{start}-01-01"},
                        {"column": date_col, "operator": "date_lte" if birth else "date_lt",
                         "value": f"{end}-12-31" if birth else f"{end + 1}-01-01"},
                    ]
                else:
                    prep, raw_year = year_condition.groups()
                    year = int(raw_year)
                    if prep == "before":
                        filters = [{"column": date_col, "operator": "date_lt", "value": f"{year}-01-01"}]
                    elif prep == "after":
                        filters = [{
                            "column": date_col,
                            "operator": "date_gt" if birth else "date_gte",
                            "value": f"{year}-12-31" if birth else f"{year + 1}-01-01",
                        }]
                    else:
                        filters = [
                            {"column": date_col, "operator": "date_gte", "value": f"{year}-01-01"},
                            {"column": date_col, "operator": "date_lt", "value": f"{year + 1}-01-01"},
                        ]

        asks_count = bool(re.search(r"\b(?:how many|count|number of)\b", text))
        has_agg_or_group_kw = bool(re.search(
            r"\b(?:average|avg|mean|sum|min|minimum|max|maximum|median|stddev|"
            r"by|per|each|every|for each|for every|wise|top|bottom|rank|ranking|"
            r"frequency|distribution|breakdown|percentage|percent)\b",
            text,
        ))
        asks_records = (
            (bool(re.search(r"\b(?:list|show|display|find|return|retrieve|who)\b", text))
             or (entity and bool(filters)))
            and entity
            and not asks_count
            and not has_agg_or_group_kw
        )

        # Support "Which department has the most recently hired employee?" and
        # "Latest hire date in each department." using MAX(hire_date), NOT row counts.
        hire_date_col = resolve_semantic(
            {"hiredate", "dateofhire", "joiningdate", "dateofjoining", "startdate", "employmentstartdate"},
            {"hiredate", "dateofhire", "joiningdate", "dateofjoining", "employmentstartdate", "startdate"},
            lambda n: bool(types.get(n, set()).intersection(date_types)) or "date" in compact(n),
        )
        if (hire_date_col
                and not re.search(r"\b(?:how many|count|number of|largest number|most hires|fewest hires)\b", text)
                and (
                    re.search(r"\b(?:most recently hired|newest hire|latest hire date|most recent hire)\b", text)
                    or re.search(r"\blatest\s+hire\b", text)
                )):
            dim_candidates = [
                name for name in names
                if not bool(types.get(name, set()).intersection(numeric | date_types))
                and any(tok in compact(name) for tok in ("department", "division", "team", "location", "city", "site", "role"))
                and mentions(name)
            ]
            if len(dim_candidates) == 1:
                dim_col = dim_candidates[0]
                is_single_top = bool(re.search(r"\b(?:which|what)\b", text)) and not re.search(r"\b(?:each|every|all)\b", text)
                plan_dict = AnalysisPlan(
                    operation="top_n" if is_single_top else "group_by",
                    group_by=[dim_col],
                    metrics=[{"function": "max", "column": hire_date_col, "alias": "latest_hire_date"}],
                    sort_by="metric_1",
                    sort_direction="desc",
                    limit=1 if is_single_top else None,
                    chart_type="table",
                ).model_dump(exclude_none=True)
                if is_single_top:
                    plan_dict["include_ties"] = True
                return plan_dict

        # Support "List employees earning above the overall average salary."
        if (amount_col and entity
                and re.search(r"\b(above|greater than|more than|over|higher than|exceed(?:s|ing)?)\b", text)
                and re.search(r"\b(average|avg|mean)\b", text)
                and not re.search(r"\b(their|each)\s+(?:department|division|team|location|office|city|role)\b", text)):
            return AnalysisPlan(
                operation="above_global_avg",
                columns=detail_columns([amount_col]),
                sort_by=amount_col,
                sort_direction="desc",
                limit=100,
                chart_type="table",
            ).model_dump(exclude_none=True)

        # Support "Who is the employee with the highest training hours?" / "Employee with lowest salary."
        if (entity and not requested_n
                and re.search(r"\b(?:highest|maximum|max|lowest|minimum|min)\b", text)
                and not re.search(r"\b(?:average|avg|mean|sum|total|department|location|office|site|role|by|per|each|across)\b", text)
                and not re.search(r"\b(?:top|bottom)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", text)):
            numeric_hits = [
                name for name in names
                if name != id_col and bool(types.get(name, set()).intersection(numeric))
                and (mentions(name) or (
                    "training" in text and "training" in compact(name)
                ) or (
                    "attendance" in text and any(t in compact(name) for t in ("attendance", "present"))
                ) or (
                    asks_amount and name == amount_col
                ))
            ]
            numeric_hits = list(dict.fromkeys(numeric_hits))
            if len(numeric_hits) == 1:
                metric_col = numeric_hits[0]
                wants_low = bool(re.search(r"\b(?:lowest|minimum|min)\b", text))
                plan_dict = AnalysisPlan(
                    operation="extrema_records",
                    columns=detail_columns([metric_col]),
                    sort_by=metric_col,
                    sort_direction="asc" if wants_low else "desc",
                    chart_type="table",
                ).model_dump(exclude_none=True)
                plan_dict["include_ties"] = True
                return plan_dict

        # Support HAVING threshold queries: "Find departments with average attendance below 20 days."
        # / "Departments with average job satisfaction above 3."
        having_match = re.search(
            r"\b(?:average|avg|mean|total|sum)\s+([a-z][a-z0-9 _-]{1,40}?)\s+"
            r"(?:is\s+)?(more than|greater than|over|above|at least|less than|fewer than|below|under|at most)\s+"
            r"(-?\d+(?:\.\d+)?)\b",
            text,
        )
        if having_match:
            metric_phrase, phrase_op, val_s = having_match.groups()
            group_candidates = [
                name for name in names
                if not bool(types.get(name, set()).intersection(numeric | date_types))
                and any(tok in compact(name) for tok in ("department", "division", "team", "location", "city", "site", "role"))
                and (mentions(name) or bool(re.search(rf"\b{re.escape(name.replace('_', ' '))}s?\b", text)))
            ]
            metric_col = resolve_semantic(
                {compact(metric_phrase), "attendancedays" if "attendance" in metric_phrase else compact(metric_phrase)},
                {compact(metric_phrase), "attendance" if "attendance" in metric_phrase else compact(metric_phrase)},
                lambda n: n != id_col and bool(types.get(n, set()).intersection(numeric)),
            )
            if len(group_candidates) == 1 and metric_col:
                op = "gte" if phrase_op == "at least" else "lte" if phrase_op == "at most" else (
                    "gt" if phrase_op in {"more than", "greater than", "over", "above"} else "lt"
                )
                fn = "sum" if re.search(r"\b(?:total|sum)\b", text) else "avg"
                return AnalysisPlan(
                    operation="group_by",
                    group_by=[group_candidates[0]],
                    metrics=[{"function": fn, "column": metric_col, "alias": f"{fn}_{metric_col}"}],
                    having=[{"metric": "metric_1", "operator": op, "value": float(val_s)}],
                    sort_by="metric_1",
                    sort_direction="asc" if op in {"lt", "lte"} else "desc",
                    chart_type="bar",
                ).model_dump(exclude_none=True)

        # Support "Which location has the highest average salary?"
        if (re.search(r"\b(?:which|what)\b", text)
                and re.search(r"\b(?:highest|lowest|maximum|minimum|max|min)\b", text)
                and re.search(r"\b(?:average|avg|mean)\b", text)
                and not re.search(r"\b(?:attrition|turnover)\b", text)):
            group_candidates = [
                name for name in names
                if not bool(types.get(name, set()).intersection(numeric | date_types))
                and any(tok in compact(name) for tok in ("department", "division", "team", "location", "city", "site", "role"))
                and (mentions(name) or bool(re.search(rf"\b{re.escape(name.replace('_', ' '))}s?\b", text)))
            ]
            metric_candidates = [
                name for name in names
                if name != id_col and bool(types.get(name, set()).intersection(numeric))
                and (mentions(name) or (asks_amount and name == amount_col))
            ]
            metric_candidates = list(dict.fromkeys(metric_candidates))
            if len(group_candidates) == 1 and len(metric_candidates) == 1:
                wants_low = bool(re.search(r"\b(?:lowest|minimum|min)\b", text))
                plan_dict = AnalysisPlan(
                    operation="top_n",
                    group_by=[group_candidates[0]],
                    metrics=[{"function": "avg", "column": metric_candidates[0], "alias": f"avg_{metric_candidates[0]}"}],
                    sort_by="metric_1",
                    sort_direction="asc" if wants_low else "desc",
                    limit=1,
                    chart_type="bar",
                ).model_dump(exclude_none=True)
                plan_dict["include_ties"] = True
                return plan_dict

        # Support "Compare training hours and job satisfaction by department." /
        # "Average attendance by department." / "Total training hours by department." /
        # "Minimum and maximum salary by location."
        if (not asks_records and not asks_count
                and re.search(r"\b(?:by|across|per|each)\b", text)
                and not re.search(r"\b(?:monthly income|attrition|turnover|top|bottom|rank|percentage|percent)\b", text)):
            group_candidates = [
                name for name in names
                if not bool(types.get(name, set()).intersection(numeric | date_types))
                and any(tok in compact(name) for tok in ("department", "division", "team", "location", "city", "site", "role", "gender"))
                and mentions(name)
            ]
            metric_candidates = []
            for name in names:
                if name == id_col or not bool(types.get(name, set()).intersection(numeric)):
                    continue
                if mentions(name) or (asks_amount and name == amount_col) or ("attendance" in text and "attendance" in compact(name)):
                    if name not in metric_candidates:
                        metric_candidates.append(name)
            if len(group_candidates) == 1 and metric_candidates:
                group_col = group_candidates[0]
                if len(metric_candidates) == 1 and re.search(r"\b(?:minimum|min)\b", text) and re.search(r"\b(?:maximum|max)\b", text):
                    col = metric_candidates[0]
                    return AnalysisPlan(
                        operation="group_by",
                        group_by=[group_col],
                        metrics=[
                            {"function": "min", "column": col, "alias": f"min_{col}"},
                            {"function": "max", "column": col, "alias": f"max_{col}"},
                        ],
                        chart_type="bar",
                    ).model_dump(exclude_none=True)
                if len(metric_candidates) <= 2 and (
                    re.search(r"\b(?:compare|comparison)\b", text)
                    or re.search(r"\b(?:average|avg|mean|total|sum)\b", text)
                ):
                    fn = "sum" if re.search(r"\b(?:total|sum)\b", text) and not re.search(r"\b(?:average|avg|mean|compare)\b", text) else "avg"
                    return AnalysisPlan(
                        operation="group_by",
                        group_by=[group_col],
                        metrics=[{"function": fn, "column": c, "alias": f"{fn}_{c}"} for c in metric_candidates],
                        sort_by="metric_1",
                        sort_direction="desc",
                        chart_type="bar",
                    ).model_dump(exclude_none=True)

        # Support "male and female employee counts", "gender-wise employee counts",
        # and "employee count by gender" without collapsing to a single total.
        gender_col = resolve_semantic(
            {"gender", "sex"},
            {"gender", "sex"},
            lambda n: not bool(types.get(n, set()).intersection(numeric | date_types)),
        )
        if gender_col and (
            re.search(r"\b(?:male\s+and\s+female|female\s+and\s+male|men\s+and\s+women|women\s+and\s+men|gender[- ]wise|by\s+gender|per\s+gender|each\s+gender)\b", text)
            or (re.search(r"\bmale\b", text) and re.search(r"\bfemale\b", text))
        ) and re.search(r"\b(?:count|counts|how many|number of|total|employees?|staff|workers?|people|breakdown|distribution)\b", text):
            metric = (
                {"function": "count_distinct", "column": id_col, "alias": "employee_count"}
                if id_col else {"function": "count", "column": None, "alias": "employee_count"}
            )
            return AnalysisPlan(
                operation="group_by",
                group_by=[gender_col],
                metrics=[metric],
                chart_type="bar",
            ).model_dump(exclude_none=True)

        # Support "on leave" / "leave of absence" against an observed employment status column.
        if not filters and re.search(r"\b(?:on leave|leave of absence)\b", text):
            status_col = resolve_semantic(
                {"employmentstatus", "status", "workstatus"},
                {"employmentstatus", "workstatus", "status"},
                lambda n: not bool(types.get(n, set()).intersection(numeric | date_types)),
            )
            if status_col:
                observed_vals = (context.get("categorical_values") or {}).get(status_col, [])
                leave_val = next(
                    (str(v) for v in observed_vals if str(v).strip().casefold() in {"on leave", "leave", "on_leave"}),
                    "On Leave",
                )
                filters = [{"column": status_col, "operator": "eq", "value": leave_val}]

        if asks_count and filters:
            metric = {"function": "count_distinct", "column": id_col} if id_col and entity else {"function": "count", "column": None}
            return AnalysisPlan(operation="aggregate", metrics=[metric], filters=filters,
                                filter_logic="and", chart_type="table").model_dump(exclude_none=True)
        if asks_records and not filters and (
            re.search(r"\b(?:all|valid)\b", text)
            and re.search(r"\b(?:employees?|staff|workers?|people|details|records)\b", text)
            and not re.search(r"\b(?:missing|invalid|duplicate|duplicates|quality)\b", text)
        ):
            return AnalysisPlan(operation="records", columns=detail_columns(), filters=[],
                                chart_type="table").model_dump(exclude_none=True)
        if asks_records and filters:
            requested = [name for name in names if mentions(name)]
            requested.extend(str(item["column"]) for item in filters if item.get("column") in names)
            dataset_type = str(context.get("dataset_type") or "").casefold()
            employee_dataset = dataset_type in {"employee", "hr", "workforce"} or bool(
                id_col and re.search(r"employee|staff|worker|person", compact(id_col))
            )
            if employee_dataset:
                # A filtered employee list should remain useful as a record
                # result: include available descriptive HR fields without
                # changing the requested filter or using fixed physical names.
                descriptive_concepts = (
                    {"jobrole", "jobtitle", "designation", "position", "occupation"},
                    {"location", "worklocation", "officelocation", "city", "site"},
                    {"salary", "pay", "compensation", "income", "earnings", "wage"},
                )
                for name in names:
                    normalized_labels = {compact(label) for label in labels_for(name)}
                    if any(normalized_labels.intersection(concepts) for concepts in descriptive_concepts):
                        if name not in requested:
                            requested.append(name)
            return AnalysisPlan(operation="records", columns=detail_columns(requested), filters=filters,
                                filter_logic="and").model_dump(exclude_none=True)

        group_connector = re.search(r"\b(?:by|per|each|every|for each|for every)\b", text)
        wise_connector = re.search(r"\b([a-z][a-z0-9 _-]{1,40})[- ]wise\b", text)
        if (group_connector or wise_connector) and re.search(
            r"\b(?:count|counts|frequency|distribution|breakdown|how many|number of|employees?|records?)\b", text,
        ) and not re.search(
            r"\b(?:attrition|turnover|left|departed|resigned|stayed|and also|plus|in addition)\b", text,
        ):
            tail_key = compact(text[group_connector.end():]) if group_connector else compact(wise_connector.group(1))
            group_candidates = [
                name for name in names
                if not bool(types.get(name, set()).intersection(numeric | date_types))
                and any(compact(label) in tail_key for label in labels_for(name))
            ]
            if not group_candidates and re.search(
                r"\b(?:top|bottom|rank|ranking|highest|lowest|most|fewest|least)\b", text,
            ):
                full_question_key = compact(text)
                group_candidates = [
                    name for name in names
                    if not bool(types.get(name, set()).intersection(numeric | date_types))
                    and any(compact(label) in full_question_key for label in labels_for(name))
                ]
            group_candidates = list(dict.fromkeys(group_candidates))
            if len(group_candidates) == 1:
                group = group_candidates[0]
                ranking = bool(
                    re.search(r"\b(?:top|bottom|rank|ranking)\b", text)
                    or (re.search(r"\bwhich\b", text)
                        and re.search(r"\b(?:highest|lowest|most|fewest|least)\b", text))
                )
                ordered = ranking or bool(re.search(
                    r"\b(?:sort|sorted|order|ordered|descending|ascending)\b", text,
                ))
                return AnalysisPlan(
                    operation="top_n" if ranking else "group_by",
                    group_by=[group],
                    metrics=[({"function": "count_distinct", "column": id_col, "alias": "employee_count"}
                              if id_col and re.search(r"\b(?:employee|employees|staff|worker|workers|people|person)\b", text)
                              else {"function": "count", "column": None})],
                    sort_by="metric_1" if ordered else None,
                    sort_direction="asc" if re.search(
                        r"\b(?:bottom|fewest|least|ascending|lowest first|lowest to highest)\b", text,
                    ) else "desc",
                    limit=requested_n or (1 if ranking and re.search(r"\bwhich\b", text) else None),
                    chart_type="bar" if re.search(r"\bbar\s+chart\b", text) else "auto",
                ).model_dump(exclude_none=True)

        # Support "Which department has the most recently hired employee?" / "Latest hire date in each department."
        # without requiring LLM planning.
        if (not asks_records and not asks_count
                and re.search(r"\b(?:average|avg|mean)\b", text)
                and re.search(r"\bsalary\b", text)
                and re.search(r"\bby\s+department\b", text)
                and not re.search(r"\b(?:compare|comparison|top|bottom|rank|sort|highest|lowest)\b", text)):
            sal_col = resolve_semantic(
                {"salary", "salaries", "pay", "compensation", "income", "earnings"},
                {"salary", "income", "pay", "compensation", "earning"},
                lambda n: bool(types.get(n, set()).intersection(numeric)),
            )
            dept_col = resolve_semantic(
                {"department", "division", "team", "businessunit"},
                {"department", "division", "team", "businessunit"},
                lambda n: not bool(types.get(n, set()).intersection(numeric | date_types)),
            )
            if sal_col and dept_col:
                return AnalysisPlan(
                    operation="group_by",
                    group_by=[dept_col],
                    metrics=[{"function": "avg", "column": sal_col, "alias": f"avg_{sal_col}"}],
                    chart_type="bar",
                ).model_dump(exclude_none=True)

        if (not asks_records and not asks_count
                and not re.search(r"\b(?:by|per|each|every|across)\b", text)
                and not re.search(r"\bwhich\s+.+?\s+(?:has|have|shows|show)\b", text)
                and not (
                    re.search(r"\b(?:highest|lowest|most|least|top|bottom|rank|ranking)\b", text)
                    and any(
                        mentions(name)
                        and not bool(types.get(name, set()).intersection(numeric | date_types))
                        for name in names
                    )
                )):
            numeric_mentions = [name for name in names
                                if name != id_col and mentions(name)
                                and bool(types.get(name, set()).intersection(numeric))]
            if len(numeric_mentions) == 1:
                function = None
                if re.search(r"\b(?:average|avg|mean)\b", text):
                    function = "avg"
                elif re.search(r"\b(?:sum|total of|total amount|total salary|total pay|total income|total revenue)\b", text):
                    function = "sum"
                elif re.search(r"\b(?:minimum|min)\b", text):
                    function = "min"
                elif re.search(r"\b(?:maximum|max)\b", text):
                    function = "max"
                if function:
                    return AnalysisPlan(
                        operation="aggregate",
                        metrics=[{"function": function, "column": numeric_mentions[0]}],
                        chart_type="table",
                    ).model_dump(exclude_none=True)
        return None

    @staticmethod
    def _simple_schema_plan(question: str, context: dict[str, Any]) -> dict[str, Any] | None:
        """Build only unambiguous single-metric plans from the selected schema."""
        text = re.sub(r"\s+", " ", (question or "").strip().lower())
        columns = [item for item in context.get("columns", [])
                   if isinstance(item, dict) and item.get("name")]
        available = {str(item["name"]).casefold() for item in columns}
        mappings = [mapping for mapping in context.get("semantic_mappings", [])
                    if isinstance(mapping, dict) and mapping.get("column_name") in available]

        def resolve(labels: set[str], physical_match) -> str | None:
            candidates = set()
            for mapping in mappings:
                terms = {re.sub(r"[^a-z0-9]+", "", str(value).casefold())
                         for value in [mapping.get("semantic_name", ""), *mapping.get("aliases", [])]}
                if terms.intersection(labels):
                    candidates.add(str(mapping["column_name"]).casefold())
            if not candidates:
                candidates = {name for name in available if physical_match(re.sub(r"[^a-z0-9]+", "", name))}
            if not candidates:
                # Resolve semantic concepts against discovered physical names
                # (for example department -> department_name or worker -> worker_key).
                # Return a result only when exactly one schema field matches.
                candidates = {
                    name for name in available
                    if any(
                        re.sub(r"[^a-z0-9]+", "", name).startswith(label)
                        or re.sub(r"[^a-z0-9]+", "", name).endswith(label)
                        for label in labels
                    )
                }
            return next(iter(candidates)) if len(candidates) == 1 else None

        numeric_types = {"INTEGER", "DECIMAL", "DOUBLE", "FLOAT", "NUMBER", "FIXED", "REAL", "NUMERIC"}

        def resolve_group_phrase(phrase: str | None) -> str | None:
            if not phrase:
                return None
            phrase_key = re.sub(r"[^a-z0-9]+", "", phrase.casefold())
            candidates = set()
            singular_phrase = phrase_key[:-1] if phrase_key.endswith("s") else phrase_key
            for name in available:
                compact_name = re.sub(r"[^a-z0-9]+", "", name)
                name_tokens = re.findall(r"[a-z0-9]+", name)
                semantic_name_tokens = [token for token in name_tokens if token not in {
                    "name", "title", "label", "type", "category", "description", "value",
                }]
                compact_semantic = "".join(semantic_name_tokens)
                if compact_name in {phrase_key, singular_phrase} or compact_semantic in {phrase_key, singular_phrase}:
                    candidates.add(name)
            for mapping in mappings:
                labels = [mapping.get("semantic_name", ""), *mapping.get("aliases", [])]
                if any(re.sub(r"[^a-z0-9]+", "", str(label).casefold()) in {phrase_key, singular_phrase}
                       for label in labels):
                    candidates.add(str(mapping["column_name"]).casefold())
            return next(iter(candidates)) if len(candidates) == 1 else None

        group_phrase_match = re.search(
            r"\b([a-z][a-z0-9 _-]{0,50}?)[ -]wise\b|\b(?:by|per|each|across)\s+(?:the\s+)?([a-z][a-z0-9 _-]{0,50}?)\s*(?:[?.!,]|$)",
            text,
        )
        group_phrase = next((value.strip(" -") for value in group_phrase_match.groups() if value), None) if group_phrase_match else None
        if group_phrase_match and group_phrase_match.group(1):
            # The phrase before "-wise" may include an introductory verb;
            # resolve the exact schema/mapping label ending immediately there.
            group_phrase = None
        requested_group = resolve_group_phrase(group_phrase)
        if not requested_group:
            which_group = re.search(r"\bwhich\s+([a-z][a-z0-9 _-]{0,50}?)\s+(?:has|have)\b", text)
            if which_group:
                requested_group = resolve_group_phrase(which_group.group(1).strip(" -"))
        if not requested_group:
            wise_candidates = set()
            for name in available:
                phrase = re.sub(r"[^a-z0-9]+", " ", name).strip()
                phrase_pattern = re.escape(phrase).replace(r"\ ", r"[- ]+")
                if phrase and re.search(rf"\b{phrase_pattern}[- ]wise\b", text):
                    wise_candidates.add(name)
            for mapping in mappings:
                for label in [mapping.get("semantic_name", ""), *mapping.get("aliases", [])]:
                    phrase = re.sub(r"[^a-z0-9]+", " ", str(label).casefold()).strip()
                    phrase_pattern = re.escape(phrase).replace(r"\ ", r"[- ]+")
                    if phrase and re.search(rf"\b{phrase_pattern}[- ]wise\b", text):
                        wise_candidates.add(str(mapping["column_name"]).casefold())
            if len(wise_candidates) == 1:
                requested_group = next(iter(wise_candidates))
        if not requested_group:
            # Common business terms are schema-resolved; no field is assumed
            # to exist and multiple candidate columns remain ambiguous.
            group_terms = {
                "department": {"department", "dept", "division", "team", "businessunit", "organizationalunit"},
                "location": {"location", "officelocation", "worklocation", "site", "workplace", "city"},
                "jobrole": {"jobrole", "role", "jobtitle", "designation"},
                "gender": {"gender", "sex"},
                "employmentstatus": {"employmentstatus", "workstatus", "status"},
            }
            for concept, labels in group_terms.items():
                if any(re.search(rf"\b{re.escape(label)}s?\b", text) for label in labels):
                    requested_group = resolve(labels, lambda name, terms=labels: any(
                        term in name for term in terms
                    ) and not name.endswith(("id", "key", "code", "number")))
                    if requested_group:
                        break
        identifier = resolve(
            {"employeeid", "employeenumber", "employeeidentifier", "staffid", "staffnumber",
             "staffidentifier", "workerid", "workernumber", "workeridentifier", "personid"},
            lambda name: any(token in name for token in ("employee", "staff", "worker", "person"))
            and any(name.endswith(token) for token in ("id", "number", "no", "identifier", "key")),
        )
        if AnalystNodes._simple_grouped_employee_count_request(text):
            dimension = None
            if re.search(r"\b(departments?|divisions?|teams?|business units?)\b", text):
                dimension = resolve(
                    {"department", "division", "team", "businessunit", "organizationalunit"},
                    lambda name: any(term in name for term in (
                        "department", "division", "team", "businessunit", "organizationalunit",
                    )),
                )
            elif re.search(r"\b(locations?|offices?|sites?)\b", text):
                dimension = resolve(
                    {"location", "officelocation", "worklocation", "site", "workplace", "city"},
                    lambda name: any(term in name for term in (
                        "location", "office", "site", "workplace", "city",
                    )),
                )
            if not dimension:
                return {"operation": "clarify", "clarification":
                        "I could not identify a unique grouping column for this employee count."}
            if not identifier:
                return {"operation": "clarify", "clarification":
                        "Grouped employee counts require a discovered unique employee identifier."}
            return {"operation": "group_by", "group_by": [dimension], "metrics": [
                {"function": "count_distinct", "column": identifier, "alias": "employee_count"},
            ], "sort_by": None, "sort_direction": "desc", "chart_type": "bar"}
        amount = resolve(
            {"salary", "salaries", "income", "monthlyincome", "monthlysalary", "annualsalary",
             "basesalary", "salaryamount", "pay", "basicpay", "grosspay", "netpay", "basepay",
             "takehome", "takehomepay", "compensation", "totalcompensation", "earnings",
             "wage", "wages", "ctc", "annualctc", "monthlyctc", "package", "remuneration",
             "stipend", "revenue", "sales", "amount"},
            lambda name: any(term in name for term in (
                "salary", "income", "pay", "compensation", "earnings", "wage", "ctc",
                "package", "remuneration", "stipend", "revenue", "sales", "amount",
            )) and not any(name.endswith(sfx) for sfx in ("hike", "percent", "pct", "rate", "ratio", "flag", "date", "id", "code")),
        )
        amount_info = next((item for item in columns
                            if str(item["name"]).casefold() == (amount or "")), {})
        amount_types = {str(value).upper() for value in amount_info.get("stored_types", [])}
        amount_is_numeric = bool(
            amount_types.intersection(numeric_types)
            or amount_types.intersection({"VARCHAR", "TEXT", "STRING"})
        )

        # Collect up to 2 distinct grouping columns when the user writes
        # e.g. "by department and location".
        requested_groups: list[str] = []
        if re.search(r"\b(?:by|per|across|each)\b", text):
            multi_group_terms = (
                ("department", {"department", "division", "team", "businessunit", "organizationalunit"}),
                ("location", {"location", "officelocation", "worklocation", "site", "workplace", "city"}),
                ("jobrole", {"jobrole", "role", "jobtitle", "designation"}),
                ("gender", {"gender", "sex"}),
                ("employmentstatus", {"employmentstatus", "workstatus", "status"}),
            )
            after_connector = text[re.search(r"\b(?:by|per|across|each)\b", text).end():]
            for _concept, labels in multi_group_terms:
                if any(re.search(rf"\b{re.escape(label)}s?\b", after_connector) for label in labels):
                    found = resolve(labels, lambda name, terms=labels: any(
                        term in name for term in terms
                    ) and not name.endswith(("id", "key", "code", "number")))
                    if found and found not in requested_groups:
                        requested_groups.append(found)
                if len(requested_groups) == 2:
                    break
        if requested_group and requested_group not in requested_groups:
            requested_groups.insert(0, requested_group)
        requested_groups = requested_groups[:2]

        # Helper: collect employee identity & display columns for row-level salary answers.
        def _employee_display_cols(include_loc=True):
            cols = []
            if identifier:
                cols.append(identifier)
            for item in columns:
                cname = str(item["name"]).casefold()
                compact = re.sub(r"[^a-z0-9]+", "", cname)
                if compact in {"name", "fullname", "employeename", "empname", "personname", "staffname", "firstname", "lastname"} and cname not in cols:
                    cols.append(cname)
            dept_c = resolve({"department", "dept", "departmentname"}, lambda n: n in {"department", "dept", "departmentname"})
            if dept_c and dept_c not in cols:
                cols.append(dept_c)
            if include_loc:
                loc_c = resolve({"location", "city", "worklocation", "officelocation", "office", "site"}, lambda n: n in {"location", "city", "worklocation", "officelocation", "office", "site"})
                if loc_c and loc_c not in cols:
                    cols.append(loc_c)
            if amount and amount not in cols:
                cols.append(amount)
            return cols

        # Group/dimension check: never group by an identifier for "across all employees".
        if re.search(r"\b(?:across|for|of)\s+all\s+(?:employees?|records?|rows?|staff|workers?|people)\b", text) and not re.search(r"\bby\s+(?!all\b)", text):
            pass
        # Support "correlation between <col1> and <col2>" deterministically.
        corr_match = re.search(r"\b(?:correlation|correlated|relationship)\s+(?:between|of)\s+(.+?)\s+(?:and|with)\s+(.+?)(?:\?|$)", text)
        if corr_match:
            left_phrase = re.sub(r"[^a-z0-9]+", "", corr_match.group(1))
            right_phrase = re.sub(r"[^a-z0-9]+", "", corr_match.group(2))
            def _match_num_col(phrase: str) -> str | None:
                cands = []
                for item in columns:
                    nm = str(item.get("name", "")).casefold()
                    ck = re.sub(r"[^a-z0-9]+", "", nm)
                    if ck and (ck in phrase or phrase in ck):
                        cands.append(nm)
                if not cands:
                    if any(tok in phrase for tok in ("salary", "compensation", "pay", "income")):
                        found = resolve({"salary", "income", "compensation", "pay"}, lambda n: any(t in n for t in ("salary", "income", "compensation", "pay")))
                        if found:
                            cands.append(found)
                    if any(tok in phrase for tok in ("experience", "workingyears", "tenure")):
                        found = resolve({"totalworkingyears", "experience", "tenure"}, lambda n: any(t in n for t in ("workingyears", "experience", "tenure")))
                        if found:
                            cands.append(found)
                cands = list(dict.fromkeys(cands))
                return cands[0] if len(cands) == 1 else None
            c1, c2 = _match_num_col(left_phrase), _match_num_col(right_phrase)
            if c1 and c2 and c1 != c2:
                return {"operation": "correlation", "columns": [c1, c2], "chart_type": "table"}

        # Support HAVING queries: "departments having more than 10 employees" /
        # "which departments have an average salary above 80000?"
        having_emp = re.search(
            r"\b(?:having|with)\s+(more than|greater than|over|above|at least|less than|fewer than|below|under|at most)\s+(\d+(?:\.\d+)?)\s+(?:employees?|people|staff|records?|rows?)\b",
            text,
        )
        if having_emp and requested_group:
            phrase_op, val_s = having_emp.group(1), having_emp.group(2)
            op = "gte" if phrase_op == "at least" else "lte" if phrase_op == "at most" else (
                "gt" if phrase_op in {"more than", "greater than", "over", "above"} else "lt"
            )
            metric = ({"function": "count_distinct", "column": identifier, "alias": "employee_count"}
                      if identifier else {"function": "count", "alias": "employee_count"})
            return {
                "operation": "group_by", "group_by": [requested_group],
                "metrics": [metric],
                "having": [{"metric": "metric_1", "operator": op, "value": float(val_s)}],
                "sort_by": "metric_1", "sort_direction": "desc", "chart_type": "bar",
            }
        having_avg = re.search(
            r"\b(?:average|avg|mean|total|sum)\s+(?:salary|salaries|pay|compensation|income)\s+(?:is\s+)?(more than|greater than|over|above|at least|less than|below|under|at most)\s+(\d+(?:\.\d+)?)\b",
            text,
        )
        if (having_avg and requested_group and amount and amount_is_numeric
                and re.search(r"\b(?:which|what|show|list)\s+(?:departments?|locations?|cities|roles?|teams?)\b", text)):
            phrase_op, val_s = having_avg.group(1), having_avg.group(2)
            op = "gte" if phrase_op == "at least" else "lte" if phrase_op == "at most" else (
                "gt" if phrase_op in {"more than", "greater than", "over", "above"} else "lt"
            )
            fn = "sum" if re.search(r"\b(?:total|sum)\b", text) else "avg"
            return {
                "operation": "group_by", "group_by": [requested_group],
                "metrics": [{"function": fn, "column": amount, "alias": f"{fn}_{amount}"}],
                "having": [{"metric": "metric_1", "operator": op, "value": float(val_s)}],
                "sort_by": "metric_1", "sort_direction": "desc", "chart_type": "bar",
            }

        # Support department average salary WITH highest-paid employee per department (multi_step).
        if (requested_group and amount and amount_is_numeric
                and re.search(r"\b(?:average|avg|mean)\b", text)
                and re.search(r"\b(?:along with|and|with|plus)\b", text)
                and re.search(r"\b(?:highest[- ]paid|top[- ]paid|lowest[- ]paid)\b", text)
                and re.search(r"\b(?:employee|employees|name|person)\b", text)):
            cols_top = _employee_display_cols(include_loc=False)
            return {
                "operation": "multi_step",
                "steps": [
                    {
                        "operation": "group_by",
                        "label": f"Average {amount} by {requested_group}",
                        "group_by": [requested_group],
                        "metrics": [{"function": "avg", "column": amount, "alias": f"avg_{amount}"}],
                        "sort_by": "metric_1", "sort_direction": "desc", "chart_type": "bar",
                    },
                    {
                        "operation": "top_n_per_group",
                        "label": f"{'Lowest' if re.search(r'lowest', text) else 'Highest'}-paid employee in each {requested_group}",
                        "group_by": [requested_group],
                        "columns": cols_top,
                        "sort_by": amount,
                        "sort_direction": "asc" if re.search(r"lowest", text) else "desc",
                        "limit": 1, "chart_type": "table",
                    },
                ],
            }

        # Support "How many employees are active/inactive?" (single status filter).
        single_status = re.search(r"\b(?:how many|count|number of)\b.*\bemployees?\b.*\b(active|inactive)\b", text)
        if single_status and not re.search(r"\bactive\s+and\s+inactive\b", text):
            status_val = single_status.group(1).lower()
            status_col = resolve(
                {"employmentstatus", "status", "workstatus"},
                lambda name: name in {"employmentstatus", "status", "workstatus"},
            )
            if status_col:
                metric = ({"function": "count_distinct", "column": identifier, "alias": f"{status_val}_employees"}
                          if identifier else {"function": "count", "alias": f"{status_val}_employees"})
                return {
                    "operation": "aggregate",
                    "metrics": [metric],
                    "filters": [{"column": status_col, "operator": "eq", "value": status_val}],
                    "filter_logic": "and",
                    "chart_type": "table",
                }

        # Support "Show/List the top/bottom N employees by <numeric_column>"
        top_emp_match = re.search(
            r"\b(top|bottom)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
            r"(?:employees?|staff|workers?|people)\s+(?:by|ordered by|sorted by)\s+(?:their\s+)?([a-z][a-z0-9 _-]{1,50}?)(?:\s*[?.!,;]|$)",
            text,
        )
        if top_emp_match:
            rank_kind = top_emp_match.group(1).lower()
            raw_limit = top_emp_match.group(2).lower()
            limit_words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                           "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
            n_limit = min(int(raw_limit) if raw_limit.isdigit() else limit_words[raw_limit], 100)
            metric_phrase = re.sub(r"[^a-z0-9]+", "", top_emp_match.group(3).lower())
            rank_col = resolve(
                {metric_phrase},
                lambda name, key=metric_phrase: re.sub(r"[^a-z0-9]+", "", name) == key,
            )
            if rank_col:
                ordered_cols = [
                    c for c in (identifier, "first_name", "last_name", "department", "location", "job_title", rank_col)
                    if c and c in available
                ]
                ordered_cols = list(dict.fromkeys(ordered_cols)) or sorted(available)
                return {
                    "operation": "records",
                    "columns": ordered_cols,
                    "sort_by": rank_col,
                    "sort_direction": "asc" if rank_kind == "bottom" else "desc",
                    "sort_kind": "numeric",
                    "limit": n_limit,
                    "chart_type": "table",
                }

        # Support "How many employees were born between YYYY and YYYY?" (or YYYY-MM-DD and YYYY-MM-DD)
        born_between = re.search(
            r"\b(?:how many|count|number of)\b.*\bborn\s+between\s+(\d{4}(?:-\d{2}-\d{2})?)\s+and\s+(\d{4}(?:-\d{2}-\d{2})?)\b",
            text,
        )
        if born_between:
            dob_col = resolve(
                {"dateofbirth", "dob", "birthdate"},
                lambda name: any(term in name for term in ("dateofbirth", "dob", "birthdate")),
            )
            if dob_col:
                raw_start, raw_end = born_between.group(1), born_between.group(2)
                start_val = f"{raw_start}-01-01" if len(raw_start) == 4 else raw_start
                end_val = f"{raw_end}-12-31" if len(raw_end) == 4 else raw_end
                if start_val > end_val:
                    start_val, end_val = end_val, start_val
                metric = ({"function": "count_distinct", "column": identifier, "alias": "employees"}
                          if identifier else {"function": "count", "alias": "employees"})
                return {
                    "operation": "aggregate",
                    "metrics": [metric],
                    "filters": [
                        {"column": dob_col, "operator": "date_gte", "value": start_val},
                        {"column": dob_col, "operator": "date_lte", "value": end_val},
                    ],
                    "filter_logic": "and",
                    "chart_type": "table",
                }

        # Support "How many employees were born after/before/in YYYY?"
        born_match = re.search(r"\b(?:how many|count|number of)\b.*\bborn\s+(after|before|in)\s+(\d{4})\b", text)
        if born_match:
            prep = born_match.group(1).lower()
            year = int(born_match.group(2))
            dob_col = resolve(
                {"dateofbirth", "dob", "birthdate"},
                lambda name: any(term in name for term in ("dateofbirth", "dob", "birthdate")),
            )
            if dob_col:
                metric = ({"function": "count_distinct", "column": identifier, "alias": "employees"}
                          if identifier else {"function": "count", "alias": "employees"})
                if prep == "after":
                    dob_filters = [{"column": dob_col, "operator": "date_gt", "value": f"{year}-12-31"}]
                elif prep == "before":
                    dob_filters = [{"column": dob_col, "operator": "date_lt", "value": f"{year}-01-01"}]
                else:
                    dob_filters = [
                        {"column": dob_col, "operator": "date_gte", "value": f"{year}-01-01"},
                        {"column": dob_col, "operator": "date_lt", "value": f"{year + 1}-01-01"},
                    ]
                return {
                    "operation": "aggregate",
                    "metrics": [metric],
                    "filters": dob_filters,
                    "filter_logic": "and",
                    "chart_type": "table",
                }

        # Support "How many employees were hired/joined in YYYY?"
        date_in_year = re.search(r"\bin\s+(\d{4})\b", text)
        if (date_in_year
                and re.search(r"\b(?:hired|joined|hire|join|hires|joinings?)\b", text)
                and re.search(r"\b(how many|count|number of|total)\b", text)
                and not re.search(r"\b(each year|per year|every year|by year|trend|trends|monthly|quarterly)\b", text)):
            year = int(date_in_year.group(1))
            hire_date = resolve(
                {"hiredate", "joiningdate", "startdate", "employmentstartdate", "dateofhire", "dateofjoining"},
                lambda name: any(term in name for term in ("hiredate", "joiningdate", "startdate", "dateofhire", "dateofjoining")),
            )
            if hire_date:
                metric = ({"function": "count_distinct", "column": identifier, "alias": "hires"}
                          if identifier else {"function": "count", "alias": "hires"})
                return {
                    "operation": "aggregate",
                    "metrics": [metric],
                    "filters": [
                        {"column": hire_date, "operator": "date_gte", "value": f"{year}-01-01"},
                        {"column": hire_date, "operator": "date_lt", "value": f"{year + 1}-01-01"},
                    ],
                    "filter_logic": "and",
                    "chart_type": "table",
                }

        # Support "How many employees were hired between YYYY-MM-DD and YYYY-MM-DD?"
        date_between = re.search(r"\bbetween\s+(\d{4}-\d{2}-\d{2})\s+and\s+(\d{4}-\d{2}-\d{2})\b", text)
        if date_between and re.search(r"\b(?:hired|joined|hire|join|hires|joinings?)\b", text):
            hire_date = resolve(
                {"hiredate", "joiningdate", "startdate", "employmentstartdate", "dateofhire", "dateofjoining"},
                lambda name: any(term in name for term in ("hiredate", "joiningdate", "startdate", "dateofhire", "dateofjoining")),
            )
            if hire_date:
                metric = ({"function": "count_distinct", "column": identifier, "alias": "hires"}
                          if identifier else {"function": "count", "alias": "hires"})
                return {
                    "operation": "aggregate",
                    "metrics": [metric],
                    "filters": [
                        {"column": hire_date, "operator": "date_gte", "value": date_between.group(1)},
                        {"column": hire_date, "operator": "date_lte", "value": date_between.group(2)},
                    ],
                    "filter_logic": "and",
                    "chart_type": "table",
                }

        # Support "What percentage of employees work in <location>?"
        pct_in = re.search(
            r"\b(?:what\s+)?(?:percentage|percent|%)\s+of\s+(?:employees?|people|staff|workers?)\s+(?:work|are|live|located|based)\s+(?:in|at)\s+(?:the\s+)?([a-z][a-z0-9 _-]{1,40}?)(?:\?|$)",
            text,
        )
        if pct_in:
            loc_val = pct_in.group(1).strip().rstrip("?.!")
            loc_col = resolve({"location", "city", "worklocation", "officelocation", "office", "site"},
                              lambda name: name in {"location", "city", "worklocation", "officelocation", "office", "site"})
            if loc_col and loc_val:
                return {
                    "operation": "aggregate",
                    "metrics": [
                        {"function": "count", "alias": "total_employees"},
                        {"function": "count", "condition": {"column": loc_col, "operator": "eq", "value": loc_val}, "alias": "matching_employees"},
                        {"function": "percentage", "numerator": "metric_2", "denominator": "metric_1", "alias": "percent_of_employees"},
                    ],
                    "chart_type": "table",
                }

        # Support "What is the median salary across all employees?" cleanly as a scalar.
        if amount and amount_is_numeric and not requested_group and re.search(r"\bmedian\b", text) and re.search(r"\b(?:across|for|of)\s+all\b", text):
            return {"operation": "aggregate", "metrics": [{"function": "median", "column": amount, "alias": f"median_{amount}"}], "chart_type": "table"}

        # Support "Compare ... between <val1> and <val2> [departments|locations]" using observed values.
        cmp_two = re.search(
            r"\bbetween\s+([a-z][a-z0-9 _-]{1,30}?)\s+and\s+([a-z][a-z0-9 _-]{1,30}?)(?:\s+(?:departments?|locations?|cities|offices?|teams?))?[?.!]*$",
            text,
        )
        if cmp_two and amount and amount_is_numeric and re.search(r"\bcompare|comparison\b", text):
            v1 = cmp_two.group(1).strip()
            v2 = cmp_two.group(2).strip()
            schema_names = {str(item.get("name", "")).casefold() for item in columns}
            # Only treat as value comparison if v1/v2 are NOT column names themselves.
            if v1.replace(" ", "_") not in schema_names and v2.replace(" ", "_") not in schema_names:
                dept_c = resolve({"department", "dept", "division", "team"}, lambda n: n in {"department", "dept", "division", "team"})
                loc_c = resolve({"location", "city", "worklocation", "officelocation", "office", "site"},
                                lambda n: n in {"location", "city", "worklocation", "officelocation", "office", "site"})
                target_dim = None
                if re.search(r"\b(department|departments|division|team)\b", text) and dept_c:
                    target_dim = dept_c
                elif re.search(r"\b(location|locations|city|cities|office|offices)\b", text) and loc_c:
                    target_dim = loc_c
                else:
                    # Match against observed category values if present in context.
                    obs = context.get("outcome_values") or {}
                    for cand_col in (dept_c, loc_c):
                        if cand_col and cand_col in obs:
                            vals = {str(x).casefold() for x in (obs[cand_col].get("values") or [])}
                            if v1.casefold() in vals and v2.casefold() in vals:
                                target_dim = cand_col
                                break
                    if target_dim is None:
                        target_dim = dept_c if v1.casefold() in {"it", "hr", "finance", "sales", "marketing", "operations", "engineering", "customer support"} else loc_c
                if target_dim:
                    fn = "sum" if re.search(r"\b(sum|total|expenditure|spend|spending)\b", text) else "avg"
                    return {
                        "operation": "group_by",
                        "group_by": [target_dim],
                        "metrics": [{"function": fn, "column": amount, "alias": f"{fn}_{amount}"}],
                        "filters": [
                            {"column": target_dim, "operator": "eq", "value": v1},
                            {"column": target_dim, "operator": "eq", "value": v2},
                        ],
                        "filter_logic": "or",
                        "sort_by": "metric_1", "sort_direction": "desc", "chart_type": "bar",
                    }

        # Support "total, average, minimum, and maximum salary" (4 metrics in one query).
        if amount and amount_is_numeric and not requested_group and re.search(r"\b(salary|salaries|pay|compensation|income|earnings)\b", text):
            multi_fns = []
            if re.search(r"\b(sum|total|expenditure|spend|spending)\b", text):
                multi_fns.append(("sum", f"total_{amount}"))
            if re.search(r"\b(average|avg|mean)\b", text):
                multi_fns.append(("avg", f"avg_{amount}"))
            if re.search(r"\b(minimum|min|lowest)\b", text) and re.search(r"\b(maximum|max|highest)\b", text):
                if re.search(r"\b(sum|total|average|avg|mean)\b", text):
                    multi_fns.append(("min", f"min_{amount}"))
                    multi_fns.append(("max", f"max_{amount}"))
                else:
                    multi_fns.append(("max", f"highest_{amount}"))
                    multi_fns.append(("min", f"lowest_{amount}"))
            else:
                if re.search(r"\b(minimum|min|lowest)\b", text):
                    multi_fns.append(("min", f"min_{amount}"))
                if re.search(r"\b(maximum|max|highest)\b", text):
                    multi_fns.append(("max", f"max_{amount}"))
            if re.search(r"\bmedian\b", text):
                multi_fns.append(("median", f"median_{amount}"))
            if len(multi_fns) >= 2 and not re.search(r"\b(employee|employees|person|worker|staff)\b.*\b(highest|lowest)\b", text):
                return {
                    "operation": "aggregate",
                    "metrics": [{"function": fn, "column": amount, "alias": al} for fn, al in multi_fns[:4]],
                    "chart_type": "table",
                }

        # Support "How many active employees are in Chennai earning over 70000?" (multi-condition AND count).
        if (re.search(r"\b(?:how many|number of|count)\b", text)
                and re.search(r"\b(?:earning|salary|pay|income)\b", text)
                and re.search(r"\b(?:over|above|greater than|more than|at least|under|below|less than|at most)\s+\d", text)):
            filters_and = []
            status_col = resolve({"employmentstatus", "status", "workstatus"}, lambda n: n in {"employmentstatus", "status", "workstatus"})
            if status_col and re.search(r"\b(active|inactive|resigned|contract|on leave)\b", text):
                st_val = re.search(r"\b(active|inactive|resigned|contract|on leave)\b", text).group(1)
                filters_and.append({"column": status_col, "operator": "eq", "value": st_val})
            loc_match = re.search(r"\bin\s+([a-z][a-z0-9 _-]{1,30}?)(?=\s+(?:earning|with|who|and|having|salary|pay|income)\b|\?|$)", text)
            loc_col = resolve({"location", "city", "worklocation", "officelocation", "office", "site"},
                              lambda n: n in {"location", "city", "worklocation", "officelocation", "office", "site"})
            if loc_match and loc_col:
                filters_and.append({"column": loc_col, "operator": "eq", "value": loc_match.group(1).strip()})
            sal_cond = re.search(r"\b(over|above|greater than|more than|at least|under|below|less than|at most)\s+(-?\d+(?:\.\d+)?)\b", text)
            if sal_cond and amount and amount_is_numeric:
                kw, num_v = sal_cond.group(1), sal_cond.group(2)
                op = "gte" if kw == "at least" else "lte" if kw == "at most" else (
                    "gt" if kw in {"over", "above", "greater than", "more than"} else "lt"
                )
                filters_and.append({"column": amount, "operator": op, "value": num_v})
            if len(filters_and) >= 2:
                return {
                    "operation": "aggregate",
                    "metrics": [{"function": "count_distinct", "column": identifier, "alias": "employee_count"} if identifier else {"function": "count", "alias": "employee_count"}],
                    "filters": filters_and[:3],
                    "filter_logic": "and",
                    "chart_type": "table",
                }

        # Support "How many employees in each department earn more than 80000?" (grouped conditional count).
        earn_cond = re.search(
            r"\b(?:earn|earning|make|making|with salary|salary)\s+(?:is\s+)?(more than|greater than|over|above|at least|less than|below|under|at most)\s+(-?\d+(?:\.\d+)?)\b",
            text,
        )
        if requested_group and earn_cond and amount and amount_is_numeric and re.search(r"\b(how many|number of|count)\b", text):
            kw, num_v = earn_cond.group(1), earn_cond.group(2)
            op = "gte" if kw == "at least" else "lte" if kw == "at most" else (
                "gt" if kw in {"more than", "greater than", "over", "above"} else "lt"
            )
            return {
                "operation": "group_by",
                "group_by": [requested_group],
                "metrics": [{"function": "count", "condition": {"column": amount, "operator": op, "value": num_v}, "alias": "matching_employees"}],
                "sort_by": "metric_1", "sort_direction": "desc", "chart_type": "bar",
            }

        # Support multi-metric grouped non-salary numeric columns (e.g. leave_days, training_hours).
        if requested_group and not re.search(r"\b(salary|salaries|pay|compensation|income|earnings|ctc)\b", text):
            multi_fns_g = []
            if re.search(r"\b(sum|total)\b", text):
                multi_fns_g.append("sum")
            if re.search(r"\b(average|avg|mean)\b", text):
                multi_fns_g.append("avg")
            if re.search(r"\b(minimum|min)\b", text):
                multi_fns_g.append("min")
            if re.search(r"\b(maximum|max)\b", text):
                multi_fns_g.append("max")
            if re.search(r"\bmedian\b", text):
                multi_fns_g.append("median")
            if len(multi_fns_g) >= 2:
                compact_t = re.sub(r"[^a-z0-9]+", "", text)
                num_cands = []
                for item in columns:
                    nm = str(item.get("name", "")).casefold()
                    ck = re.sub(r"[^a-z0-9]+", "", nm)
                    types_i = {str(v).upper() for v in item.get("stored_types", [])}
                    if nm != requested_group and nm != identifier and ck and ck in compact_t and (types_i.intersection(numeric_types) or types_i.intersection({"VARCHAR", "TEXT", "STRING"})):
                        num_cands.append(nm)
                if len(num_cands) == 1:
                    col_m = num_cands[0]
                    return {
                        "operation": "group_by",
                        "group_by": [requested_group],
                        "metrics": [{"function": fn, "column": col_m, "alias": f"{fn}_{col_m}"} for fn in multi_fns_g[:4]],
                        "sort_by": "metric_1", "sort_direction": "desc", "chart_type": "bar",
                    }

        # Compare 2+ numeric metrics by a dimension (e.g. "Compare training hours and job satisfaction by department").
        if requested_group and re.search(r"\b(compare|comparison)\b", text) and not re.search(r"\bbetween\b", text):
            compact_t = re.sub(r"[^a-z0-9]+", "", text)
            num_cols = []
            for item in columns:
                nm = str(item.get("name", "")).casefold()
                ck = re.sub(r"[^a-z0-9]+", "", nm)
                types_i = {str(v).upper() for v in item.get("stored_types", [])}
                if (nm != requested_group and nm != identifier and ck and len(ck) >= 3
                        and ck in compact_t
                        and not re.search(r"(?:^|_)(?:id|identifier|number|no|code|key|date)$", nm)
                        and (types_i.intersection(numeric_types) or types_i.intersection({"VARCHAR", "TEXT", "STRING"}))):
                    num_cols.append(nm)
            num_cols = list(dict.fromkeys(num_cols))
            if 2 <= len(num_cols) <= 4:
                fn = "sum" if re.search(r"\b(sum|total)\b", text) else "avg"
                return {
                    "operation": "group_by",
                    "group_by": [requested_group],
                    "metrics": [{"function": fn, "column": col, "alias": f"{fn}_{col}"} for col in num_cols],
                    "sort_by": "metric_1",
                    "sort_direction": "desc",
                    "chart_type": "bar",
                }

        # Top-level employee with highest/lowest salary (with tie handling).
        if (amount and amount_is_numeric and not requested_group
                and re.search(r"\b(employee|employees|person|worker|staff)\b", text)
                and re.search(r"\b(highest|maximum|max|top|lowest|minimum|min)\b", text)
                and re.search(r"\b(salary|salaries|pay|compensation|income|earnings|ctc)\b", text)
                and not re.search(r"\b(average|avg|mean|sum|total|expenditure|spend|above|below|under|over|outlier|band|range|bracket)\b", text)
                and not re.search(r"\b(?:top|bottom)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", text)):
            wants_low = bool(re.search(r"\b(lowest|minimum|min)\b", text))
            wants_high = bool(re.search(r"\b(highest|maximum|max|top)\b", text))
            if wants_low != wants_high:
                return {
                    "operation": "extrema_records",
                    "columns": _employee_display_cols(include_loc=True),
                    "sort_by": amount,
                    "sort_direction": "asc" if wants_low else "desc",
                    "include_ties": True,
                    "chart_type": "table",
                }

        # Employees earning above the company-wide average salary.
        if (amount and amount_is_numeric
                and re.search(r"\b(employees?|people|staff|workers?)\b", text)
                and re.search(r"\b(above|greater than|more than|over|higher than|exceed(?:s|ing)?)\b", text)
                and re.search(r"\b(average|avg|mean)\b", text)
                and re.search(r"\b(salary|salaries|pay|compensation|income|earnings|ctc)\b", text)
                and not re.search(r"\b(their|each)\s+(?:department|division|team|location|office|city|role)\b", text)):
            return {
                "operation": "above_global_avg",
                "columns": _employee_display_cols(include_loc=True),
                "sort_by": amount,
                "sort_direction": "desc",
                "limit": 100,
                "chart_type": "table",
            }

        # Top-N records per group (e.g. "Find the top three highest-paid employees in each department").
        word_to_num = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                       "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
        top_per_group_match = re.search(
            r"\b(?:top|bottom|highest|lowest)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b"
            r".*\b(?:in|per|for|of)\s+each\b",
            text,
        )
        if top_per_group_match and requested_group and amount and amount_is_numeric:
            raw_n = top_per_group_match.group(1)
            per_n = min(int(raw_n) if raw_n.isdigit() else word_to_num[raw_n], 25)
            cols = [requested_group]
            if identifier and identifier not in cols:
                cols.append(identifier)
            for item in columns:
                cname = str(item["name"]).casefold()
                compact = re.sub(r"[^a-z0-9]+", "", cname)
                if compact in {"name", "fullname", "employeename", "personname", "staffname", "firstname", "lastname"} and cname not in cols:
                    cols.append(cname)
            if amount not in cols:
                cols.append(amount)
            return {
                "operation": "top_n_per_group",
                "group_by": [requested_group],
                "columns": cols,
                "sort_by": amount,
                "sort_direction": "asc" if re.search(r"\b(bottom|lowest|least)\b", text) else "desc",
                "limit": per_n,
                "chart_type": "table",
            }

        # Compare each employee's metric against their group average
        # (e.g. "Compare employee salary against the average salary of their department").
        if (requested_group and amount and amount_is_numeric
                and re.search(r"\b(?:against|versus|vs\.?|compared?\s+to|relative\s+to)\b", text)
                and re.search(r"\b(?:average|avg|mean)\b", text)
                and re.search(r"\b(?:their|each|the)\s+(?:department|division|team|location|office|city|role|job role)\b", text)):
            proj = [identifier] if identifier else []
            proj.append(amount)
            return {
                "operation": "compare_to_group_avg",
                "group_by": [requested_group],
                "columns": proj,
                "sort_by": amount,
                "sort_direction": "desc",
                "limit": 100,
                "chart_type": "table",
            }

        # Departments/locations with high salary expenditure and low attendance:
        # return actual Snowflake multi-metric comparison sorted by spend descending
        # without inventing arbitrary "high" or "low" cutoffs.
        if (requested_group and amount and amount_is_numeric
                and re.search(r"\b(salary|salaries|compensation|pay|expenditure|spend|spending)\b", text)
                and re.search(r"\b(attendance|attended|present|absent|absence)\b", text)):
            att_col = resolve(
                {"attendance", "attendancedays", "daysattended", "dayspresent", "presentdays"},
                lambda name: any(term in name for term in ("attendance", "attended", "presentdays"))
                and not any(name.endswith(sfx) for sfx in ("status", "period", "date", "flag", "id", "code")),
            )
            work_col = resolve(
                {"workingdays", "scheduledworkdays", "scheduleddays", "workdays", "availableworkdays"},
                lambda name: any(term in name for term in ("workingdays", "scheduleddays", "workdays")),
            )
            metrics = [{"function": "sum", "column": amount, "alias": "total_salary_expenditure"}]
            if att_col and work_col:
                metrics.append({"function": "avg", "column": att_col, "alias": "avg_attended_days"})
                metrics.append({"function": "avg", "column": work_col, "alias": "avg_working_days"})
            elif att_col:
                metrics.append({"function": "avg", "column": att_col, "alias": "average_attendance"})
            if len(metrics) >= 2:
                return {
                    "operation": "group_by",
                    "group_by": [requested_group],
                    "metrics": metrics[:3],
                    "sort_by": "metric_1",
                    "sort_direction": "desc",
                    "chart_type": "bar",
                }

        # Average / grouped attendance by department or location (e.g. "Show average attendance by department").
        if (requested_group
                and re.search(r"\b(?:average|avg|mean)\s+attendance\b|\battendance\b.*\b(?:average|avg|mean)\b", text)
                and not re.search(r"\b(?:high headcount|high number of employees|large workforce|percentage|percent|rate)\b", text)):
            att_col = resolve(
                {"attendance", "attendancedays", "daysattended", "dayspresent", "presentdays"},
                lambda name: any(term in name for term in ("attendance", "attended", "presentdays"))
                and not any(name.endswith(sfx) for sfx in ("status", "period", "date", "flag", "id", "code")),
            )
            if att_col:
                return {
                    "operation": "group_by",
                    "group_by": [requested_group],
                    "metrics": [{"function": "avg", "column": att_col, "alias": "average_attendance"}],
                    "sort_by": "metric_1",
                    "sort_direction": "asc" if re.search(r"\b(low|lowest|poor|worst)\b", text) else "desc",
                    "chart_type": "bar",
                }

        # Identify departments/locations with low/high attendance alone (without
        # ambiguous "high headcount AND low attendance" wording).
        if (requested_group
                and re.search(r"\b(?:low|lowest|poor|worst|high|highest|best)\s+attendance\b|\battendance\b.*\b(?:low|lowest|poor|worst)\b", text)
                and not re.search(r"\b(?:high headcount|high number of employees|large workforce)\b", text)):
            att_col = resolve(
                {"attendance", "attendancedays", "daysattended", "dayspresent", "presentdays"},
                lambda name: any(term in name for term in ("attendance", "attended", "presentdays"))
                and not any(name.endswith(sfx) for sfx in ("status", "period", "date", "flag", "id", "code")),
            )
            work_col = resolve(
                {"workingdays", "scheduledworkdays", "scheduleddays", "workdays", "availableworkdays"},
                lambda name: any(term in name for term in ("workingdays", "scheduleddays", "workdays")),
            )
            if att_col and work_col:
                return {
                    "operation": "group_by",
                    "group_by": [requested_group],
                    "metrics": [
                        {"function": "sum", "column": att_col, "alias": "attended_days"},
                        {"function": "sum", "column": work_col, "alias": "working_days"},
                        {"function": "percentage", "numerator": "metric_1", "denominator": "metric_2",
                         "alias": "attendance_percentage"},
                    ],
                    "sort_by": "metric_3",
                    "sort_direction": "asc" if re.search(r"\b(low|lowest|poor|worst)\b", text) else "desc",
                    "chart_type": "bar",
                }
            if att_col:
                return {
                    "operation": "group_by",
                    "group_by": [requested_group],
                    "metrics": [{"function": "avg", "column": att_col, "alias": "average_attendance"}],
                    "sort_by": "metric_1",
                    "sort_direction": "asc" if re.search(r"\b(low|lowest|poor|worst)\b", text) else "desc",
                    "chart_type": "bar",
                }

        if re.search(r"\b(?:how many|number of|count)\b.*\b(?:resigned|resignations)\b", text):
            status = resolve(
                {"employmentstatus", "workstatus", "employmentstate"},
                lambda name: name in {"employmentstatus", "workstatus", "employmentstate"},
            )
            observed = ((context.get("outcome_values") or {}).get(status, {}) or {}).get("values", [])
            resigned = [value for value in observed if str(value).casefold() == "resigned"]
            if not status or len(resigned) != 1:
                return {"operation": "clarify", "clarification":
                        "I need an observed employment-status value meaning resigned to count resignations."}
            metric = {"function": "count_distinct", "column": identifier} if identifier else {"function": "count"}
            return {"operation": "aggregate", "metrics": [metric],
                    "filters": [{"column": status, "operator": "eq", "value": resigned[0]}],
                    "chart_type": "table"}

        top_employee_records = re.search(r"\btop\s+(\d+)\s+employees?\b", text)
        if (top_employee_records and identifier and amount and amount_is_numeric
                and re.search(r"\b(highest|lowest|most|least)\b", text)):
            requested_columns = [identifier]
            for item in columns:
                name = str(item["name"]).casefold()
                if name == identifier:
                    continue
                compact = re.sub(r"[^a-z0-9]+", "", name)
                if compact in {"name", "fullname", "employeename", "personname", "staffname"}:
                    requested_columns.append(name)
            requested_columns.append(amount)
            return {
                "operation": "records", "columns": requested_columns,
                "sort_by": amount,
                "sort_direction": "asc" if re.search(r"\b(lowest|least)\b", text) else "desc",
                "limit": min(int(top_employee_records.group(1)), 100),
                "chart_type": "table",
            }

        if (re.search(r"\b(high headcount|high number of employees|large workforce)\b", text)
                and re.search(r"\b(low average salary|low avg salary|low salary|low attendance|poor attendance)\b", text)):
            return {"operation": "clarify", "clarification":
                    "I can compare departments using the actual headcount and average/attendance measures, but ‘high’ and ‘low’ need explicit thresholds or a requested top/bottom ranking. Which thresholds should I apply?"}

        if re.search(r"\b(?:average|avg|mean)\b.*\b(?:days attended|attended days)\b", text):
            attended = resolve(
                {"attendancedays", "daysattended", "dayspresent", "presentdays"},
                lambda name: name in {"attendancedays", "daysattended", "dayspresent", "presentdays"},
            )
            if not attended:
                return {"operation": "clarify", "clarification":
                        "The selected dataset has no unambiguous attended-days column."}
            return {"operation": "aggregate", "metrics": [
                {"function": "avg", "column": attended, "alias": "average_attended_days"}
            ], "chart_type": "table"}

        # A hypothetical hire is arithmetic over the real selected-batch
        # headcount. It never creates or updates a warehouse record.
        number_pattern = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
        hypothetical = re.search(
            rf"\b(?:if|suppose|hypothetically)\b.*?\b({number_pattern})\b.*?\b(?:hire|hires|hired|join|joins|joined|add|adds)\b|"
            rf"\b(?:if|suppose|hypothetically)\b.*?\b(?:hire|hires|hired|join|joins|joined|add|adds)\b.*?\b({number_pattern})\b",
            text,
        )
        if hypothetical and re.search(r"\b(headcount|workforce|employees?)\b", text) and identifier:
            raw_delta = next(value for value in hypothetical.groups() if value)
            number_words = dict(zip("one two three four five six seven eight nine ten".split(), range(1, 11)))
            delta = int(raw_delta) if raw_delta.isdigit() else number_words[raw_delta]
            if 1 <= delta <= 100000:
                target = re.search(r"\b(?:to|of|for)\s+([a-z0-9_-]+)\s+headcount\b", question or "", re.I)
                if not target:
                    target = re.search(r"\b([a-z0-9_-]+)\s+headcount\b", question or "", re.I)
                    if target and target.group(1).casefold() in {"the", "current", "total", "employee", "employees"}:
                        target = None
                department = resolve(
                    {"department", "division", "team", "businessunit"},
                    lambda name: name in {"department", "division", "team", "businessunit"},
                )
                if target and not department:
                    return {"operation": "clarify", "clarification":
                            "I cannot identify the grouping column for the requested hypothetical headcount."}
                return {
                    "operation": "aggregate",
                    "metrics": [{"function": "count_distinct", "column": identifier,
                                 "alias": "current_headcount"}],
                    **({"filters": [{"column": department, "operator": "eq", "value": target.group(1)}]}
                       if target else {}),
                    "hypothetical_delta": delta,
                    "hypothetical_description": "assumes every proposed hire is a new, distinct employee",
                }

        # Projected salary budget after a proposed percentage increase.
        salary_increase_match = re.search(
            r"(\d+(?:\.\d+)?)\s*(?:%|percent\b|pct\b)", text,
        )
        if (salary_increase_match and amount and amount_is_numeric
                and re.search(r"\b(projected|budget|increase|raise|hike|after|if|suppose|hypothetically)\b", text)
                and re.search(r"\b(salary|salaries|pay|compensation|payroll|budget|expenditure)\b", text)):
            pct = float(salary_increase_match.group(1))
            if 0 < pct <= 500:
                return {
                    "operation": "aggregate",
                    "metrics": [{"function": "sum", "column": amount, "alias": "current_total_salary"}],
                    "projected_salary_increase_pct": pct,
                    "chart_type": "table",
                }

        # Both salary extrema are requested together; keep both scalar metrics.
        if amount and amount_is_numeric and re.search(r"\b(salary|salaries|pay|compensation|income|earnings)\b", text):
            wants_high = bool(re.search(r"\b(highest|maximum|max)\b", text))
            wants_low = bool(re.search(r"\b(lowest|minimum|min)\b", text))
            if wants_high and wants_low and not re.search(r"\b(by|per|each|across|wise)\b", text):
                return {"operation": "aggregate", "metrics": [
                    {"function": "max", "column": amount, "alias": "highest_salary"},
                    {"function": "min", "column": amount, "alias": "lowest_salary"},
                ], "chart_type": "table"}

        if amount and amount_is_numeric and not requested_group and re.search(
            r"\b(salary|salaries|pay|compensation|income|earnings|revenue|sales|amount)\b", text,
        ):
            if re.search(r"\b(average|avg|mean)\b", text):
                function, alias = "avg", "average_amount"
            elif re.search(r"\bmedian\b", text):
                function, alias = "median", "median_amount"
            elif re.search(r"\b(sum|total|expenditure|spend|spending)\b", text):
                function, alias = "sum", "total_amount"
            elif re.search(r"\b(highest|maximum|max)\b", text):
                function, alias = "max", "maximum_amount"
            elif re.search(r"\b(lowest|minimum|min)\b", text):
                function, alias = "min", "minimum_amount"
            else:
                function = alias = None
            if function:
                return {"operation": "aggregate", "metrics": [
                    {"function": function, "column": amount, "alias": alias}], "chart_type": "table"}

        # Data-derived quartiles avoid currency assumptions or fixed cutoffs.
        if amount and amount_is_numeric and re.search(r"\b(bands?|ranges?|brackets?)\b", text) and re.search(
            r"\b(salary|salaries|pay|compensation|income|earnings)\b", text,
        ):
            return {"operation": "range_bands", "columns": [amount], "band_method": "quartile",
                    "count_column": identifier, "chart_type": "bar"}

        if requested_group and amount and amount_is_numeric and re.search(
            r"\b(salary|salaries|pay|compensation|income|earnings|ctc|package|remuneration|revenue|sales|amount)\b", text,
        ):
            wants_high = bool(re.search(r"\b(highest|maximum|max)\b", text))
            wants_low = bool(re.search(r"\b(lowest|minimum|min)\b", text))
            wants_avg = bool(re.search(r"\b(average|avg|mean)\b", text))
            wants_sum = bool(re.search(r"\b(sum|total|expenditure|spend|spending)\b", text))
            wants_hc = bool(identifier and re.search(r"\b(headcount|employee count|number of employees)\b", text))
            target_groups = requested_groups if len(requested_groups) >= 2 else [requested_group]
            if wants_hc and wants_avg and wants_sum:
                return {
                    "operation": "group_by", "group_by": target_groups,
                    "metrics": [
                        {"function": "count_distinct", "column": identifier, "alias": "employee_count"},
                        {"function": "avg", "column": amount, "alias": "avg_salary"},
                        {"function": "sum", "column": amount, "alias": "salary_expenditure"},
                    ],
                    "sort_by": "metric_3",
                    "sort_direction": "desc",
                    "chart_type": "bar",
                }
            if wants_high and wants_low and wants_avg and not wants_sum:
                return {
                    "operation": "group_by", "group_by": target_groups,
                    "metrics": [
                        {"function": "min", "column": amount, "alias": "min_salary"},
                        {"function": "max", "column": amount, "alias": "max_salary"},
                        {"function": "avg", "column": amount, "alias": "avg_salary"},
                    ],
                    "sort_by": "metric_3",
                    "sort_direction": "desc",
                    "chart_type": "bar",
                }
            if wants_high and wants_low and not re.search(r"\b(sum|total|expenditure|spend|spending|average|avg|mean)\b", text):
                metrics = []
                if identifier and re.search(r"\b(headcount|employee count|number of employees)\b", text):
                    metrics.append({"function": "count_distinct", "column": identifier, "alias": "employee_count"})
                metrics.append({"function": "min", "column": amount, "alias": "min_salary"})
                metrics.append({"function": "max", "column": amount, "alias": "max_salary"})
                return {
                    "operation": "group_by", "group_by": target_groups,
                    "metrics": metrics[:3],
                    "sort_by": "metric_1",
                    "sort_direction": "asc",
                    "chart_type": "bar",
                }
            if re.search(r"\b(sum|total|expenditure|spend|spending)\b", text):
                function = "sum"
            elif wants_avg:
                function = "avg"
            elif wants_high:
                function = "max"
            elif wants_low:
                function = "min"
            else:
                function = None
            if function:
                ranked = bool(re.search(r"\b(which|highest|lowest|top\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)|rank|ranking|most|least)\b", text))
                sorted_results = ranked or bool(re.search(
                    r"\b(sort|sorted|order|descending|ascending|highest first|lowest first|compare|comparison)\b", text,
                ))
                requested_limit = re.search(r"\btop\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", text)
                parsed_limit = None
                if requested_limit:
                    raw_lim = requested_limit.group(1)
                    parsed_limit = int(raw_lim) if raw_lim.isdigit() else word_to_num[raw_lim]
                metrics = []
                if identifier and re.search(r"\b(headcount|employee count|number of employees)\b", text):
                    metrics.append({"function": "count_distinct", "column": identifier,
                                    "alias": "employee_count"})
                metrics.append({"function": function, "column": amount,
                                "alias": "salary_expenditure" if function == "sum" else f"{function}_salary"})
                if function == "avg" and re.search(r"\b(distribution|range|min|max|spread)\b", text) and len(metrics) == 1:
                    metrics.append({"function": "min", "column": amount, "alias": "min_salary"})
                    metrics.append({"function": "max", "column": amount, "alias": "max_salary"})
                sort_metric_idx = 2 if (len(metrics) >= 2 and metrics[0].get("alias") == "employee_count") else 1
                return {
                    "operation": "top_n" if ranked else "group_by", "group_by": target_groups,
                    "metrics": metrics,
                    "sort_by": f"metric_{sort_metric_idx}" if sorted_results else None,
                    "sort_direction": "asc" if re.search(r"\b(lowest|least)\b", text) and not re.search(r"\b(highest|most)\b", text) else "desc",
                    "limit": parsed_limit if parsed_limit is not None else (1 if ranked else None),
                    "chart_type": "bar" if ranked or "compare" in text or "distribution" in text else "auto",
                }
            # General grouped salary analysis/distribution/breakdown/comparison
            # without requiring a single explicit SQL keyword like avg/sum.
            if re.search(r"\b(analysis|analyse|analyze|distribution|breakdown|overview|summary|compare|comparison|report|stats|statistics)\b", text):
                metrics = []
                if identifier:
                    metrics.append({"function": "count_distinct", "column": identifier, "alias": "employee_count"})
                metrics.append({"function": "avg", "column": amount, "alias": "average_salary"})
                metrics.append({"function": "sum", "column": amount, "alias": "total_salary"})
                sort_metric_idx = 2 if identifier else 1
                return {
                    "operation": "group_by",
                    "group_by": target_groups,
                    "metrics": metrics[:3],
                    "sort_by": f"metric_{sort_metric_idx}",
                    "sort_direction": "desc",
                    "chart_type": "bar",
                }

        # Standalone monthly/yearly/quarterly hiring trends & "hired each year" / "which year had the highest hires".
        if ((re.search(r"\b(monthly|yearly|annual|quarterly|by month|by year|each year|per year|every year|trend|trends|which year)\b", text)
                and re.search(r"\b(hiring|hires?|hired|joinings?|joined|recruitment)\b", text))
                and not re.search(r"\b(attrition|turnover|resignations?|exits?)\b", text)):
            hire_date = resolve(
                {"hiredate", "joiningdate", "startdate", "employmentstartdate", "dateofhire", "dateofjoining"},
                lambda name: any(term in name for term in ("hiredate", "joiningdate", "startdate", "dateofhire", "dateofjoining")),
            )
            if hire_date:
                granularity = (
                    "year" if re.search(r"\b(yearly|annual|by year|each year|per year|every year|which year)\b", text)
                    else "quarter" if re.search(r"\bquarterly\b", text)
                    else "month"
                )
                ranked_year = bool(re.search(r"\bwhich (?:year|month|quarter)\b.*\b(highest|most|lowest|fewest|least)\b", text))
                metric = (
                    {"function": "count_distinct", "column": identifier, "alias": "hires"}
                    if identifier else {"function": "count", "alias": "hires"}
                )
                return {
                    "operation": "date_trend",
                    "columns": [hire_date],
                    "date_granularity": granularity,
                    "metrics": [metric],
                    "sort_by": "metric_1" if ranked_year else hire_date,
                    "sort_direction": "asc" if (not ranked_year or re.search(r"\b(lowest|fewest|least)\b", text)) else "desc",
                    **({"include_ties": True} if ranked_year else {}),
                    "chart_type": "bar" if granularity == "year" else "line",
                }

        # Monthly hiring and attrition trends combined (when both exist).
        if (re.search(r"\b(monthly|by month|trend|trends)\b", text)
                and re.search(r"\b(hiring|hires?|joinings?|joined)\b", text)
                and re.search(r"\b(attrition|turnover|resignations?|exits?)\b", text)):
            hire_date = resolve(
                {"hiredate", "joiningdate", "startdate", "employmentstartdate"},
                lambda name: any(term in name for term in ("hiredate", "joiningdate", "startdate")),
            )
            attrition_col = resolve(
                {"attrition", "turnover", "employmentoutcome", "employeeexit"},
                lambda name: any(term in name for term in ("attrition", "turnover")),
            )
            pos_val = AnalystNodes._positive_outcome_value(context, attrition_col) if attrition_col else None
            if hire_date and identifier and attrition_col and pos_val is not None:
                return {
                    "operation": "multi_step",
                    "steps": [
                        {
                            "operation": "date_trend", "label": "Monthly hiring trend",
                            "columns": [hire_date], "date_granularity": "month",
                            "metrics": [{"function": "count_distinct", "column": identifier, "alias": "employees_joined"}],
                            "chart_type": "line",
                        },
                        {
                            "operation": "date_trend", "label": "Monthly attrition among hire cohorts",
                            "columns": [hire_date], "date_granularity": "month",
                            "metrics": [
                                {"function": "count", "alias": "cohort_records"},
                                {"function": "count", "condition": {"column": attrition_col, "operator": "eq", "value": pos_val},
                                 "alias": "attrition_count"},
                                {"function": "percentage", "numerator": "metric_2", "denominator": "metric_1",
                                 "alias": "attrition_rate_percent"},
                            ],
                            "chart_type": "line",
                        },
                    ],
                }

        # Salary / numeric outliers & unusual patterns.
        if (amount and amount_is_numeric
                and re.search(r"\b(outlier|outliers|anomal|unusual pattern|unusual value)\b", text)):
            return {"operation": "outliers", "columns": [amount], "chart_type": "table"}

        # Compare employee headcount across locations / departments / roles.
        if (identifier and requested_groups
                and re.search(r"\b(compare|comparison)\b", text)
                and AnalystNodes._is_employee_count_request(text)
                and not re.search(r"\b(salary|pay|income|compensation|ctc|attendance|attrition)\b", text)):
            return {
                "operation": "group_by",
                "group_by": requested_groups[:1] if len(requested_groups) == 1 else requested_groups,
                "metrics": [{"function": "count_distinct", "column": identifier, "alias": "employee_count"}],
                "sort_by": "metric_1",
                "sort_direction": "desc",
                "chart_type": "bar",
            }

        if re.search(r"\b(high headcount|high number of employees|large workforce)\b", text) and re.search(
            r"\b(low average salary|low salary|low attendance|poor attendance)\b", text,
        ):
            return {"operation": "clarify", "clarification":
                    "I can compare departments using the actual headcount and average/attendance measures, but ‘high’ and ‘low’ need explicit thresholds or a requested top/bottom ranking. Which thresholds should I apply?"}

        if AnalystNodes._simple_ranked_employee_count_request(text):
            group_candidates = set()
            aliases_in_question = {
                "department": {"department", "division", "team", "businessunit", "organizationalunit"},
                "location": {"location", "officelocation", "worklocation", "site", "workplace", "city"},
                "job_role": {"jobrole", "role", "jobtitle", "designation"},
                "gender": {"gender", "sex"},
                "employment_status": {"employmentstatus", "workstatus", "status"},
            }
            for concept, labels in aliases_in_question.items():
                phrase = concept.replace("_", "\\s*")
                if re.search(rf"\b{phrase}\b", text):
                    found = resolve(labels, lambda name, tokens=labels: name in tokens)
                    if found:
                        group_candidates.add(found)
            if not group_candidates:
                for name in available:
                    parts = [part for part in re.sub(r"[^a-z0-9]+", " ", name).split() if len(part) > 2]
                    if parts and all(re.search(rf"\b{re.escape(part)}\b", text) for part in parts):
                        group_candidates.add(name)
            if len(group_candidates) == 1 and identifier:
                group = next(iter(group_candidates))
                direction = "asc" if re.search(r"\b(lowest|fewest|least)\b", text) else "desc"
                return {"operation": "top_n", "group_by": [group], "metrics": [
                    {"function": "count_distinct", "column": identifier, "alias": "employee_count"}],
                        "sort_by": "metric_1", "sort_direction": direction, "limit": 1,
                        "chart_type": "table"}

        if (AnalystNodes._is_employee_count_request(text) and requested_group
                and not re.search(r"\b(average|avg|mean|sum|salary|income|compare|top|rank|percentages?|percent)\b", text)):
            if not identifier:
                return None
            ranked = bool(re.search(r"\b(which|highest|lowest|most|fewest|least|top\s+\d+|rank|ranking)\b", text))
            requested_limit = re.search(r"\btop\s+(\d+)\b", text)
            return {
                "operation": "top_n" if ranked else "group_by", "group_by": [requested_group],
                "metrics": [{"function": "count_distinct", "column": identifier, "alias": "employee_count"}],
                "sort_by": "metric_1" if ranked else None,
                "sort_direction": "asc" if re.search(r"\b(lowest|fewest|least)\b", text) and not re.search(r"\b(highest|most)\b", text) else "desc",
                "limit": int(requested_limit.group(1)) if requested_limit else (1 if ranked else None),
                "chart_type": "bar",
            }

        if (requested_group and identifier and re.search(r"\b(percentages?|percent|share|proportion)\b", text)
                and re.search(r"\b(employee|employees|people|staff|workers)\b", text)):
            return {"operation": "group_by", "group_by": [requested_group], "metrics": [
                {"function": "count_distinct", "column": identifier, "alias": "employee_count"},
                {"function": "count_distinct", "column": identifier, "alias": "denominator_count"},
                {"function": "percentage", "numerator": "metric_1", "denominator": "metric_2",
                 "denominator_scope": "selected_batch", "alias": "percent_of_employees"},
            ], "chart_type": "bar"}

        # Category distributions count people only when an unambiguous person
        # identifier exists; otherwise the request remains an honest record
        # distribution in the general planner.
        if identifier and re.search(r"\b(distribution|breakdown|by gender|employment-status distribution)\b", text):
            dimension_matches = set()
            for name in available:
                compact_name = re.sub(r"[^a-z0-9]+", "", name)
                if compact_name and compact_name in re.sub(r"[^a-z0-9]+", "", text):
                    dimension_matches.add(name)
            for mapping in mappings:
                physical = str(mapping.get("column_name", "")).casefold()
                labels = [mapping.get("semantic_name", ""), *mapping.get("aliases", [])]
                if physical in available and any(
                    str(label).strip() and re.search(rf"\b{re.escape(str(label).strip().casefold())}\b", text)
                    for label in labels
                ):
                    dimension_matches.add(physical)
            dimension_matches.discard(identifier)
            if len(dimension_matches) == 1:
                dimension = next(iter(dimension_matches))
                return {"operation": "group_by", "group_by": [dimension], "metrics": [
                    {"function": "count_distinct", "column": identifier, "alias": "employee_count"},
                ], "chart_type": "bar"}

        attendance_request = bool(re.search(r"\battendance (?:percentages?|rates?)\b", text))
        if attendance_request:
            attendance_column = resolve(
                {"attendance", "attendancedays", "daysattended", "dayspresent", "presentdays"},
                lambda name: any(term in name for term in ("attendance", "attended", "presentdays")),
            )
            working_column = resolve(
                {"workingdays", "scheduledworkdays", "scheduleddays", "workdays", "availableworkdays"},
                lambda name: any(term in name for term in ("workingdays", "scheduleddays", "workdays")),
            )
            if not attendance_column or not working_column:
                missing = []
                if not attendance_column:
                    missing.append("a numeric attended/present-days column")
                if not working_column:
                    missing.append("a numeric scheduled/working-days denominator")
                return {"operation": "clarify", "clarification": (
                    "I cannot calculate attendance percentage because this batch is missing "
                    + " and ".join(missing) + ". Please upload or identify those fields; I will not substitute attendance statistics."
                )}
            attendance_types = {str(value).upper() for item in columns
                                if str(item["name"]).casefold() == attendance_column
                                for value in item.get("stored_types", [])}
            working_types = {str(value).upper() for item in columns
                             if str(item["name"]).casefold() == working_column
                             for value in item.get("stored_types", [])}
            if not attendance_types.intersection(numeric_types) or not working_types.intersection(numeric_types):
                return {"operation": "clarify", "clarification":
                        "Attendance percentage requires numeric attended-days and working-days columns; the discovered fields do not meet that requirement."}
            metrics = [
                {"function": "sum", "column": attendance_column, "alias": "attended_days"},
                {"function": "sum", "column": working_column, "alias": "working_days"},
                {"function": "percentage", "numerator": "metric_1", "denominator": "metric_2",
                 "alias": "attendance_percentage"},
            ]
            return {"operation": "group_by" if requested_group else "aggregate",
                    "group_by": [requested_group] if requested_group else [], "metrics": metrics,
                    "chart_type": "bar" if requested_group else "table"}

        if (re.search(r"\b(monthly|by month|which month)\b", text)
                and re.search(r"\b(joinings?|hiring|hires?|joined)\b", text)):
            hire_date = resolve(
                {"hiredate", "joiningdate", "startdate", "employmentstartdate"},
                lambda name: any(term in name for term in ("hiredate", "joiningdate", "startdate")),
            )
            if not hire_date or not identifier:
                return {"operation": "clarify", "clarification":
                        "Monthly employee joinings require a discovered hire/joining date and unique employee identifier."}
            ranked = bool(re.search(r"\bwhich month\b.*\b(highest|most)\b", text))
            return {"operation": "date_trend", "columns": [hire_date], "metrics": [
                {"function": "count_distinct", "column": identifier, "alias": "employees_joined"}],
                    "date_granularity": "month", "chart_type": "line",
                    **({"sort_by": "metric_1", "sort_direction": "desc", "include_ties": True} if ranked else {})}

        if re.search(r"\b(headcount.*over time|over time.*headcount|workforce trend)\b", text):
            return {"operation": "clarify", "clarification":
                    "Headcount history needs dated workforce snapshots or both hire and termination effective dates. Hire dates alone show joinings, not historical headcount."}

        absence_threshold = re.search(
            r"\b(?:more than|greater than|above|over|at least|less than|below|under|at most)\s+(\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:days?\s+of\s+)?(?:absences?|absence days?|leave days?)\b",
            text,
        )
        if absence_threshold and identifier:
            absence_column = resolve(
                {"absence", "absences", "absencedays", "leave", "leavedays", "daysabsent"},
                lambda name: any(term in name for term in ("absence", "leavedays", "daysabsent")),
            )
            if not absence_column:
                return {"operation": "clarify", "clarification":
                        "This batch has no unambiguous numeric absence/leave-days column to filter."}
            comparison = absence_threshold.group(0)
            operator = "gte" if comparison.startswith("at least") else "lte" if comparison.startswith("at most") else (
                "gt" if any(comparison.startswith(word) for word in ("more than", "greater than", "above", "over")) else "lt"
            )
            numeric_words = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                             "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
            threshold = numeric_words.get(absence_threshold.group(1), absence_threshold.group(1))
            if re.search(r"\b(?:which|list|show)\s+employees?\b", text):
                return {"operation": "records", "columns": [identifier, absence_column],
                        "filters": [{"column": absence_column, "operator": operator, "value": threshold}],
                        "chart_type": "table"}
            return {"operation": "aggregate", "metrics": [
                {"function": "count_distinct", "column": identifier, "alias": "employee_count"}],
                    "filters": [{"column": absence_column, "operator": operator,
                                 "value": threshold}]}

        if (AnalystNodes._is_employee_count_request(text)
                and not AnalystNodes._has_explicit_count_scope(text)
                and not re.search(
                    r"\b(by|per|each|across|between|top|rank|ranking|highest|lowest|most|fewest|where|with)\b",
                    text,
                )):
            identifier = resolve(
                {"employeeid", "employeenumber", "employeeidentifier", "staffid", "staffnumber",
                 "staffidentifier", "workerid", "workernumber", "workeridentifier"},
                lambda name: any(token in name for token in ("employee", "staff", "worker"))
                and any(name.endswith(token) for token in ("id", "number", "no", "identifier", "code")),
            )
            if identifier:
                return {"operation": "aggregate", "metrics": [
                    {"function": "count_distinct", "column": identifier, "alias": "employee_count"},
                ]}
            if str(context.get("dataset_type", "")).casefold() in {"employee", "employees", "hr"}:
                return {"operation": "aggregate", "metrics": [
                    {"function": "count", "column": None, "alias": "employee_records"},
                ]}
            return None

        if re.search(r"\b(avg|average|mean)\b", text) and re.search(r"\bage\b", text):
            age = resolve({"age", "employeeage", "personage"},
                          lambda name: name == "age" or name.endswith("age"))
            if age:
                return {"operation": "aggregate", "metrics": [
                    {"function": "avg", "column": age, "alias": "average_age"},
                ]}

        if (re.search(r"\b(avg|average|mean)\b", text)
                and re.search(r"\b(salary|income|pay|compensation)\b", text)
                and re.search(r"\b(by|per|each|every|across|department|division|team)\b", text)):
            department = resolve(
                {"department", "division", "team", "businessunit", "organizationalunit"},
                lambda name: any(term in name for term in ("department", "division", "team", "businessunit")),
            )
            salary = resolve(
                {"salary", "income", "pay", "compensation", "earnings", "wage"},
                lambda name: any(term in name for term in ("salary", "income", "pay", "compensation", "earnings", "wage")),
            )
            if department and salary:
                identifier = resolve(
                    {"employeeid", "employeenumber", "employeeidentifier", "staffid", "workerid", "personid"},
                    lambda name: re.search(r"(?:^|_)(?:employee|person|staff|worker)[_-]?(?:id|identifier|number|no|key)$", name, re.I) is not None,
                )
                metrics = (
                    [{"function": "count_distinct", "column": identifier, "alias": "employee_count"}]
                    if identifier else
                    [{"function": "count", "column": None, "alias": "employee_count"}]
                )
                metrics.append({"function": "avg", "column": salary, "alias": "average_salary"})
                return {
                    "operation": "group_by",
                    "group_by": [department],
                    "metrics": metrics,
                    "sort_by": None,
                    "sort_direction": "desc",
                    "chart_type": "bar",
                }

        if re.search(r"\b(how many|number of|count|distinct)\b", text) and re.search(
                r"\b(departments?|divisions?|teams?|business units?)\b", text):
            category = resolve({"department", "division", "team", "businessunit"},
                               lambda name: any(token in name for token in
                                                ("department", "division", "team", "businessunit")))
            if category:
                return {"operation": "aggregate", "metrics": [
                    {"function": "count_distinct", "column": category, "alias": "distinct_groups"},
                ]}
        return None

    @staticmethod
    def _general_schema_plan(question: str, context: dict[str, Any]) -> dict[str, Any] | None:
        """Compile clear analytics from this batch's schema and mappings.

        This is a deliberately conservative planner fallback, not a question
        catalog: it resolves fields only from the current discovered schema or
        that batch's validated semantic mappings. Ambiguous field matches are
        left for the LLM planner or a clarification; this function never emits
        SQL and all plans still pass the normal plan validator and fixed SQL
        templates.
        """
        raw_question = " ".join(str(question or "").split())
        text = raw_question.casefold()
        schema = [item for item in context.get("columns", [])
                  if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"].strip()]
        if not schema:
            return None
        names = [str(item["name"]) for item in schema]
        by_name = {name.casefold(): item for name, item in zip(names, schema)}
        mappings_by_column: dict[str, list[str]] = {}
        for mapping in context.get("semantic_mappings", []) or []:
            if not isinstance(mapping, dict):
                continue
            physical = str(mapping.get("column_name", ""))
            if physical.casefold() not in by_name:
                continue
            labels = [mapping.get("semantic_name", ""), *(mapping.get("aliases", []) or [])]
            mappings_by_column.setdefault(physical.casefold(), []).extend(
                str(label).strip() for label in labels if str(label).strip()
            )

        def norm(value: str) -> str:
            return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()

        # Match physical names exactly (normalizing underscores) and semantic
        # aliases as phrases. Single physical name tokens are allowed only for
        # dimension resolution after a grouping connector, never for metrics.
        aliases: dict[str, set[str]] = {}
        for name in names:
            candidates = {name, name.replace("_", " "), name.replace("-", " ")}
            candidates.update(mappings_by_column.get(name.casefold(), []))
            aliases[name.casefold()] = {norm(value) for value in candidates if norm(value)}

        def phrase_present(phrase: str, haystack: str = text) -> bool:
            escaped = re.escape(phrase).replace(r"\ ", r"[\s_-]+")
            return bool(re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", haystack, re.I))

        mentioned: set[str] = set()
        for name in names:
            if any(phrase_present(alias) for alias in aliases[name.casefold()]):
                mentioned.add(name)

        def type_names(name: str) -> set[str]:
            return {str(value).upper() for value in by_name[name.casefold()].get("stored_types", [])}

        numeric_types = {"INTEGER", "DECIMAL", "DOUBLE", "FLOAT", "NUMBER", "FIXED", "REAL", "NUMERIC"}
        date_types = {"DATE", "DATETIME", "TIMESTAMP", "TIMESTAMP_NTZ", "TIMESTAMP_TZ", "TIMESTAMP_LTZ"}
        textual_types = {"VARCHAR", "TEXT", "STRING", "BOOLEAN", "CHAR", "CHARACTER"}

        # Parse comparisons only when a discovered physical field or validated
        # alias appears immediately before an explicit comparison operator.
        filters: list[dict[str, Any]] = []
        comparison_patterns = (
            (r"(?:is not null|isn't null|has a value|is populated|is filled)", "not_null", None),
            (r"(?:is null|is missing|is blank|is empty|is not populated)", "is_null", None),
            (r"(?:greater than|more than|above|over|>)", "gt", r"-?\d+(?:\.\d+)?"),
            (r"(?:at least|no less than|>=)", "gte", r"-?\d+(?:\.\d+)?"),
            (r"(?:less than|below|under|<)", "lt", r"-?\d+(?:\.\d+)?"),
            (r"(?:at most|no more than|<=)", "lte", r"-?\d+(?:\.\d+)?"),
            (r"(?:is not|isn't|!=)", "ne", r"[\"']?[^,;.!?]+"),
            (r"(?:equals?|is|=)", "eq", r"[\"']?[^,;.!?]+"),
            (r"(?:contains?|includes?)", "contains", r"[\"']?[^,;.!?]+"),
        )
        field_aliases = []
        for name in names:
            for alias in aliases[name.casefold()]:
                # Whole multi-token alias only; the physical-name token path
                # below is restricted to group selection.
                if len(alias) >= 2:
                    field_aliases.append((alias, name))
        field_aliases.sort(key=lambda item: len(item[0]), reverse=True)
        consumed_spans: list[tuple[int, int]] = []
        for alias, name in field_aliases:
            escaped = re.escape(alias).replace(r"\ ", r"[\s_-]+")
            for match in re.finditer(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text, re.I):
                if any(match.start() < end and match.end() > start for start, end in consumed_spans):
                    continue
                tail = text[match.end():match.end() + 100].lstrip()
                for operator_pattern, operator, value_pattern in comparison_patterns:
                    op_match = re.match(rf"(?:{operator_pattern})(?![a-z])\s*", tail, re.I)
                    if not op_match:
                        continue
                    value = None
                    if value_pattern:
                        rest = tail[op_match.end():]
                        value_match = re.match(value_pattern, rest, re.I)
                        if not value_match:
                            continue
                        value = value_match.group(0).strip().strip("'\" ")
                        value = re.split(r"\s+(?:and|or|where|with)\s+", value, maxsplit=1, flags=re.I)[0].strip()
                        if not value:
                            continue
                    if operator in {"gt", "gte", "lt", "lte"} and not type_names(name).intersection(numeric_types):
                        # String-stored numerics are allowed by the executor's
                        # data profiling, but unknown types are left to model planning.
                        if not type_names(name).intersection({"VARCHAR", "TEXT", "STRING"}):
                            continue
                    filters.append({"column": name, "operator": operator, **({"value": value} if value is not None else {})})
                    consumed_spans.append((match.start(), match.end() + op_match.end()))
                    break
                if len(filters) == 3:
                    break
            if len(filters) == 3:
                break

        # Determine explicit grouping dimensions from the words following a
        # grouping connector. Partial physical-name tokens support fields such
        # as region_name when a user says "by region", but ambiguity is rejected.
        connector = re.search(
            r"\b(?:by|per|each|every|across|for\s+each|for\s+every)\b",
            text,
        )
        group_candidates: set[str] = set()
        if connector:
            tail = text[connector.end():]
            tail = re.split(r"\b(?:where|with)\b", tail, maxsplit=1)[0]
            exact_groups: set[str] = set()
            for name in names:
                # A field named as a metric before "by" isn't a group; it is
                # selected only if its physical name/alias appears afterward.
                if any(phrase_present(alias, tail) for alias in aliases[name.casefold()]):
                    exact_groups.add(name)
            if exact_groups:
                group_candidates = exact_groups
            else:
                token_matches: dict[str, set[str]] = {}
                for name in names:
                    for token in [token for token in norm(name).split() if len(token) > 2]:
                        if re.search(rf"(?<![a-z0-9]){re.escape(token)}s?(?![a-z0-9])", tail, re.I):
                            token_matches.setdefault(token, set()).add(name)
                ambiguous = any(len(candidates) > 1 for candidates in token_matches.values())
                if ambiguous:
                    return None
                for candidates in token_matches.values():
                    group_candidates.update(candidates)
        else:
            # Questions phrased as "which region has the highest ..." name
            # the grouping field before the metric instead of after "by".
            which = re.search(r"\bwhich\s+(.{1,80}?)\s+(?:has|have|shows|show|is|are)\b", text)
            if which:
                phrase = norm(which.group(1))
                exact = {
                    name for name in names
                    if any(alias == phrase or phrase_present(alias, phrase)
                           for alias in aliases[name.casefold()])
                }
                if not exact:
                    tokens = [token for token in phrase.split() if len(token) > 2]
                    token_candidates = {
                        name for name in names
                        if any(token in norm(name).split() for token in tokens)
                    }
                    if len(token_candidates) == 1:
                        exact = token_candidates
                group_candidates = exact
        # A numeric field named after the requested measure belongs to the
        # metric, not the grouping dimensions (for example, "orders by net
        # sales"). Numeric group keys remain available to the LLM planner,
        # which can express that intent explicitly.
        group_candidates = {
            name for name in group_candidates
            if not type_names(name).intersection(numeric_types)
            or any(re.search(r"\b(?:category|dimension|group|band|code)\b", label, re.I)
                   for label in mappings_by_column.get(name.casefold(), []))
        }
        # A second grouping field can be joined by "and"; fail closed if the
        # question names more groups than the SQL templates allow.
        if len(group_candidates) > 2:
            return None
        groups = [name for name in names if name in group_candidates]
        group = groups[0] if groups else None

        # Find aggregation semantics and an unambiguous mentioned metric. Do
        # not infer SUM merely because a dataset contains a numeric field.
        metric_functions: list[str] = []
        function_patterns = (
            ("avg", r"\b(?:average|avg|mean)\b"),
            ("median", r"\bmedian\b"),
            ("sum", r"\bsum\b"),
            ("min", r"\b(?:minimum|min)\b"),
            ("max", r"\b(?:maximum|max)\b"),
            ("stddev", r"\b(?:standard deviation|stddev)\b"),
        )
        for function, pattern in function_patterns:
            if re.search(pattern, text, re.I):
                metric_functions.append(function)
        metric_mentions = [name for name in names if name in mentioned and name != group]
        numeric_mentions = [name for name in metric_mentions
                            if type_names(name).intersection(numeric_types | {"VARCHAR", "TEXT", "STRING"})]

        asks_count = bool(re.search(r"\b(?:how many|count|number of|count of|frequency|distribution)\b", text))
        mentions_rows = bool(re.search(r"\b(?:records?|rows?|source data|uploaded data|entries)\b", text))
        entity_requested = bool(re.search(
            r"\b(?:employees?|workers?|staff|people|persons?|students?|customers?|orders?|products?|transactions?|accounts?)\b",
            text,
        )) or bool(context.get("dataset_type") and re.search(
            rf"\b{re.escape(str(context.get('dataset_type')).casefold().rstrip('s'))}s?\b", text,
        ))
        if (not mentions_rows and re.search(r"\btotal\b", text) and numeric_mentions
                and not re.search(
                    r"\b(?:total employees?|total people|total students?|total customers?|"
                    r"employee count|record count|row count|number of (?:employees?|people|students?|customers?))\b",
                    text,
                )):
            metric_functions.append("sum")
        asks_distinct = bool(re.search(r"\b(?:distinct|unique|different)\b", text))
        ranking = bool(re.search(r"\b(?:rank|ranking|top|bottom|highest|lowest|most|fewest|least)\b", text))
        if not metric_functions and numeric_mentions and ranking:
            if re.search(r"\b(?:highest|most|top)\b", text):
                metric_functions = ["max"]
            elif re.search(r"\b(?:lowest|least|bottom)\b", text):
                metric_functions = ["min"]
        top_match = re.search(
            r"\b(?:top|bottom|first|last)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", text,
        )
        number_words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
        limit = None
        if top_match:
            token = top_match.group(1)
            limit = min(int(token) if token.isdigit() else number_words[token], 100)
        direction = "asc" if re.search(r"\b(?:bottom|lowest|least|fewest|ascending|lowest first)\b", text) else "desc"
        chart = "bar" if re.search(r"\bbar\s+chart\b", text) else "line" if re.search(r"\bline\s+chart\b", text) else "pie" if re.search(r"\bpie\s+chart\b", text) else "auto"

        # Explicit top/bottom entity requests return rows, not a MAX/MIN scalar.
        # Dataset type and identifier mappings help recognize less common row
        # labels without selecting a fixed physical table or column.
        dataset_type = str(context.get("dataset_type", "")).casefold().rstrip("s")
        entity_terms = {"record", "row", "employee", "worker", "staff", "person", "student",
                        "customer", "order", "product", "transaction", "account", dataset_type}
        has_entity = any(re.search(rf"\b{re.escape(term)}s?\b", text, re.I)
                         for term in entity_terms if term)
        if top_match and not group and len(numeric_mentions) == 1 and has_entity:
            sort_column = numeric_mentions[0]
            return AnalysisPlan(
                operation="records", columns=names, filters=filters,
                sort_by=sort_column, sort_direction=direction, sort_kind="auto",
                limit=limit, chart_type="table" if chart == "auto" else chart,
            ).model_dump(exclude_none=True)

        # Handle clear numeric summaries and grouped/distribution queries.
        if metric_functions:
            if len(numeric_mentions) != 1:
                return None
            metrics = [{"function": function, "column": numeric_mentions[0]} for function in metric_functions[:3]]
            if (group and "avg" in metric_functions
                    and len(metrics) < 3
                    and not ranking
                    and re.search(r"\b(?:by|per|each|every|across)\b", text)
                    and any(re.search(r"\b(salary|income|pay|compensation|earnings|wage)\b", label, re.I)
                            for label in aliases[numeric_mentions[0].casefold()])):
                identifier_candidates = [
                    name for name in names
                    if re.search(r"(?:^|_)(?:employee|person|staff|worker|customer|student)[_-]?(?:id|identifier|number|no|key)$", name, re.I)
                ]
                if not identifier_candidates:
                    identifier_candidates = [
                        name for name in names
                        if re.fullmatch(r"[a-z][a-z0-9_]*(?:id|identifier|number|no|key)", name, re.I)
                    ]
                if len(identifier_candidates) == 1:
                    metrics = [
                        {"function": "count_distinct", "column": identifier_candidates[0], "alias": "employee_count"},
                        *metrics,
                    ]
                else:
                    metrics = [{"function": "count", "column": None, "alias": "employee_count"}, *metrics]
            operation = "top_n" if group and ranking else "group_by" if group else "aggregate"
            sort_by = "metric_1" if group and ranking else None
            return AnalysisPlan(
                operation=operation, group_by=groups,
                metrics=metrics, filters=filters, sort_by=sort_by,
                sort_direction=direction, limit=limit or (1 if group and ranking and re.search(r"\bwhich\b", text) else None),
                chart_type=chart,
            ).model_dump(exclude_none=True)

        # Count rows/people or produce categorical frequencies. Employee/entity
        # identifiers are selected only from explicit semantic mappings or a
        # unique identifier-shaped physical field.
        if asks_count or re.search(r"\b(?:employee|people|person|customer|student|order|record) distribution\b", text):
            id_candidates = [name for name in names if re.search(r"(?:^|[ _-])(?:id|identifier|key|number|no)$", name, re.I)]
            id_candidates.extend(name for name, labels in mappings_by_column.items()
                                 if any(re.search(r"\b(?:identifier|record key|employee id|person id|customer id|student id)\b", label, re.I)
                                        for label in labels))
            id_candidates = list(dict.fromkeys(name for name in id_candidates if name.casefold() in by_name))
            metric_column = id_candidates[0] if len(id_candidates) == 1 and entity_requested and not mentions_rows else None
            metric = {"function": "count_distinct" if metric_column and re.search(r"\b(?:employee|people|person|customer|student)\b", text) else "count",
                      "column": metric_column if metric_column and not mentions_rows else None}
            if not group and re.search(r"\b(?:distribution|breakdown|frequency)\b", text):
                categorical_mentions = [name for name in mentioned
                                        if not type_names(name).intersection(numeric_types)]
                if len(categorical_mentions) == 1:
                    groups = [categorical_mentions[0]]
                    group = groups[0]
            if group:
                return AnalysisPlan(
                    operation="top_n" if ranking else "group_by", group_by=groups,
                    metrics=[metric], filters=filters,
                    sort_by="metric_1" if ranking else None, sort_direction=direction,
                    limit=limit or (1 if ranking and re.search(r"\bwhich\b", text) else None), chart_type=chart,
                ).model_dump(exclude_none=True)
            if asks_distinct and len(metric_mentions) == 1:
                return AnalysisPlan(operation="aggregate", metrics=[{"function": "count_distinct", "column": metric_mentions[0]}], filters=filters).model_dump(exclude_none=True)
            if not filters and re.search(
                r"\b(between|born|after|before|since|in\s+\d{4}|active|inactive|resigned|earning|above|below|greater than|less than|more than|top\s+\d+|bottom\s+\d+)\b",
                text,
            ):
                return None
            if mentions_rows or metric_column or (entity_requested and not mentions_rows) or re.search(
                r"\b(?:total|all)\s+(?:records?|rows?|employees?|people|students?|customers?)\b", text,
            ):
                return AnalysisPlan(operation="aggregate", metrics=[metric], filters=filters).model_dump(exclude_none=True)

        # Categorical distribution is a grouped count and must name exactly one
        # category; numeric fields are not silently treated as categories.
        if group and re.search(r"\b(?:distribution|breakdown|frequency|count|how many|number of)\b", text):
            return AnalysisPlan(
                operation="group_by", group_by=groups, metrics=[{"function": "count", "column": None}],
                filters=filters, chart_type=chart,
            ).model_dump(exclude_none=True)

        # A filtered record request returns selected-schema fields and lets the
        # safe executor bind values and apply its explicit result cap contract.
        record_request = bool(re.search(r"\b(?:show|list|find|display|return|retrieve)\b", text))
        if filters and (record_request or re.search(r"\b(?:record|row|detail)s?\b", text)):
            return AnalysisPlan(operation="records", columns=names, filters=filters,
                                limit=limit).model_dump(exclude_none=True)

        return None

    @staticmethod
    def _select_schema_fallback(question: str, legacy: dict[str, Any] | None,
                                general: dict[str, Any] | None) -> dict[str, Any] | None:
        """Prefer the generic compiler only when it resolves fields the legacy
        plan missed or avoids a provably wrong metric for an explicit row count.
        Existing verified HR repair behavior remains the default otherwise.
        """
        text = re.sub(r"\s+", " ", (question or "").casefold())
        # A scalar aggregation must not group by the measure itself. ONLY prefer
        # a scalar plan when the user did NOT ask to group by any dimension.
        if (general and general.get("operation") == "aggregate"
                and not general.get("group_by")
                and re.search(r"\b(average|avg|mean|sum|total|minimum|maximum|median)\b", text)
                and not re.search(r"\b(by|per|each|every|across|which|rank|ranking|top|bottom|compare|comparison|between)\b", text)):
            return general
        if (general and general.get("operation") == "aggregate"
                and legacy and legacy.get("group_by")):
            return legacy
        if general is None:
            return legacy
        if legacy is None:
            return general
        if general.get("filters") and not legacy.get("filters"):
            return general
        if general.get("group_by") and general.get("group_by") != legacy.get("group_by"):
            return general
        explicit_row_count = bool(re.search(r"\b(?:records?|rows?|source data|uploaded data|entries)\b", text))
        general_metrics = general.get("metrics") or []
        legacy_metrics = legacy.get("metrics") or []
        if explicit_row_count and general_metrics and legacy_metrics:
            if general_metrics[0].get("function") == "count" and legacy_metrics[0].get("function") != "count":
                return general
        return legacy

    @staticmethod
    def _is_clearly_unrelated_question(question: str, context: dict[str, Any]) -> bool:
        text = re.sub(r"\s+", " ", (question or "").strip().lower())
        if not text:
            return False
        schema_tokens = {
            part
            for col in context.get("columns", [])
            for part in re.split(r"[^a-z0-9]+", str(col.get("name", "")).lower())
            if len(part) >= 3
        }
        hr_terms = {
            "employee", "employees", "staff", "workforce", "headcount", "salary", "salaries",
            "compensation", "pay", "department", "departments", "location", "locations",
            "hire", "hired", "hiring", "attrition", "turnover", "attendance", "leave",
            "training", "satisfaction", "manager", "status", "active", "inactive",
            "dataset", "upload", "batch", "column", "columns", "row", "rows", "record",
            "records", "duplicate", "duplicates", "missing", "invalid", "quality",
            "bronze", "silver", "gold", "snowflake",
        }
        q_tokens = set(re.findall(r"[a-z0-9]+", text))
        if q_tokens & (schema_tokens | hr_terms):
            return False
        return bool(re.search(
            r"\b(write a poem|tell me a joke|prime minister|president of|what is python|what is java|capital of|weather in|recipe for|translate)\b",
            text,
        ))

    @staticmethod
    def _dynamic_unavailable(reason: str = "") -> dict[str, Any]:
        detail = f" ({reason})" if reason else ""
        answer = (
            f"Dynamic analysis is currently unavailable because the AI planner could not complete this request{detail}. "
            "I did not run a fallback analysis that could answer a different question. Check the backend AI provider logs and retry."
        )
        return {"error_code": "DYNAMIC_ANALYSIS_UNAVAILABLE", "error_message": answer,
                "model_status": "unavailable"}

    @staticmethod
    def _is_contextual_followup(question: str) -> bool:
        text = re.sub(r"\s+", " ", (question or "").strip().lower())
        if bool(re.search(
            r"^(?:(?:and|also|now|then)\s+)?(?:sort\s+(?:it|that|those|them|the results?)|"
            r"order\s+(?:it|that|those|them)|show\s+(?:only|just|me\s+the\s+bottom|me\s+the\s+top|the\s+bottom|the\s+top)|keep\s+only|"
            r"why\s+(?:is|was)\s+(?:this|that|it)|explain\s+(?:this|that|it)|"
            r"filter\s+(?:it|that|those|them)|break\s+(?:it|that)\s+down|"
            r"compare\s+(?:it|that|those|them)|what\s+about|how\s+about|same\s+(?:for|by)|instead\s+of|"
            r"by\s+(?:department|location|role|gender|status)|for\s+(?:department|location|sales|it|hr|finance)|"
            r"show\s+more|the same analysis|which\s+[a-z][a-z0-9 _-]{0,50}?\s+"
            r"(?:has|have|is|are)\s+(?:the\s+)?(?:highest|lowest|most|least))\b", text,
        )) and not re.search(r"\b(?:most recently hired|latest hire|newest hire)\b", text):
            return True
        return False

    @staticmethod
    def _ambiguous_count_clarification(question: str, context: dict[str, Any]) -> str | None:
        """Clarify bare counts of dimension values instead of guessing rows vs distinct values."""
        text = re.sub(r"[^a-z0-9]+", " ", (question or "").lower()).strip()
        if not re.search(r"\b(how many|number of|count of|total number of)\b", text):
            return None
        if re.search(r"\b(different|distinct|unique|populated|non ?null|filled|employees?|records?|rows?)\b", text):
            return None
        schema_columns = context.get("columns", [])
        mentioned = [str(item.get("name", "")).lower() for item in schema_columns
                     if isinstance(item, dict) and item.get("name")]
        target = next((name for name in mentioned
                       if re.sub(r"[^a-z0-9]+", " ", name).strip() in text), None)
        item = next((item for item in schema_columns if isinstance(item, dict)
                     and str(item.get("name", "")).lower() == target), {})
        types = {str(value).upper() for value in item.get("stored_types", [])}
        if target and (not types or types.intersection({"VARCHAR", "TEXT", "STRING", "BOOLEAN"})):
            display = target.replace("_", " ")
            return (f"Do you mean the number of records with a {display}, or the number of distinct {display} values?")
        return None

    @staticmethod
    def _explicit_record_lookup(question: str, context: dict[str, Any]) -> dict[str, Any] | None:
        """Build a safe projection/filter plan for an explicit identifier lookup."""
        text = question or ""
        if not re.search(r"\b(show|display|list|find|what is|give me|return)\b", text, re.I):
            return None
        columns = context.get("columns", [])
        names = [str(item.get("name", "")) for item in columns
                 if isinstance(item, dict) and item.get("name")]
        canonical = lambda value: re.sub(r"[^a-z0-9]+", "", value.lower())
        semantic_identifiers = set()
        for mapping in context.get("semantic_mappings", []):
            labels = [mapping.get("semantic_name", ""), *mapping.get("aliases", [])]
            if any(re.search(r"\b(id|identifier|record key|reference number)\b", str(label), re.I)
                   for label in labels):
                semantic_identifiers.add(mapping.get("column_name"))
        id_candidates = [name for name in names if name in semantic_identifiers or
                         (re.search(r"(?:^|_)(?:id|identifier|number|no|key|code)$", name, re.I)
                          and not re.search(r"(?:^|_)(?:age|year|month|day|count|amount|rate)$", name, re.I))]
        # Prefer explicit primary employee/person identifier mentioned directly in the question.
        explicit_id_matches = [name for name in id_candidates if re.search(rf"\b{re.escape(name)}\b", text, re.I)]
        if len(explicit_id_matches) == 1:
            id_candidates = explicit_id_matches
        if len(id_candidates) != 1:
            return None
        identifier = id_candidates[0]
        labels = [identifier.replace("_", " ")]
        base_labels = []
        identifier_parts = identifier.replace("-", "_").split("_")
        if len(identifier_parts) > 1 and identifier_parts[-1] in {"id", "identifier", "number", "no", "key", "code"}:
            base_labels.append(identifier_parts[0])
        for mapping in context.get("semantic_mappings", []):
            if mapping.get("column_name") == identifier:
                labels.extend([mapping.get("semantic_name", ""), *mapping.get("aliases", [])])
        aliases = sorted({str(label).strip() for label in labels if str(label).strip()}, key=len, reverse=True)
        pattern = r"(?:" + "|".join(re.escape(label) for label in aliases) + r")"
        match = re.search(rf"\b{pattern}\b[\s:=#-]*(?:is\s+|equals?\s+)?([A-Za-z0-9_-]+)\b", text, re.I)
        if not match:
            # Handle phrasing like "for employee_id 2070" or "employee 2070".
            match = re.search(rf"\b{re.escape(identifier)}\s+([A-Za-z0-9_-]+)\b", text, re.I)
        if not match and base_labels:
            base_pattern = r"(?:" + "|".join(re.escape(label) for label in base_labels) + r")"
            match = re.search(rf"\b{base_pattern}\s+(\d+)\b", text, re.I)
        if not match:
            return None
        output_columns = [name for name in names
                          if canonical(name) and len(canonical(name)) >= 3
                          and canonical(name) in canonical(text)
                          and name != id_candidates[0]]
        if re.search(r"\b(all|every|full)\s+(?:available\s+)?(?:fields|columns|details|information)\b", text, re.I):
            output_columns = list(names)
        if re.search(r"\b(?:employee|staff|worker|person)\s+(?:details?|information|record)\b", text, re.I):
            output_columns = list(names)
        if not output_columns:
            # Only treat the request as a lookup when a schema field was named.
            # This avoids guessing which columns to return.
            return None
        # The identifier is the lookup key and is useful evidence alongside the
        # requested fields; keep it in the result without treating it as a metric.
        if id_candidates[0] not in output_columns:
            output_columns.insert(0, id_candidates[0])
        return AnalysisPlan(
            operation="records",
            columns=output_columns,
            filters=[PlanFilter(column=identifier, operator="eq", value=match.group(1))],
            limit=None,
        ).model_dump(exclude_none=True)

    @staticmethod
    def _deterministic_record_filter_plan(question: str, context: dict[str, Any]) -> dict[str, Any] | None:
        """Compile clear record filters from the selected schema without an LLM.

        This intentionally handles only unambiguous filters. The regular plan
        validator and fixed Snowflake templates still validate every field,
        operator, value type, batch and row limit before execution.
        """
        text = re.sub(r"\s+", " ", (question or "").strip())
        low = text.casefold()
        if not re.search(r"\b(show|display|list|find|return)\b", low):
            return None
        if re.search(r"\b(how many|count|number of|total number|average|avg|mean|sum|median|percentage|distribution|each|every)\b", low):
            return None
        columns = [item for item in context.get("columns", [])
                   if isinstance(item, dict) and item.get("name")]
        names = [str(item["name"]).casefold() for item in columns]
        if not names:
            return None
        compact = lambda value: re.sub(r"[^a-z0-9]+", "", str(value).casefold())
        compact_question = compact(low)
        mappings = [item for item in context.get("semantic_mappings", [])
                    if isinstance(item, dict) and str(item.get("column_name", "")).casefold() in names]

        aliases = {
            "location": {"location", "worklocation", "officelocation", "city", "site", "workplace"},
            "department": {"department", "division", "team", "businessunit", "organizationalunit"},
            "salary": {"salary", "pay", "income", "compensation", "earnings", "wage", "remuneration"},
            "employment_status": {"employmentstatus", "status", "workstatus"},
            "job_satisfaction": {"jobsatisfaction", "satisfactionscore"},
            "experience": {"experience", "workexperience", "totalexperience", "totalworkingyears", "workingyears", "yearsofexperience", "tenure", "serviceyears"},
            "attendance": {"attendance", "attendancedays", "presence"},
            "leave_days": {"leavedays", "leave", "absence", "absencedays"},
            "hire_date": {"hiredate", "joiningdate", "startdate", "employmentstartdate"},
            "date_of_birth": {"dateofbirth", "dob", "birthdate"},
            "manager_id": {"managerid", "manageridentifier", "supervisorid"},
        }

        def resolve(concept: str) -> str | None:
            terms = aliases.get(concept, {compact(concept)})
            matches = set()
            for item in mappings:
                labels = [item.get("semantic_name", ""), *item.get("aliases", [])]
                if any(compact(label) in terms for label in labels):
                    matches.add(str(item["column_name"]).casefold())
            if not matches:
                for name in names:
                    key = compact(name)
                    if any(key == term or key.endswith(term) or term.endswith(key) for term in terms if key and term):
                        matches.add(name)
            return next(iter(matches)) if len(matches) == 1 else None

        # Capture multiple simple AND/OR natural-language predicates safely.
        filters: list[dict[str, Any]] = []
        filter_logic = "and"
        concept = None
        value: str | None = None
        operator = "eq"

        # Handle "whose <col> is <val1> or <val2>" (e.g. "whose department is IT or Finance").
        or_match = re.search(
            r"\b(?:whose\s+)?([a-z][a-z0-9 _-]{1,40}?)\s+(?:is|=|equals?|in)\s+['\"]?([a-z0-9 _-]{1,30}?)['\"]?\s+or\s+['\"]?([a-z0-9 _-]{1,30}?)['\"]?(?:\s*[?.!,;]|$)",
            text, re.I,
        )
        if or_match:
            field_phrase = compact(or_match.group(1))
            v1 = or_match.group(2).strip().rstrip("?.!,;")
            v2 = or_match.group(3).strip().rstrip("?.!,;")
            target = next((n for n in names if compact(n) == field_phrase), None) or resolve(field_phrase)
            if target and v1 and v2:
                filters = [
                    {"column": target, "operator": "eq", "value": v1},
                    {"column": target, "operator": "eq", "value": v2},
                ]
                filter_logic = "or"

        missing = re.search(r"\b(?:whose\s+)?(.+?)\s+(?:is|are)\s+(?:missing|null|blank|empty)\b", low)
        if not filters and missing:
            phrase = missing.group(1)
            for candidate in aliases:
                if candidate.replace("_", " ") in phrase or candidate.replace("_", "") in compact(phrase):
                    concept = candidate
                    break
            explicit = [name for name in names if compact(name) in compact(phrase)]
            target = explicit[0] if len(explicit) == 1 else resolve(concept) if concept else None
            if target:
                filters.append({"column": target, "operator": "is_null"})

        # Collect location predicate if present alongside a numeric predicate (e.g. "working in Chennai with salary greater than 90000").
        loc_clause = re.search(
            r"\b(?:work|works|working|live|lives|located|based)\s+(?:in|at)\s+(?:the\s+)?([a-z][a-z0-9 _-]{0,40}?)(?=\s+\b(?:with|and|or|earning|having|salary|pay|income|where|sort|order)\b|[?.!,;]|$)",
            text, re.I,
        )
        if not filters and loc_clause:
            phrase = loc_clause.group(1).strip().rstrip("?.!")
            if re.search(r"\b(department|division|team|business unit)\b", phrase):
                concept = "department"
                val_loc = re.sub(r"\s+(?:department|division|team|business unit)s?$", "", phrase).strip()
            else:
                concept = "location"
                val_loc = phrase
            target = resolve(concept)
            if target and val_loc:
                filters.append({"column": target, "operator": "eq", "value": val_loc})

        # Capture numeric predicates with commas or English number words (e.g. "280,000", "ten").
        numeric_word_map = {
            "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
            "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
            "eleven": "11", "twelve": "12", "fifteen": "15", "twenty": "20",
            "twenty-five": "25", "twenty five": "25", "thirty": "30",
        }
        numeric_match = re.search(
            r"\b(greater than|more than|above|over|at least|less than|below|under|at most)\s+"
            r"(-?[\d,]+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty(?:[- ]five)?|thirty)\b",
            low,
        )
        if numeric_match:
            kw = numeric_match.group(1)
            raw_num = numeric_match.group(2).strip()
            value = numeric_word_map.get(raw_num, raw_num.replace(",", ""))
            before = low[:numeric_match.start()]
            after = low[numeric_match.end():]
            concept_patterns = (
                ("salary", r"\b(?:salary|salaries|earning|earnings|earn|pay|paid|income|compensation|wage|ctc|remuneration)\b"),
                ("experience", r"\b(?:experience|total[_ ]working[_ ]years|working[_ ]years|years[_ ]of[_ ]experience|tenure|service[_ ]years)\b"),
                ("job_satisfaction", r"\b(?:job[_ ]satisfaction|satisfaction)\b"),
                ("attendance", r"\b(?:attendance|attended[_ ]days|days[_ ]attended)\b"),
                ("leave_days", r"\b(?:leave[_ ]days|leaves?|absences?)\b"),
            )
            operator = "gte" if kw == "at least" else "lte" if kw == "at most" else (
                "gt" if kw in {"greater than", "more than", "above", "over"} else "lt"
            )
            for candidate, pat in concept_patterns:
                target = resolve(candidate)
                if target and (re.search(pat, before) or re.search(pat, after)):
                    filters.append({"column": target, "operator": operator, "value": value})
                    break

        # Capture leading status adjective or trailing "on leave" phrase.
        status_prefix = re.search(r"\b(active|inactive|resigned|contract|on leave)\s+(?:employees?|staff|workers?)\b", low)
        if not status_prefix:
            status_prefix = re.search(r"\b(?:employees?|staff|workers?|who(?:\s+are)?)\s+(on leave)\b", low)
        if status_prefix:
            status_col = resolve("employment_status")
            if status_col:
                filters.append({"column": status_col, "operator": "eq", "value": status_prefix.group(1)})

        # Capture "employees in <Department|Location>" (e.g., "employees in Finance earning above 80000", "active employees in Chennai").
        in_clause = re.search(
            r"\b(?:employees?|staff|workers?|people)\s+in\s+(?:the\s+)?([a-z][a-z0-9 _&-]{1,35}?)"
            r"(?=\s+\b(?:earning|with|who|and|or|where|whose|having|born|joined|hired)\b|[?.!,;]|$)",
            text, re.I,
        )
        if in_clause:
            phrase = in_clause.group(1).strip().rstrip("?.!")
            if re.match(r"^(?:each|every|all|any|which|this|that)\b", phrase, re.I):
                phrase = ""
            dept_keywords = {
                "finance", "human resources", "hr", "it", "it department", "information technology",
                "engineering", "marketing", "operations", "sales", "customer support", "r&d",
            }
            if re.search(r"\b(department|division|team|business unit)\b", phrase, re.I) or phrase.casefold() in dept_keywords:
                target = resolve("department")
                clean_val = re.sub(r"\s+(?:department|division|team|business unit)s?$", "", phrase, flags=re.I).strip()
            else:
                target = resolve("location")
                clean_val = phrase
            if target and clean_val and not any(f.get("column") == target for f in filters):
                filters.append({"column": target, "operator": "eq", "value": clean_val})

        if not filters:
            status_match = re.search(
                r"\b(?:employment\s+)?status\s+(?:is|equals?|=)\s+['\"]?([a-z][a-z0-9 _-]{0,40}?)"
                r"(?=\s+\b(?:and|or|where|with|sort|ordered|order)\b|[?.!,;]|$)",
                text, re.I,
            )
            if status_match:
                value = status_match.group(1).strip().rstrip("?.!")
                target = resolve("employment_status")
                if target and value:
                    filters.append({"column": target, "operator": "eq", "value": value})

        date_concept = "date_of_birth" if re.search(r"\b(born|birth|dob)\b", low) else "hire_date"
        date_match = re.search(r"\b(after|before)\s+(\d{4}-\d{2}-\d{2}|\d{4})\b", text, re.I)
        if date_match:
            target = resolve(date_concept)
            if target:
                prep = date_match.group(1).casefold()
                raw_d = date_match.group(2)
                if len(raw_d) == 4:
                    if prep == "after" and date_concept == "hire_date":
                        # Keep year-based hire filters aligned with the
                        # schema-grounded compiler's half-open year boundary.
                        bound_d = f"{int(raw_d) + 1}-01-01"
                    else:
                        bound_d = f"{raw_d}-12-31" if prep == "after" else f"{raw_d}-01-01"
                else:
                    bound_d = raw_d
                date_operator = (
                    "date_gte" if prep == "after" and len(raw_d) == 4 and date_concept == "hire_date"
                    else "date_gt" if prep == "after" else "date_lt"
                )
                filters.append({"column": target,
                                "operator": date_operator,
                                "value": bound_d})
        else:
            year_match = re.search(r"\bin\s+(\d{4})\b", text, re.I)
            if year_match and re.search(r"\b(?:hired|joined|hire|join|hires|joinings?|born|birth)\b", low):
                target = resolve(date_concept)
                if target:
                    year = int(year_match.group(1))
                    filters.extend([
                        {"column": target, "operator": "date_gte", "value": f"{year}-01-01"},
                        {"column": target, "operator": "date_lt", "value": f"{year + 1}-01-01"},
                    ])
                    filter_logic = "and"

        if not filters:
            equality = re.search(
                r"\b([a-z][a-z0-9 _-]{1,60}?)\s*(?:=|equals?|is)\s*['\"]?([a-z0-9_.-]+)",
                text, re.I,
            )
            if equality:
                field_phrase = equality.group(1).strip()
                explicit = [name for name in names if compact(name) == compact(field_phrase)]
                if len(explicit) == 1:
                    filters.append({"column": explicit[0], "operator": "eq", "value": equality.group(2)})

        if not filters or len(filters) > 3:
            return None

        # Return user-named fields when supplied; include employee_id & names on multi-filter HR record queries.
        projection = [name for name in names if compact(name) in compact_question]
        if not projection or re.search(r"\b(employee|staff|worker|person)\s+(?:details?|records?)\b", low) or len(filters) > 1:
            projection = names
        limit_match = re.search(r"\b(?:first|top)\s+(\d+)\b", low)
        limit = min(int(limit_match.group(1)), 100) if limit_match else None
        return AnalysisPlan(operation="records", columns=projection, filters=filters, filter_logic=filter_logic, limit=limit).model_dump(exclude_none=True)

    @staticmethod
    def _repairable_structured_plan(
        question: str, context: dict[str, Any], previous_plan: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Compile only unambiguous aggregate/frequency requests into schema-bound plans.

        It never creates answers or SQL, and every emitted column is resolved against
        the selected batch schema before the normal execution validator runs.
        """
        text = re.sub(r"[^a-z0-9]+", " ", (question or "").lower()).strip()
        compact = re.sub(r"[^a-z0-9]+", "", text)
        columns = [str(item.get("name", "")) for item in context.get("columns", [])
                   if isinstance(item, dict) and item.get("name")]
        canonical = lambda value: re.sub(r"[^a-z0-9]+", "", value.lower())

        def appears(name: str, in_text: str = compact) -> bool:
            key = canonical(name)
            return len(key) >= 3 and key in in_text

        named = [name for name in columns if appears(name)]
        schema_items = {str(item.get("name", "")).lower(): item for item in context.get("columns", [])
                        if isinstance(item, dict) and item.get("name")}

        def is_dimension(name: str) -> bool:
            item = schema_items.get(name.lower(), {})
            types = {str(value).upper() for value in item.get("stored_types", [])}
            textual = not types or bool(types.intersection({"VARCHAR", "TEXT", "STRING", "BOOLEAN"}))
            identifier = bool(re.search(r"(?:^|_)(?:id|key|code|number|no)$", name.lower()))
            return textual and not identifier

        def semantic_match(terms: set[str], physical_predicate=None) -> str | None:
            """Resolve a business concept only through this batch's schema/mappings."""
            mapped = []
            for mapping in context.get("semantic_mappings", []):
                if mapping.get("column_name") not in columns:
                    continue
                labels = [mapping.get("semantic_name", ""), *mapping.get("aliases", [])]
                normalized = {canonical(str(label)) for label in labels}
                if normalized.intersection(terms):
                    mapped.append(mapping["column_name"])
            mapped = list(dict.fromkeys(mapped))
            if mapped:
                return mapped[0] if len(mapped) == 1 else None
            matches = []
            if physical_predicate:
                matches.extend(name for name in columns if physical_predicate(canonical(name)))
            matches = list(dict.fromkeys(matches))
            return matches[0] if len(matches) == 1 else None

        equality = re.search(
            r"\b(?:where|with)\s+([a-z][a-z0-9 _-]{0,80}?)\s*(?:=|equals?|is)\s*['\"]?([a-z0-9_.-]+)",
            question or "", re.I,
        )
        if equality and re.search(r"\b(count|how many|number of)\b", text):
            requested = canonical(equality.group(1).strip())
            matched = [name for name in columns if canonical(name) == requested]
            for mapping in context.get("semantic_mappings", []):
                labels = [mapping.get("semantic_name", ""), *mapping.get("aliases", [])]
                if any(canonical(str(label)) == requested for label in labels) and mapping.get("column_name") in columns:
                    matched.append(mapping["column_name"])
            matched = list(dict.fromkeys(matched))
            if len(matched) == 1:
                value = equality.group(2).strip().strip("'\"")
                return AnalysisPlan(
                    operation="aggregate", metrics=[{
                        "function": "count", "condition": {"column": matched[0], "operator": "eq", "value": value},
                    }],
                ).model_dump(exclude_none=True)

        if re.search(
            r"\b(where|greater than|less than|equal to|at least|at most|is null|is not null)\b"
            r"|(?:<=|>=|!=|=|<|>)",
            question or "", re.I,
        ):
            return None

        connector = re.search(r"\b(?:by|per|each|every|across|between)\b", text)
        group_column = None
        if connector:
            suffix = re.sub(r"[^a-z0-9]+", "", text[connector.end():])
            matches = [name for name in columns if appears(name, suffix)]
            if not matches:
                for mapping in context.get("semantic_mappings", []):
                    physical = mapping.get("column_name")
                    labels = [mapping.get("semantic_name", ""), *mapping.get("aliases", [])]
                    if physical in columns and any(
                        canonical(str(label)) in suffix for label in labels if str(label).strip()
                    ):
                        matches.append(physical)
                matches = list(dict.fromkeys(matches))
            if len(matches) == 1:
                group_column = matches[0]
        if group_column is None:
            which = re.search(r"\bwhich\s+([a-z][a-z0-9 _-]{0,60}?)\s+(?:has|have|shows|show)\b", text)
            if which:
                group_phrase = re.sub(r"[^a-z0-9]+", "", which.group(1))
                matches = [name for name in columns if appears(name, group_phrase)]
                if len(matches) == 1:
                    group_column = matches[0]
        if group_column is None:
            grouping_requested = bool(re.search(
                r"\b(by|per|each|every|across|between|which|compare|distribution|breakdown)\b", text
            ))
            # Never auto-group by identifier columns on "across all employees" scalar queries.
            across_all = bool(re.search(r"\b(?:across|for|of)\s+all\s+(?:employees?|records?|rows?|staff|workers?|people)\b", text))
            mentioned_dimensions = [
                name for name in named
                if is_dimension(name) and not re.search(r"(?:^|_)(?:id|identifier|number|no|code|key)$", name.lower())
            ] if (grouping_requested and not across_all) else []
            if len(mentioned_dimensions) == 1:
                group_column = mentioned_dimensions[0]
        elif group_column and (
            re.search(r"(?:^|_)(?:id|identifier|number|no|code|key)$", group_column.lower())
            and not re.search(rf"\b(?:by|per|each)\s+{re.escape(group_column.replace('_', ' '))}\b", text)
            and not re.search(rf"\b(?:by|per|each)\s+{re.escape(group_column)}\b", text)
        ):
            group_column = None
        elif group_column and any(
            str(value).upper() in {"INTEGER", "DECIMAL", "DOUBLE", "FLOAT", "NUMBER", "FIXED", "REAL"}
            for value in (schema_items.get(group_column.lower(), {}).get("stored_types") or [])
        ):
            mentioned_dimensions = [name for name in named if is_dimension(name)]
            group_column = mentioned_dimensions[0] if len(mentioned_dimensions) == 1 else None

        # Business concepts resolve from the selected batch's semantic mappings
        # or from generic physical-name tokens; no dataset-specific physical
        # column is assumed by the plan-repair layer.
        attrition_column = semantic_match(
            {"attrition", "turnover", "employeeexit", "employmentoutcome", "leftcompany"},
            lambda key: key in {"attrition", "turnover", "employmentoutcome"},
        )
        attrition_types = {
            str(value).upper()
            for value in (schema_items.get((attrition_column or "").lower(), {}).get("stored_types") or [])
        }
        attrition_yes_value = AnalystNodes._positive_outcome_value(context, attrition_column) if attrition_column else None
        overtime_column = semantic_match(
            {"overtime", "overtimeflag", "extrahours"},
            lambda key: key in {"overtime", "overtimeflag"},
        )
        requested_amount_terms = {
            canonical(value) for value in re.findall(
                r"\b(?:salary|salaries|pay|compensation|earnings|income|revenue|sales|amount)\b", text,
            )
        }
        income_column = None
        if requested_amount_terms:
            # Prefer a validated per-batch mapping for business synonyms.
            mapped_amounts = []
            for mapping in context.get("semantic_mappings", []):
                physical = mapping.get("column_name")
                if physical not in columns:
                    continue
                labels = [mapping.get("semantic_name", ""), *(mapping.get("aliases", []) or [])]
                if requested_amount_terms.intersection(canonical(str(label)) for label in labels):
                    mapped_amounts.append(physical)
            mapped_amounts = list(dict.fromkeys(mapped_amounts))
            if len(mapped_amounts) == 1:
                income_column = mapped_amounts[0]
            elif not mapped_amounts:
                physical_candidates = [
                    name for name in columns
                    if any(term in canonical(name) for term in requested_amount_terms)
                ]
                # "Salary" can describe an income field in an employee
                # dataset, but it must not turn sales/revenue into salary in
                # an unrelated dataset.
                if (not physical_candidates and requested_amount_terms.intersection(
                        {"salary", "salaries", "pay", "compensation", "earnings"})
                        ):
                    physical_candidates = [name for name in columns if "income" in canonical(name)]
                physical_candidates = list(dict.fromkeys(physical_candidates))
                if len(physical_candidates) == 1:
                    income_column = physical_candidates[0]
        experience_column = semantic_match(
            {"experience", "workexperience", "tenure", "serviceyears"},
            lambda key: any(token in key for token in ("experience", "tenure", "serviceyears")),
        )
        employee_id = semantic_match(
            {"employeeidentifier", "staffidentifier", "workeridentifier"},
            lambda key: any(token in key for token in ("employee", "staff", "worker"))
            and any(token in key for token in ("id", "number", "code", "identifier")),
        )
        attrition_request = bool(re.search(
            r"\b(attrition|employees?\s+who\s+left|employees?\s+left|turnover|stayed|left|resigned)\b", text,
        ))
        if attrition_request and not attrition_column:
            return None
        salary_comparison_request = bool(
            income_column and re.search(r"\b(compare|comparison|between)\b", text)
            and re.search(r"\b(salary|pay|compensation|income|earnings)\b", text)
        )
        requires_positive_outcome = bool(
            re.search(r"\b(rate|percentage|percent)\b", text)
            or (group_column and attrition_request and not salary_comparison_request)
            or (re.search(r"\b(how many|number of|count)\b", text)
                and re.search(r"\b(left|departed|resigned|attrition|turnover|churn)\b", text))
        )
        if attrition_column and requires_positive_outcome and attrition_yes_value is None:
            observed = ((context.get("outcome_values") or {}).get(attrition_column, {}) or {}).get("values", [])
            choices = ", ".join(str(value) for value in observed[:12]) or "no values were observed"
            return AnalysisPlan(
                operation="clarify",
                clarification=f"I found outcome column '{attrition_column}' with values {choices}. Which value means a positive outcome such as attrition or exit?",
            ).model_dump(exclude_none=True)
        if re.search(r"\bovertime\b", text) and not overtime_column:
            return None
        attrition_rate = attrition_request and bool(re.search(
            r"\b(rate|percentage|percent|compare|comparison)\b", text,
        ))
        top = re.search(r"\btop\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", text)
        top_limit = None
        if top:
            top_words = {
                "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
            }
            top_limit = int(top.group(1)) if top.group(1).isdigit() else top_words[top.group(1)]
        wants_top_employee_rows = bool(
            re.search(r"\btop\s+\d+\s+employees?\b", text)
            and re.search(r"\b(highest|lowest|most|least)\b", text)
            and income_column
        )
        if wants_top_employee_rows:
            if not employee_id:
                return None
            return AnalysisPlan(
                operation="records",
                columns=[employee_id, income_column],
                sort_by=income_column,
                sort_direction="asc" if re.search(r"\b(lowest|least)\b", text) else "desc",
                limit=top_limit,
                chart_type="bar" if re.search(r"\bbar\s+chart\b", text) else "auto",
            ).model_dump(exclude_none=True)

        if group_column and attrition_request and attrition_column:
            # Employee outcomes are counts of people, not source rows. Keep
            # both the denominator and conditional numerator tied to the
            # batch-discovered identifier so duplicates cannot inflate rates.
            if not employee_id:
                return None
            wants_comparison = bool(re.search(r"\b(compare|comparison|between)\b", text))
            if attrition_rate or wants_comparison:
                metrics = [
                    {"function": "count_distinct", "column": employee_id, "alias": "total_employees"},
                    {"function": "count_distinct", "column": employee_id,
                     "condition": {"column": attrition_column, "operator": "eq", "value": attrition_yes_value},
                     "alias": "employees_left"},
                    {"function": "percentage", "numerator": "metric_2", "denominator": "metric_1",
                     "alias": "attrition_percentage"},
                ]
                all_groups = bool(re.search(r"\b(each|every|all)\b", text))
                top_result = bool(
                    re.search(r"\b(which|highest|lowest|top\s+\d+|rank)\b", text)
                    and not all_groups
                )
                wants_sort = top_result or bool(re.search(
                    r"\b(highest|lowest|sort|sorted|order|descending|ascending)\b", text,
                ))
                chart = "bar" if re.search(r"\bbar\s+chart\b", text) else "auto"
                return AnalysisPlan(
                    operation="top_n" if top_result else "group_by",
                    group_by=[group_column], metrics=metrics,
                    sort_by="metric_3" if wants_sort else None,
                    sort_direction="asc" if re.search(r"\b(lowest|lowest first|ascending)\b", text) else "desc",
                    limit=top_limit if top_limit is not None else (1 if top_result else None),
                    chart_type=chart,
                ).model_dump(exclude_none=True)

        if attrition_request and attrition_column and salary_comparison_request:
            return AnalysisPlan(
                operation="group_by", group_by=[attrition_column],
                metrics=[{"function": "avg", "column": income_column},
                         {"function": "count", "column": None}],
            ).model_dump(exclude_none=True)

        if attrition_request and attrition_column and re.search(r"\b(rate|percentage|percent)\b", text):
            return AnalysisPlan(
                operation="aggregate",
                metrics=[
                    {"function": "count", "column": None, "alias": "total_records"},
                    {"function": "count", "column": None,
                     "condition": {"column": attrition_column, "operator": "eq", "value": attrition_yes_value},
                     "alias": "positive_outcomes"},
                    {"function": "percentage", "numerator": "metric_2", "denominator": "metric_1",
                     "alias": "outcome_rate"},
                ],
            ).model_dump(exclude_none=True)

        if attrition_request and attrition_column and re.search(
            r"\b(how many|number of|count)\b.*\b(left|attrition|turnover)\b", text
        ):
            return AnalysisPlan(
                operation="aggregate", metrics=[
                    {"function": "count", "column": None,
                     "condition": {"column": attrition_column, "operator": "eq", "value": attrition_yes_value},
                     "alias": "positive_outcomes"},
                ],
            ).model_dump(exclude_none=True)

        if group_column and attrition_request and attrition_column and re.search(
            r"\b(total employees|employee count|count of employees|how many employees)\b", text,
        ):
            if not employee_id:
                return None
            return AnalysisPlan(
                operation="group_by", group_by=[group_column],
                metrics=[
                    {"function": "count_distinct", "column": employee_id, "alias": "total_employees"},
                    {"function": "count_distinct", "column": employee_id,
                     "condition": {"column": attrition_column, "operator": "eq", "value": attrition_yes_value},
                     "alias": "employees_left"},
                ],
            ).model_dump(exclude_none=True)

        if group_column and income_column:
            aggregate_functions: list[str] = []
            if re.search(r"\b(average|avg|mean)\b", text):
                aggregate_functions.append("avg")
            if re.search(r"\b(sum|total)\b", text) and income_column:
                aggregate_functions.append("sum")
            if re.search(r"\b(minimum|min)\b", text):
                aggregate_functions.append("min")
            if re.search(r"\b(maximum|max)\b", text):
                aggregate_functions.append("max")
            if re.search(r"\bmedian\b", text):
                aggregate_functions.append("median")
            if re.search(r"\b(stddev|standard deviation)\b", text):
                aggregate_functions.append("stddev")
            if aggregate_functions:
                metrics = [
                    {"function": function, "column": income_column}
                    for function in aggregate_functions
                ]
                ranking = bool(re.search(r"\b(which|highest|lowest|top\s+\d+|rank)\b", text))
                if (not ranking and "avg" in aggregate_functions
                        and len(metrics) < 3
                        and re.search(r"\b(?:salary|income|pay|compensation)\b", text)
                        and re.search(r"\b(?:department|division|team|region|location)\b", text)):
                    identifier = next(
                        (
                            str(item.get("name", ""))
                            for item in context.get("columns", [])
                            if isinstance(item, dict)
                            and re.search(
                                r"(?:^|_)(?:employee|person|staff|worker)[_-]?(?:id|identifier|number|no|key)$",
                                str(item.get("name", "")),
                                re.I,
                            )
                        ),
                        None,
                    )
                    metrics = (
                        [{"function": "count_distinct", "column": identifier, "alias": "employee_count"}]
                        if identifier else
                        [{"function": "count", "column": None, "alias": "employee_count"}]
                    ) + metrics
                direction = "asc" if re.search(r"\b(lowest|lowest first|ascending)\b", text) else "desc"
                return AnalysisPlan(
                    operation="top_n" if ranking else "group_by",
                    group_by=[group_column], metrics=metrics,
                    sort_by="metric_1" if ranking else None,
                    sort_direction=direction,
                    limit=top_limit if top_limit is not None else (1 if ranking else None),
                    chart_type="bar" if re.search(r"\bbar\s+chart\b", text) else "auto",
                ).model_dump(exclude_none=True)

        if group_column and experience_column and re.search(r"\b(average|avg|mean)\b", text) and re.search(
            r"\b(experience|tenure|service|working years?)\b", text,
        ):
            return AnalysisPlan(
                operation="group_by", group_by=[group_column],
                metrics=[{"function": "avg", "column": experience_column}],
            ).model_dump(exclude_none=True)

        distinct_target = next((name for name in named if re.search(
            r"\b(different|distinct|unique)\b", text,
        )), None)
        if distinct_target and re.search(r"\b(how many|number of|count)\b", text):
            return AnalysisPlan(
                operation="aggregate",
                metrics=[{"function": "count_distinct", "column": distinct_target}],
            ).model_dump(exclude_none=True)

        employee_count_request = AnalystNodes._is_employee_count_request(text)
        other_aggregation = bool(re.search(
            r"\b(average|avg|mean|sum|median|min|minimum|max|maximum|stddev|standard deviation)\b",
            text,
        ))
        if group_column and employee_count_request and not other_aggregation:
            ranked = top_limit is not None or bool(re.search(r"\b(rank|ranking)\b", text)) or bool(
                re.search(r"\b(which|what)\b", text)
                and re.search(r"\b(highest|lowest|most|fewest|least)\b", text)
            )
            sorting = ranked or bool(re.search(
                r"\b(sort|sorted|order|descending|ascending)\b", text,
            ))
            ascending = bool(re.search(
                r"\b(fewest|least|ascending|lowest first|lowest to highest|from lowest)\b",
                text,
            )) or bool(
                re.search(r"\blowest\b", text)
                and not re.search(r"\bhighest\b.*\blowest\b", text)
            )
            direction = "asc" if ascending else "desc"
            singular_extreme = bool(
                re.search(r"\b(which|what)\b", text)
                and re.search(r"\b(most|fewest|least|highest|lowest)\b", text)
            )
            return AnalysisPlan(
                operation="top_n" if ranked else "group_by", group_by=[group_column],
                metrics=[{"function": "count", "column": None}],
                sort_by="metric_1" if sorting else None,
                sort_direction=direction,
                limit=top_limit if top_limit is not None else (1 if singular_extreme else None),
            ).model_dump(exclude_none=True)

        # Add a physical field to the question's candidate set only when one
        # validated per-batch mapping uniquely supplies the wording used.
        mapped_names = []
        for mapping in context.get("semantic_mappings", []):
            physical = mapping.get("column_name")
            if physical not in columns:
                continue
            labels = [mapping.get("semantic_name", ""), *mapping.get("aliases", [])]
            if any(re.search(rf"\b{re.escape(str(label).strip().lower())}\b", text)
                   for label in labels if str(label).strip()):
                mapped_names.append(physical)
        named = list(dict.fromkeys([*named, *mapped_names]))

        group_column = None
        connector = re.search(r"\b(?:by|per|each|across)\b", text)
        if connector:
            suffix = re.sub(r"[^a-z0-9]+", "", text[connector.end():])
            group_candidates = [name for name in columns if appears(name, suffix)]
            if not group_candidates:
                for mapping in context.get("semantic_mappings", []):
                    physical = mapping.get("column_name")
                    labels = [mapping.get("semantic_name", ""), *mapping.get("aliases", [])]
                    if physical in columns and any(
                        canonical(str(label)) in suffix for label in labels if str(label).strip()
                    ):
                        group_candidates.append(physical)
            if len(set(group_candidates)) == 1:
                group_column = group_candidates[0]
        elif re.search(r"\b(which|highest|lowest|most|least)\b", text):
            group_candidates = [name for name in named if is_dimension(name)]
            if len(group_candidates) == 1:
                group_column = group_candidates[0]
        if group_column and any(
            str(value).upper() in {"INTEGER", "DECIMAL", "DOUBLE", "FLOAT", "NUMBER", "FIXED", "REAL"}
            for value in (schema_items.get(group_column.lower(), {}).get("stored_types") or [])
        ):
            # A numeric measure mentioned after "by" is usually the metric,
            # while a separately named text category carries the grouping.
            dimensions = [name for name in named if is_dimension(name)]
            group_column = dimensions[0] if len(dimensions) == 1 else None

        most_common_frequency = bool(re.search(r"\b(most common|most frequent|most often)\b", text))
        frequency = most_common_frequency or bool(
            re.search(r"\b(employee|record) count\b", text)
            and re.search(r"\b(sorted|sort|order|descending|highest first)\b", text)
            and re.search(r"\b(count|frequency)\b", text)
        )
        distinct = bool(re.search(r"\b(different|distinct|unique)\b", text))
        populated = bool(re.search(r"\b(populated|filled|non ?null)\b", text))
        metric_column = None
        if frequency:
            frequency_names = [name for name in named if name != group_column]
            if group_column is None:
                if len(frequency_names) != 1:
                    return None
                group_column = frequency_names[0]
            function, metric_column = "count", None
        elif re.search(r"\b(average|avg|mean)\b", text):
            function = "avg"
        elif re.search(r"\b(sum|total)\b", text) and income_column:
            function = "sum"
        elif re.search(r"\b(lowest|minimum|min)\b", text):
            function = "min"
        elif re.search(r"\b(highest|maximum|max)\b", text) and not re.search(r"\b(employee|employees|people|records?)\b", text):
            function = "max"
        elif re.search(r"\b(how many|number of|count)\b", text) and distinct:
            function = "count_distinct"
        elif re.search(r"\b(how many|number of|count)\b", text) and populated:
            function = "count"
        elif frequency or (group_column and re.search(r"\b(count|number of|how many|distribution|breakdown)\b", text)):
            function = "count"
        else:
            return None

        metric_candidates = [name for name in named if name != group_column and not re.search(
            r"\b(department|location|gender|role|team|country|manager)\b", name.replace("_", " ").lower()
        )]
        # A business term can be an alias rather than the physical name.
        # Include only the unique semantic column already resolved from this
        # batch's schema/mappings.
        if income_column and income_column != group_column and re.search(
            r"\b(average|avg|mean|sum|total|salary|pay|compensation|income|earnings|revenue|sales)\b", text
        ):
            metric_candidates = list(dict.fromkeys([*metric_candidates, income_column]))
        if function == "count" and group_column and re.search(r"\b(employee|employees|headcount)\b", text):
            employee_ids = [name for name in columns if canonical(name) in {
                "employeeid", "employeenumber", "employeeno", "employeeidentifier",
            }]
            if len(employee_ids) == 1:
                metric_column = employee_ids[0]
        elif function == "count" and populated:
            populated_targets = [name for name in named if name != group_column]
            if len(populated_targets) == 1:
                metric_column = populated_targets[0]
        if function == "count_distinct":
            metric_candidates = [name for name in named if name != group_column]
        if function == "count" and group_column and not populated:
            # Prefer counting employee identifiers for employee/headcount
            # questions when exactly one exists; otherwise COUNT(*) counts rows.
            if frequency or not re.search(r"\b(employee|employees|headcount)\b", text) or not metric_column:
                metric_column = None
        else:
            if metric_column is None:
                if len(metric_candidates) == 1:
                    metric_column = metric_candidates[0]
                else:
                    prior_metrics = (previous_plan or {}).get("metrics") or []
                    prior_candidates = [item for item in prior_metrics if isinstance(item, dict)
                                        and item.get("function") == function and item.get("column") in columns]
                    if (len(prior_candidates) == 1
                            and re.search(r"\b(which|highest|lowest|most|least)\b", text)):
                        metric_column = prior_candidates[0]["column"]
                    else:
                        return None
        if function in {"avg", "sum", "min", "max"} and not metric_column:
            prior_metrics = (previous_plan or {}).get("metrics") or []
            prior_candidates = [item for item in prior_metrics if isinstance(item, dict)
                                and item.get("function") == function and item.get("column") in columns]
            if len(prior_candidates) == 1 and re.search(r"\b(which|highest|lowest|most|least)\b", text):
                metric_column = prior_candidates[0]["column"]
            else:
                return None
        if function == "count_distinct" and not metric_column:
            return None

        metrics = [{"function": function, "column": metric_column}]
        grouped = [group_column] if group_column else []
        if grouped:
            operation = "top_n" if re.search(r"\b(top\s+\d+|rank|ranking|highest|lowest)\b", text) else "group_by"
        else:
            operation = "aggregate"
        sorting = bool(re.search(
            r"\b(top\s+\d+|rank|ranking|highest|lowest|most common|most frequent|sort|sorted|order|descending|ascending)\b",
            text,
        ))
        direction = "asc" if re.search(r"\b(lowest first|lowest to highest|ascending)\b", text) else "desc"
        chart = "bar" if re.search(r"\bbar chart\b", text) else "line" if re.search(r"\bline chart\b", text) else "pie" if re.search(r"\bpie chart\b", text) else "auto"
        return AnalysisPlan(
            operation=operation, group_by=grouped, metrics=metrics,
            sort_by="metric_1" if grouped and sorting else None,
            sort_direction=direction,
            limit=top_limit if top_limit is not None else (1 if most_common_frequency else None),
            chart_type=chart,
        ).model_dump(exclude_none=True)

    @staticmethod
    def _matches_repaired_plan(
        plan: dict[str, Any], expected: dict[str, Any], strict_operation: bool = False,
    ) -> bool:
        """Check the calculation fields, not model-generated prose or defaults."""
        for key in ("operation", "columns", "group_by", "metrics", "filters", "filter_logic",
                    "sort_by", "sort_direction", "limit", "chart_type"):
            if (key == "operation" and not strict_operation
                    and {plan.get(key), expected.get(key)} <= {"group_by", "top_n"}):
                continue
            if key in expected and plan.get(key) != expected.get(key):
                return False
        return not plan.get("steps")

    @staticmethod
    def _inherit_followup_ranking_plan(
        question: str, plan: dict[str, Any], previous_plan: dict[str, Any] | None,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """Keep the previous metric for an explicit grouped-ranking follow-up."""
        text = re.sub(r"[^a-z0-9]+", " ", (question or "").lower()).strip()
        if not re.search(r"\b(which|highest|lowest|most|least)\b", text):
            return plan
        if not re.search(r"\b(average|avg|mean|sum|median|min|minimum|max|maximum)\b", text):
            return plan
        metrics = (previous_plan or {}).get("metrics") or []
        if len(metrics) != 1 or not isinstance(metrics[0], dict):
            return plan
        metric = metrics[0]
        names = [str(item.get("name", "")) for item in context.get("columns", [])
                 if isinstance(item, dict) and item.get("name")]
        if metric.get("column") not in names:
            return plan
        prior_groups = (previous_plan or {}).get("group_by") or []
        requested_group = [name for name in names if re.search(
            rf"\b{re.escape(name.replace('_', ' '))}\b", text
        )]
        matching_groups = [name for name in prior_groups if name in requested_group]
        if len(matching_groups) != 1:
            return plan
        function_by_word = {
            "average": "avg", "avg": "avg", "mean": "avg", "sum": "sum", "total": "sum",
            "median": "median", "minimum": "min", "min": "min", "maximum": "max", "max": "max",
        }
        requested_function = next((fn for word, fn in function_by_word.items()
                                   if re.search(rf"\b{word}\b", text)), None)
        if requested_function != metric.get("function"):
            return plan
        updated = dict(plan)
        updated.update({
            "operation": "top_n", "group_by": matching_groups,
            "metrics": [metric], "sort_by": "metric_1",
            "sort_direction": "asc" if re.search(r"\b(lowest|least)\b", text) else "desc",
            "limit": 1, "steps": [],
        })
        return updated

    @staticmethod
    def _matches_explicit_composite_plan(question: str, plan: dict[str, Any], context: dict[str, Any]) -> bool:
        """Recognize exact schema-compiled calculations before single-metric checks."""
        text = (question or "").casefold()
        if not (re.search(r"\b(?:days attended|attended days)\b", text)
                or (re.search(r"\b(?:headcount|employee count|number of employees)\b", text)
                    and re.search(r"\b(?:salary|pay|income|compensation)\b", text))):
            return False
        expected = AnalystNodes._simple_schema_plan(question, context)
        if not expected or expected.get("operation") == "clarify":
            return False
        return all(plan.get(key, []) == expected.get(key, []) for key in ("metrics", "group_by", "filters")) and (
            plan.get("operation") == expected.get("operation") and not plan.get("steps")
        )

    @staticmethod
    def _ranking_plan_error(question: str, plan: dict[str, Any], context: dict[str, Any]) -> str | None:
        """Reject incomplete grouped metric rankings before any query can run."""
        if plan.get("operation") in {"top_n_per_group", "compare_to_group_avg", "extrema_records", "above_global_avg", "correlation", "multi_step", "insights", "outliers"}:
            return None
        if plan.get("having"):
            return None
        if any(isinstance(m, dict) and m.get("condition") for m in (plan.get("metrics") or [])):
            return None
        if plan.get("operation") == "date_trend" and (plan.get("columns") or plan.get("group_by")) and plan.get("metrics"):
            return None
        if (plan.get("operation") in {"group_by", "top_n"}
                and any(isinstance(m, dict) and m.get("function") == "percentage" for m in (plan.get("metrics") or []))
                and re.search(r"\b(?:percentage|percentages|percent|share|proportion)\b", question or "", re.I)):
            return None
        plan = AnalystNodes._normalize_ranking_plan(question, plan)
        if AnalystNodes._matches_explicit_composite_plan(question, plan, context):
            return None
        expected = AnalystNodes._repairable_structured_plan(question, context)
        if expected and AnalystNodes._matches_repaired_plan(
            plan, expected,
            strict_operation=AnalystNodes._is_employee_count_request(
                re.sub(r"[^a-z0-9]+", " ", (question or "").lower()).strip()
            ),
        ):
            return None
        text = re.sub(r"[^a-z0-9]+", " ", (question or "").lower()).strip()
        wants_aggregate = bool(re.search(
            r"\b(average|avg|mean|sum|median|min|minimum|max|maximum|stddev|standard deviation)\b|"
            r"\btotal\s+(?:salary|income|compensation|pay)\b", text
        ))
        grouping_text = re.sub(r"\bfilter(?:ed)?\s+by\b", "filter", text)
        wants_groups = bool(re.search(r"\b(by|per|each)\b|\bacross\b(?!\s+all\b)", grouping_text))
        wants_ranking = bool(re.search(r"\b(rank|ranking|top|highest|lowest|most|fewest|least)\b", text))
        wants_employee_count = AnalystNodes._is_employee_count_request(text)
        frequency_request = wants_employee_count and bool(wants_groups or wants_ranking)
        if wants_employee_count and not wants_groups and not wants_ranking:
            return None
        if not wants_aggregate and not wants_employee_count:
            return None
        if plan.get("operation") not in {"group_by", "top_n", "aggregate"} or plan.get("steps"):
            return (
                "I could not reduce that request to one validated aggregation. "
                "Which metric and grouping should I use?"
            )

        schema = context.get("columns", [])
        def normalized(value: str) -> str:
            return re.sub(r"[^a-z0-9]+", "", value.lower())

        named_columns = [item.get("name", "") for item in schema
                         if isinstance(item, dict) and item.get("name")
                         and normalized(item["name"]) in normalized(text)]
        metric_columns = [name for name in named_columns
                          if not re.search(r"\b(department|role|gender|country|location|job|team|group|manager|office|city|site)\b", name.replace("_", " ").lower())]
        dimension_columns = [name for name in named_columns if name not in metric_columns]
        requested_function = "count" if wants_employee_count else next((fn for word, fn in (("average", "avg"), ("avg", "avg"), ("mean", "avg"),
                                                        ("sum", "sum"), ("median", "median"),
                                                        ("minimum", "min"), ("min", "min"),
                                                        ("maximum", "max"), ("max", "max"),
                                                        ("standard deviation", "stddev"), ("stddev", "stddev"),
                                                        ("total", "sum"))
                                   if re.search(rf"\b{word}\b", text)), None)
        metrics = plan.get("metrics") or []
        identifier_columns = list(AnalystNodes._infer_column_roles(context).get("identifiers", []))
        for mapping in context.get("semantic_mappings", []) or []:
            if not isinstance(mapping, dict):
                continue
            physical = str(mapping.get("column_name") or "")
            labels = [mapping.get("semantic_name", ""), *(mapping.get("aliases", []) or [])]
            if physical and any(re.search(
                r"\b(?:employee|person|staff|worker)\s*(?:id|identifier|number|key|reference)\b",
                str(label), re.I,
            ) for label in labels):
                identifier_columns.append(physical)
        identifier_keys = {normalized(column) for column in identifier_columns}
        expected_metric = None
        for index, metric in enumerate(metrics, start=1):
            if not isinstance(metric, dict):
                continue
            frequency_metric_ok = (
                metric.get("function") == "count" and metric.get("column") is None
                if frequency_request and not wants_employee_count
                else (
                    metric.get("function") == "count_distinct"
                    and normalized(str(metric.get("column") or "")) in identifier_keys
                ) if frequency_request else False
            )
            matches_requested_metric = (
                frequency_metric_ok if frequency_request else (
                    metric.get("function") == requested_function
                    and (
                        not metric_columns
                        or any(normalized(metric.get("column") or "") == normalized(column)
                               for column in metric_columns)
                    )
                )
            )
            if matches_requested_metric:
                expected_metric = index
                break
        if (plan.get("operation") == "group_by" and len(metrics) >= 2 and len(metric_columns) >= 2
                and re.search(r"\b(compare|comparison)\b", text)):
            return None
        requested_functions = [
            fn for words, fn in (
                (r"\b(?:average|avg|mean)\b", "avg"),
                (r"\b(?:sum|total\s+of|total\s+amount|total\s+salary|total\s+pay|total\s+income|total\s+revenue)\b", "sum"),
                (r"\bmedian\b", "median"),
                (r"\b(?:minimum|min)\b", "min"),
                (r"\b(?:maximum|max)\b", "max"),
                (r"\b(?:standard deviation|stddev)\b", "stddev"),
            )
            if re.search(words, text)
        ]
        if wants_employee_count:
            requested_functions = ["count"]
        if not metrics or expected_metric is None or (
            len(metrics) != 1 and len(requested_functions) <= 1 and not re.search(
                r"\b(distribution|analysis|analyse|analyze|breakdown|compare|comparison|spread|range|headcount|employee count)\b",
                text,
            )
        ):
            return "Which metric should I calculate for each group?"
        if len(requested_functions) > 1 and not frequency_request:
            present_functions = {m.get("function") for m in metrics if isinstance(m, dict)}
            if not set(requested_functions).issubset(present_functions):
                return "Which metric should I calculate for each group?"

        groups = plan.get("group_by") or []
        if (wants_groups or wants_ranking) and (not groups or (dimension_columns and not any(
            normalized(group) == normalized(column) for group in groups for column in dimension_columns
        ))):
            return "Which selected-upload column should I group the result by?"
        expected_sort = expected.get("sort_by") if expected else None
        if frequency_request and plan.get("sort_by") != expected_sort:
            return "The ranking plan has an invalid sort field; it must reference the requested metric. Please retry."
        if frequency_request and expected:
            if plan.get("operation") != expected.get("operation"):
                return "The employee-count ranking has an invalid operation. Please retry."
            if plan.get("sort_direction", "desc") != expected.get("sort_direction", "desc"):
                return "The employee-count ranking does not use the requested sort direction. Please retry."
            if plan.get("limit") != expected.get("limit"):
                return "The employee-count ranking does not use the requested result limit. Please retry."
        if (wants_ranking or wants_employee_count) and plan.get("sort_by") and plan.get("sort_by") != f"metric_{expected_metric}":
            return "The ranking plan has an invalid sort field; it must reference the requested metric. Please retry."
        if wants_ranking and re.search(r"\b(highest first|highest to lowest|descending|descending order)\b", text) and plan.get("sort_direction") != "desc":
            return "The ranking plan does not use the requested descending order. Please retry."
        if wants_ranking and re.search(r"\b(lowest first|lowest to highest|ascending|ascending order)\b", text) and plan.get("sort_direction") != "asc":
            return "The ranking plan does not use the requested ascending order. Please retry."
        top_n = re.search(r"\btop\s+(\d+)\b", text)
        if wants_ranking and top_n and plan.get("limit") != int(top_n.group(1)):
            return "The ranking plan does not use the requested result limit. Please retry."
        if wants_ranking and re.search(r"\bbar\s+chart\b", text) and plan.get("chart_type") != "bar":
            return "The ranking plan does not select the requested bar chart. Please retry."
        return None

    @staticmethod
    def _normalize_ranking_plan(question: str, plan: dict[str, Any]) -> dict[str, Any]:
        """Normalize harmless single-analysis wrappers without changing their calculation."""
        normalized = dict(plan)
        text = re.sub(r"[^a-z0-9]+", " ", (question or "").lower()).strip()
        ranking = (bool(re.search(r"\b(rank|ranking|top|highest|lowest)\b", text))
                   and bool(re.search(r"\b(average|avg|mean|sum|median|min|minimum|max|maximum|stddev|standard deviation)\b|\btotal\s+(?:salary|income|compensation|pay)\b", text))
                   and bool(re.search(r"\b(by|per|each|across)\b", text)))
        is_full_breakdown = bool(re.search(r"\b(for each|by each|in each|sort by|sorted by)\b", text))
        if (re.search(r"\bwhich\b.*\b(?:lowest|least|fewest|minimum|min|worst)\b", text)
                and not is_full_breakdown
                and normalized.get("operation") in {"top_n", "group_by"}
                and normalized.get("group_by")):
            normalized["operation"] = "top_n"
            normalized["sort_direction"] = "asc"
            if not normalized.get("sort_by"):
                normalized["sort_by"] = "metric_1"
            if not re.search(r"\b(?:top|bottom|first|last)\s+\d+\b", text):
                normalized["limit"] = 1
        elif (re.search(r"\bwhich\b.*\b(?:highest|most|maximum|max|best)\b", text)
                and not is_full_breakdown
                and normalized.get("operation") in {"top_n", "group_by"}
                and normalized.get("group_by")):
            normalized["operation"] = "top_n"
            normalized["sort_direction"] = "desc"
            if not normalized.get("sort_by"):
                normalized["sort_by"] = "metric_1"
            if not re.search(r"\b(?:top|bottom|first|last)\s+\d+\b", text):
                normalized["limit"] = 1
        if ranking and re.search(r"\bbar\s+chart\b", text) and normalized.get("chart_type") == "auto":
            normalized["chart_type"] = "bar"
        steps = normalized.get("steps") or []
        multi_request = bool(re.search(
            r"\band\s+(?:also\s+)?(?:compare|calculate|show|list|give|tell|what|how many|count|average|sum|total)\b",
            text,
        )) and not bool(re.search(
            r"\band\s+(?:also\s+)?(?:show|display|plot)\s+(?:a\s+)?(?:bar|line|pie)\s+chart\b",
            text,
        ))
        if len(steps) == 1 and isinstance(steps[0], dict) and not multi_request:
            step = steps[0]
            if normalized.get("operation") in {"multi_step", "insights"} and step.get("operation") in {
                "aggregate", "group_by", "top_n", "filter", "records", "distinct", "date_trend", "range_bands"
            }:
                # A single operation wrapped as a one-step workflow is equivalent;
                # a real multi-analysis request is never unwrapped.
                parent = dict(normalized)
                normalized.update(step)
                defaults = {
                    "columns": [], "group_by": [], "metrics": [], "filters": [],
                    "filter_logic": "and",
                    "sort_by": None, "sort_direction": "desc", "sort_kind": "auto",
                    "date_granularity": "month", "chart_type": "auto", "limit": None,
                }
                for key, default in defaults.items():
                    if step.get(key, default) == default and parent.get(key, default) != default:
                        normalized[key] = parent[key]
                normalized["steps"] = []
                return normalized
            equivalent_fields = (
                "group_by", "metrics", "filters", "filter_logic", "sort_by",
                "sort_direction", "limit",
            )
            if normalized.get("operation") in {"aggregate", "group_by", "top_n"} and all(step.get(key, [] if key in {"group_by", "metrics", "filters"} else None)
                   == normalized.get(key, [] if key in {"group_by", "metrics", "filters"} else None)
                   for key in equivalent_fields):
                normalized["steps"] = []
        return normalized

    @staticmethod
    def _analysis_intent_error(question: str, plan: dict[str, Any], context: dict[str, Any]) -> str | None:
        """Reject plans whose aggregation disagrees with explicit count/frequency language."""
        if plan.get("operation") in {"top_n_per_group", "compare_to_group_avg", "extrema_records", "above_global_avg", "correlation", "multi_step", "insights", "outliers"}:
            return None
        if plan.get("having"):
            return None
        if any(isinstance(m, dict) and m.get("condition") for m in (plan.get("metrics") or [])):
            return None
        if plan.get("operation") == "date_trend" and (plan.get("columns") or plan.get("group_by")) and plan.get("metrics"):
            return None
        if (plan.get("operation") in {"group_by", "top_n"}
                and any(isinstance(m, dict) and m.get("function") == "percentage" for m in (plan.get("metrics") or []))
                and re.search(r"\b(?:percentage|percentages|percent|share|proportion)\b", question or "", re.I)):
            return None
        if AnalystNodes._matches_explicit_composite_plan(question, plan, context):
            return None
        expected = AnalystNodes._repairable_structured_plan(question, context)
        if expected and AnalystNodes._matches_repaired_plan(
            plan, expected,
            strict_operation=AnalystNodes._is_employee_count_request(
                re.sub(r"[^a-z0-9]+", " ", (question or "").lower()).strip()
            ),
        ):
            return None
        text = re.sub(r"[^a-z0-9]+", " ", (question or "").lower()).strip()
        explicit_filter = bool(re.search(
            r"\b(where|greater than|less than|equal to|at least|at most|is null|is not null)\b"
            r"|(?:<=|>=|!=|=|<|>)",
            question or "", re.I,
        ))
        if explicit_filter and not plan.get("filters"):
            return "The requested filter is missing. Which filter should I apply?"
        if re.search(r"\bor\b", text) and plan.get("filters") and plan.get("filter_logic", "and") != "or":
            return "The filter plan does not preserve the requested OR condition. Please clarify the filter logic."
        compact_text = re.sub(r"[^a-z0-9]+", "", text)
        schema = [str(item.get("name", "")) for item in context.get("columns", [])
                  if isinstance(item, dict) and item.get("name")]
        named = [column for column in schema
                 if len(re.sub(r"[^a-z0-9]+", "", column.lower())) >= 3
                 and re.sub(r"[^a-z0-9]+", "", column.lower()) in compact_text]
        metrics = plan.get("metrics") or []
        distinct_count = bool(re.search(
            r"\b(how many|number of|count of)\b.*\b(different|distinct|unique)\b|"
            r"\b(different|distinct|unique)\b.*\b(count|number|how many)\b", text
        ))
        populated_count = bool(re.search(r"\b(populated|non ?null|filled)\b", text)) and bool(
            re.search(r"\b(how many|number of|count)\b", text)
        )
        if distinct_count and AnalystNodes._is_employee_count_request(text) and not named:
            identifiers = AnalystNodes._infer_column_roles(context).get("identifiers", [])
            if len(identifiers) == 1:
                named = identifiers
        if distinct_count or populated_count:
            target = named[0] if named else None
            expected_function = "count_distinct" if distinct_count else "count"
            if not target:
                return "I could not identify the column for that count. Name a field from the selected upload."
            if (plan.get("operation") != "aggregate" or len(metrics) != 1
                    or metrics[0].get("function") != expected_function
                    or re.sub(r"[^a-z0-9]+", "", str(metrics[0].get("column") or "").lower())
                    != re.sub(r"[^a-z0-9]+", "", target.lower())):
                label = "distinct-value count" if distinct_count else "populated-value count"
                return f"The analysis plan does not match the requested {label} for {target}. Please retry."

        frequent = bool(re.search(r"\b(most common|most frequent|most often)\b", text))
        frequency_wording = frequent or bool(re.search(
            r"\b(show|list|display)\b.*\b(and|with)\b.*\b(counts|frequencies)\b|"
            r"\b(employee|record) count\b.*\b(sorted|sort|order|descending|highest first)\b",
            text,
        ))
        def normalize_column(value: str) -> str:
            return re.sub(r"[^a-z0-9]+", "", str(value).casefold())

        identifier_columns = list(AnalystNodes._infer_column_roles(context).get("identifiers", []))
        for mapping in context.get("semantic_mappings", []) or []:
            if not isinstance(mapping, dict):
                continue
            physical = str(mapping.get("column_name") or "")
            labels = [mapping.get("semantic_name", ""), *(mapping.get("aliases", []) or [])]
            if physical and any(re.search(
                r"\b(?:employee|person|staff|worker)\s*(?:id|identifier|number|key|reference)\b",
                str(label), re.I,
            ) for label in labels):
                identifier_columns.append(physical)
        identifier_keys = {normalize_column(column) for column in identifier_columns}
        if frequency_wording and named:
            target = named[-1] if frequent else named[0]
            groups = plan.get("group_by") or []
            employee_count_metric = any(
                isinstance(metric, dict)
                and metric.get("function") == "count_distinct"
                and normalize_column(str(metric.get("column") or "")) in identifier_keys
                for metric in metrics
            )
            ordinary_frequency_metric = (
                len(metrics) == 1 and metrics[0].get("function") == "count"
                and metrics[0].get("column") is None
            )
            if (plan.get("operation") not in {"group_by", "top_n"}
                    or not any(re.sub(r"[^a-z0-9]+", "", str(group).lower())
                               == re.sub(r"[^a-z0-9]+", "", target.lower()) for group in groups)
                or not (employee_count_metric if AnalystNodes._is_employee_count_request(text)
                        else ordinary_frequency_metric)
                or (AnalystNodes._is_employee_count_request(text) and len(metrics) != 1)
                    or plan.get("sort_by") != "metric_1"
                    or plan.get("sort_direction", "desc") != "desc"):
                return f"The analysis plan must count records grouped by {target} and sort by frequency. Please retry."

        requested_function = "count" if AnalystNodes._is_employee_count_request(text) else None
        if requested_function is None and re.search(r"\b(average|avg|mean)\b", text):
            requested_function = "avg"
        elif requested_function is None and re.search(r"\b(sum|total|expenditure|spending)\b", text):
            requested_function = "sum"
        elif (requested_function is None and re.search(r"\b(highest|maximum|max)\b", text) and not frequent
              and not re.search(r"\b(employee|employees|person|people|record|records)\b", text)):
            requested_function = "max"
        elif requested_function is None and re.search(r"\b(lowest|minimum|min)\b", text):
            requested_function = "min"
        if plan.get("operation") == "correlation":
            return None
        if plan.get("having"):
            return None
        if any(isinstance(m, dict) and m.get("condition") for m in (plan.get("metrics") or [])):
            return None
        if requested_function and named and plan.get("operation") in {"aggregate", "group_by", "top_n"}:
            categorical_terms = ("department", "location", "gender", "role", "title", "designation", "team", "country", "manager_id", "status", "marital", "employment", "period", "email", "first_name", "last_name")
            metric_candidates = [column for column in named
                                 if not any(term in column.lower() for term in categorical_terms)]
            # A follow-up such as "Which department has the highest average?"
            # names a grouping dimension, not a new metric column. In that case
            # the plan's metric column is still checked by the batch schema/tool.
            employee_count_intent = AnalystNodes._is_employee_count_request(text)
            target = None if employee_count_intent else (metric_candidates[-1] if metric_candidates else None)
            metric_columns = [str(item.get("column") or "") for item in metrics if isinstance(item, dict)]
            if employee_count_intent:
                identifier_keys = {
                    re.sub(r"[^a-z0-9]+", "", str(column).casefold())
                    for column in AnalystNodes._infer_column_roles(context).get("identifiers", [])
                }
                has_matching_metric = any(
                    isinstance(item, dict) and item.get("function") == "count_distinct"
                    and re.sub(r"[^a-z0-9]+", "", str(item.get("column") or "").casefold()) in identifier_keys
                    for item in metrics
                )
            else:
                has_matching_metric = any(
                    isinstance(item, dict) and item.get("function") == requested_function
                    and (target is None or re.sub(r"[^a-z0-9]+", "", str(item.get("column") or "").lower())
                         == re.sub(r"[^a-z0-9]+", "", target.lower()))
                    for item in metrics
                )
            if len(metric_candidates) >= 2 and re.search(r"\b(compare|comparison)\b", text) and len(metrics) >= 2:
                return None
            requested_multi = sum(1 for pat in (
                r"\b(?:average|avg|mean)\b",
                r"\b(?:sum|total|expenditure|spending)\b",
                r"\bmedian\b",
                r"\b(?:minimum|min)\b",
                r"\b(?:maximum|max)\b",
                r"\b(?:standard deviation|stddev)\b",
            ) if re.search(pat, text))
            allow_multi = requested_multi > 1 or bool(re.search(
                r"\b(distribution|analysis|analyse|analyze|breakdown|compare|comparison|spread|range|headcount|employee count)\b",
                text,
            ))
            if (not has_matching_metric or (len(metrics) != 1 and not allow_multi)):
                detail = f" on the requested {target} column" if target else ""
                return f"The analysis plan does not use {requested_function.upper()}{detail}. Please retry."
        return None

    @staticmethod
    def start_request(state: AnalystState) -> dict[str, Any]:
        """Clear per-turn values while preserving the prior intent for follow-ups."""
        previous = state.get("intent") or state.get("previous_intent") or ""
        previous_plan = state.get("analysis_plan") or state.get("previous_analysis_plan") or {}
        history = state.get("messages", [])
        old_messages = history[:-8]
        update = {
            "previous_intent": previous,
            "previous_analysis_plan": previous_plan,
            "pending_question": state.get("pending_question", ""),
            "analysis_plan": {},
            "intent": "",
            "column": None,
            "selected_tool": "",
            "dataset_context": {},
            "supporting_data": None,
            "answer": "",
            "error_code": "",
            "error_message": "",
            "model_status": "",
        }
        if old_messages:
            update["messages"] = [RemoveMessage(id=message.id) for message in old_messages if message.id]
        return update

    @_timed_stage("planning")
    def understand_question(self, state: AnalystState) -> dict[str, Any]:
        question = state.get("question", "")
        planning_question = question
        clarification_plan = state.get("previous_analysis_plan", {}) or {}
        pending_question = state.get("pending_question", "")
        clarification_text = str(clarification_plan.get("clarification") or "")
        is_yes_no = bool(re.fullmatch(r"\s*(?:yes|yeah|yep|no|nope|correct|that is right)\s*[.!]?\s*", question, re.I))
        binary_prompt = bool(
            re.search(r"\b(?:do you mean|should I|would you like)\b", clarification_text, re.I)
            and not re.search(r"\bor\b|\b(?:either|which one|choose)\b", clarification_text, re.I)
        )
        resolving_clarification = bool(is_yes_no and pending_question and binary_prompt)
        if resolving_clarification:
            planning_question = (
                f"Original request: {pending_question}\n"
                f"Clarification asked: {clarification_text}\n"
                f"User answered: {question.strip()}"
            )
        prior = state.get("intent") or state.get("previous_intent")
        deterministic_quality_intent, quality_column = classify_question(planning_question, prior)
        if (deterministic_quality_intent in {"employee_status", "employee_lookup"}
                and not (deterministic_quality_intent == "employee_status"
                         and re.search(r"\b(earning|salary|pay|income|more than|greater than|over|above|less than|below|under|between|in\s+[a-z]+)\b", planning_question, re.I))):
            return {"intent": deterministic_quality_intent, "column": quality_column,
                    "previous_intent": prior or "", "model_status": "deterministic_schema_lookup"}
        context = state.get("dataset_context", {})
        # Keep explicitly valid-only counts on the pipeline quality path, but
        # let ordinary employee-count questions reach the schema-backed plan.
        # The quality tool's valid-row total is not interchangeable with a
        # distinct employee count across the selected batch.
        if deterministic_quality_intent == "valid_employee_count":
            if self._has_count_qualifier(planning_question, context):
                pass
            else:
                return {"intent": "valid_employee_count", "column": None,
                        "previous_intent": prior or "", "model_status": "deterministic_schema_count"}
        if deterministic_quality_intent in {
            "missing_values", "missing_by_column", "valid_records", "invalid_records",
            "invalid_values", "invalid_by_column", "duplicates", "quality_report",
        }:
            return {"intent": deterministic_quality_intent, "column": quality_column,
                    "previous_intent": prior or "", "model_status": "deterministic_quality"}
        if deterministic_quality_intent in {"total_columns", "column_types"}:
            return {"intent": deterministic_quality_intent, "column": None,
                    "previous_intent": prior or "", "model_status": "deterministic_schema_count"}
        if self._is_overall_insights_request(planning_question):
            return {"intent": "dynamic_analysis", "analysis_plan": {"operation": "insights"},
                    "previous_intent": prior or "", "model_status": "deterministic_schema_insights"}
        clarification = None if resolving_clarification else self._ambiguous_count_clarification(planning_question, context)
        if clarification:
            return {"intent": "dynamic_analysis", "analysis_plan": {
                "operation": "clarify", "clarification": clarification,
            }, "pending_question": question, "previous_intent": prior or "", "model_status": "deterministic_clarification"}
        lookup_plan = self._explicit_record_lookup(planning_question, context)
        if lookup_plan:
            return {"intent": "dynamic_analysis", "analysis_plan": lookup_plan,
                    "pending_question": "", "previous_intent": prior or "", "model_status": "deterministic_lookup"}
        # Compile unambiguous analytical requests before the model. The resulting
        # plan still goes through the normal schema and SQL validators.
        text = planning_question.casefold()
        if (not resolving_clarification and not self._is_contextual_followup(planning_question)
                and not state.get("previous_analysis_plan")):
            ordinary_plan = self._schema_grounded_ordinary_plan(planning_question, context)
            if ordinary_plan is not None:
                ordinary_plan = self._complete_observed_category_filters(
                    planning_question, ordinary_plan, context,
                )
            if ordinary_plan is not None and not self._validate_plan_semantics(
                    planning_question, ordinary_plan, context
            ):
                return {
                    "intent": "dynamic_analysis",
                    "analysis_plan": ordinary_plan,
                    "pending_question": "",
                    "previous_intent": prior or "",
                    "model_status": "deterministic_schema_plan",
                }
        simple_measure = bool(
            re.search(r"\b(salary|salaries|income|pay|compensation|earnings|ctc|package|remuneration)\b", text)
            and (
                re.search(r"\b(bands?|brackets?|analysis|analyse|analyze|distribution|breakdown|overview|outlier|outliers|anomal|unusual)\b", text)
                or re.search(r"\b(in|per|for|of)\s+each\b", text)
                or re.search(r"\b(against|versus|vs\.?|compared?\s+to|relative\s+to)\b.*\b(average|avg|mean)\b", text)
                or (re.search(r"\b(expenditure|spend|spending)\b", text)
                    and re.search(r"\b(department|location|headcount|group|by)\b", text))
                or (re.search(r"\b(compare|comparison)\b", text)
                    and re.search(r"\bby\b.*\band\b\s+(?:department|division|team|location|city|office|site|role|job_role|job_title|gender|employment_status|status)\b", text))
                or (re.search(r"\b(compare|comparison)\b", text)
                    and re.search(r"\b(headcount|employee count|number of employees)\b", text)
                    and re.search(r"\b(across|by|per|each)\b", text))
                or (re.search(r"\bmedian\b", text) and re.search(r"\b(across|for|of)\s+all\b", text))
                or (re.search(r"\b(employees?|people|staff|workers?)\b", text)
                    and re.search(r"\b(above|greater than|more than|over|higher than|exceed(?:s|ing)?)\b", text)
                    and re.search(r"\b(average|avg|mean)\b", text))
                or (re.search(r"\b(employee|employees|person|worker|staff)\b", text)
                    and re.search(r"\b(highest|maximum|max|lowest|minimum|min)\b", text)
                    and not re.search(r"\b(?:top|bottom)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", text))
                or (re.search(r"\btop\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", text)
                    and re.search(r"\b(average|avg|mean)\b", text)
                    and re.search(r"\b(by|per|each|department|location)\b", text)
                    and not re.search(r"\b\d+\b", text))
                or (re.search(r"[- ]wise\b", text) and re.search(r"\b(analysis|distribution|breakdown|average|avg|mean|total|sum|expenditure|spend|min|max|highest|lowest|percentages?|percent)\b", text))
                or (re.search(r"\b(sum|total)\b", text) and re.search(r"\b(average|avg|mean|minimum|min|maximum|max|median)\b", text))
                or bool(re.search(r"\bcompare|comparison\b", text) and re.search(r"\bbetween\b.+\band\b", text))
                or bool(re.search(r"\b(having|with)\s+(more than|greater than|over|above|at least|less than|fewer than|below|under|at most)\s+\d", text))
                or bool(re.search(r"\b(average|avg|mean|total|sum)\s+(?:salary|salaries|pay|compensation|income)\s+(?:is\s+)?(more than|greater than|over|above|at least|less than|below|under|at most)\s+\d", text))
                or bool(re.search(r"\b(earn|earning|make|making)\s+(more than|greater than|over|above|at least|less than|below|under|at most)\s+\d", text))
            )
        )
        simple_special = bool(re.search(
            r"\b(days attended|attended days|absences?|joinings?|resigned|resignations|"
            r"high headcount|high number of employees|large workforce|"
            r"low attendance|lowest attendance|poor attendance|worst attendance)\b", text,
        ) or (re.search(r"\b(if|suppose|hypothetically|projected|forecast|proposed)\b", text)
              and re.search(r"\b(hire|hires|join|joins|employees?|salary|salaries|budget|increase|raise|hike)\b", text))
            or bool(re.search(r"\b(correlation|correlated|relationship)\s+(?:between|of)\b", text))
            or bool(re.search(r"\bbetween\s+\d{4}-\d{2}-\d{2}\s+and\s+\d{4}-\d{2}-\d{2}\b", text))
            or (bool(re.search(r"\b(?:hired|joined|hire|join|hires|joinings?)\b", text))
                and bool(re.search(r"\bin\s+\d{4}\b", text))
                and bool(re.search(r"\b(how many|count|number of|total)\b", text)))
            or (bool(re.search(r"\b(?:how many|count|number of)\b", text))
                and bool(re.search(r"\bborn\s+(?:after|before|in)\s+\d{4}\b|\bborn\s+between\s+\d{4}\s+and\s+\d{4}\b", text)))
            or bool(re.search(r"\b(?:top|bottom)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:employees?|staff|workers?|people)\s+(?:by|ordered by|sorted by)\b", text))
            or (bool(re.search(r"\b(?:how many|count|number of)\b.*\bemployees?\b.*\b(active|inactive)\b", text))
                and not bool(re.search(r"\bactive\s+and\s+inactive\b", text)))
            or bool(re.search(r"\b(percentage|percent|%)\s+of\s+(?:employees?|people|staff|workers?)\s+(?:work|are|live|located|based)\s+(?:in|at)\b", text))
            or bool(re.search(r"\b(?:having|with)\s+(more than|greater than|over|above|at least|less than|fewer than|below|under|at most)\s+\d", text))
            or bool(re.search(r"\b(?:how many|number of|count)\b.*\b(?:earn|earning|make|making|salary|pay|income)\b.*\b(?:over|above|greater than|more than|at least|under|below|less than|at most)\s+\d", text))
            or (bool(re.search(r"\b(sum|total)\b", text)) and bool(re.search(r"\b(average|avg|mean|minimum|min|maximum|max|median)\b", text)) and bool(re.search(r"\b(by|per|each|across)\b", text)))
            or (re.search(r"\b(compare|comparison)\b", text)
                and self._is_employee_count_request(text)
                and re.search(r"\b(across|by|per|each)\b", text)
                and not re.search(r"\b(salary|pay|income|compensation|ctc|attrition|where|with)\b", text))
            or (re.search(r"\b(monthly|yearly|annual|quarterly|each year|per year|every year|which year|trend|trends)\b", text)
                and re.search(r"\b(hiring|hires?|hired|joinings?|joined|recruitment)\b", text))
            or (re.search(r"\b(average|avg|mean)\s+attendance\b", text)
                and re.search(r"\b(by|per|each|across)\b", text))
            or (re.search(r"\b(percentage|percentages|percent|share|proportion)\b", text)
                and re.search(r"\b(employee|employees|people|staff|workers?)\b", text)
                and re.search(r"\b(each|by|per|across|wise)\b", text)
                and not re.search(r"\b(attrition|resigned|left|stayed|where|with)\b", text)))
        if simple_measure or simple_special:
            simple_plan = self._simple_schema_plan(planning_question, context)
            if simple_plan is not None:
                simple_plan = self._complete_observed_category_filters(
                    planning_question, simple_plan, context,
                )
            # The compact planner can recognize one part of a compound
            # request (for example a salary threshold) while omitting another
            # part (such as a hire-date condition). Route only complete plans;
            # otherwise continue to the multi-condition record filter planner.
            if simple_plan is not None and not self._validate_plan_semantics(
                planning_question, simple_plan, context,
            ):
                return {"intent": "dynamic_analysis", "analysis_plan": simple_plan,
                        "pending_question": planning_question if simple_plan.get("operation") == "clarify" else "",
                        "previous_intent": prior or "", "model_status": "deterministic_schema_plan"}
        record_filter_plan = self._deterministic_record_filter_plan(planning_question, context)
        if record_filter_plan:
            return {"intent": "dynamic_analysis", "analysis_plan": record_filter_plan,
                    "pending_question": "", "previous_intent": prior or "",
                    "model_status": "deterministic_schema_filter"}
        if deterministic_quality_intent == "total_rows":
            return {"intent": "total_rows", "column": None,
                    "previous_intent": prior or "", "model_status": "deterministic_quality"}
        if (self._simple_grouped_employee_count_request(planning_question.casefold())
                and not self._simple_ranked_employee_count_request(planning_question.casefold())
                and not re.search(r"\b(earn|earning|more than|greater than|over|above|less than|below|under|having|with|where)\b", planning_question.casefold())):
            summary_intent = ("department_summary" if re.search(
                r"\b(departments?|divisions?|teams?|business units?)\b", planning_question, re.I,
            ) else "location_summary")
            return {"intent": summary_intent, "column": None,
                    "previous_intent": prior or "", "model_status": "deterministic_grouped_count"}
        summary_count_question = (
            self._simple_grouped_employee_count_request(planning_question.casefold())
            or bool(re.search(r"\bbar chart\b", planning_question, re.I))
            or bool(re.search(
                r"\bwhich\s+(?:department|location|team|job role)\b.*\bhighest number of employees\b",
                planning_question, re.I,
            ))
        )
        if (summary_count_question
                and deterministic_quality_intent in {"department_summary", "location_summary"}
                and self._is_employee_count_request(planning_question.casefold())
                and not re.search(r"\b(average|avg|mean|sum|salary|income|pay|compensation|percentage|percent|where|filter)\b",
                                  planning_question.casefold())):
            return {"intent": deterministic_quality_intent, "column": None,
                    "previous_intent": prior or "", "model_status": "deterministic_grouped_count"}
        if (deterministic_quality_intent == "employee_count"
                and self._simple_schema_question(planning_question)
                and self._is_employee_count_request(planning_question.casefold())
                and not self._has_count_qualifier(planning_question, context)
                and not self._simple_ranked_employee_count_request(planning_question.casefold())):
            # Counts are sourced by the schema-aware warehouse tool, which reports
            # source rows, valid identifiers, and duplicate/rejected rows separately.
            return {"intent": "employee_count", "column": None,
                    "previous_intent": prior or "", "model_status": "deterministic_schema_count"}
        if self.model is not None and hasattr(self.model, "with_structured_output"):
            try:
                is_followup = resolving_clarification or self._is_contextual_followup(planning_question)
                payload = {
                    "question": _redact_planner_question(planning_question),
                    "dataset_schema": context.get("columns", []),
                    "column_roles": self._infer_column_roles(context),
                    "semantic_mappings": context.get("semantic_mappings", []),
                }
                planner_messages = [
                    SystemMessage(content=PLANNER_PROMPT),
                    HumanMessage(content=json.dumps(payload, default=str, ensure_ascii=False)),
                ]
                local_structured_diagnostics = (
                    os.getenv("HR_ANALYST_LOCAL_STRUCTURED_DIAGNOSTICS", "").strip() == "1"
                )
                if local_structured_diagnostics:
                    plan = _invoke_planner_with_local_diagnostics(self.model, planner_messages)
                else:
                    planner = self.model.with_structured_output(PlannerAnalysisPlan)
                    plan = _invoke_timed("planner", planner, planner_messages)
                plan_data = (
                    plan.model_dump(exclude_none=True) if isinstance(plan, BaseModel)
                    else AnalysisPlan.model_validate(plan).model_dump(exclude_none=True)
                )
                if local_structured_diagnostics:
                    logger.warning("local_structured_output_application_fields %s",
                                   json.dumps(_field_shape(plan_data), sort_keys=True))
                if is_followup and not resolving_clarification:
                    plan_data = self._inherit_followup_ranking_plan(
                        planning_question, plan_data, state.get("previous_analysis_plan", {}), context,
                    )
                normalized_plan = self._normalize_ranking_plan(planning_question, plan_data)
                normalized_plan = self._complete_observed_category_filters(
                    planning_question, normalized_plan, context,
                )
                # Ignore planner-invented row limits. Only bound a result when
                # the user asked for a concrete top/bottom/first/last/highest N.
                explicit_limit = re.search(
                    r"\b(?:top|bottom|first|last|highest|lowest)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b",
                    planning_question, re.I,
                )
                if explicit_limit:
                    limit_words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                                   "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
                    requested = explicit_limit.group(1).casefold()
                    normalized_plan["limit"] = min(int(requested) if requested.isdigit() else limit_words[requested], 100)
                elif plan_data.get("operation") == "records":
                    normalized_plan["limit"] = None
                elif (plan_data.get("operation") == "top_n"
                      and re.search(r"\b(?:which|who|what)\b.*\b(?:highest|lowest|most|fewest)\b",
                                    planning_question, re.I)):
                    normalized_plan["limit"] = 1
                elif plan_data.get("operation") in {"group_by", "top_n"}:
                    normalized_plan["limit"] = None
                plan_data["limit"] = normalized_plan.get("limit")
                planning_error = None if resolving_clarification else self._ranking_plan_error(planning_question, normalized_plan, context)
                if not resolving_clarification:
                    planning_error = planning_error or self._analysis_intent_error(planning_question, normalized_plan, context)
                if resolving_clarification:
                    repaired = None
                else:
                    previous_plan = state.get("previous_analysis_plan", {}) if is_followup else {}
                    legacy_plan = self._repairable_structured_plan(
                        planning_question, context, previous_plan,
                    )
                    general_plan = self._general_schema_plan(planning_question, context)
                    repaired = self._select_schema_fallback(
                        planning_question, legacy_plan, general_plan,
                    )
                    if repaired is None and not re.search(
                        r"\b(attrition|turnover|left|departed|resigned)\b", planning_question, re.I,
                    ):
                        repaired = (
                            self._simple_schema_plan(planning_question, context)
                            or self._deterministic_record_filter_plan(planning_question, context)
                        )
                llm_semantic_err = (
                    None if resolving_clarification
                    else self._validate_plan_semantics(planning_question, normalized_plan, context)
                )
                planning_error = planning_error or llm_semantic_err
                repaired_valid = (
                    repaired is not None
                    and not self._validate_plan_semantics(planning_question, repaired, context)
                )
                if planning_error and not resolving_clarification and not local_structured_diagnostics and not repaired_valid:
                    try:
                        retry_messages = [
                            *planner_messages,
                            HumanMessage(content=(
                                f"Your previous plan was rejected: {planning_error} "
                                "Fix the AnalysisPlan so it accurately answers the question using exact schema columns and required filters/metrics."
                            )),
                        ]
                        planner = self.model.with_structured_output(PlannerAnalysisPlan)
                        retry_plan = _invoke_timed("planner", planner, retry_messages)
                        retry_data = (
                            retry_plan.model_dump(exclude_none=True) if isinstance(retry_plan, BaseModel)
                            else AnalysisPlan.model_validate(retry_plan).model_dump(exclude_none=True)
                        )
                        retry_normalized = self._normalize_ranking_plan(planning_question, retry_data)
                        retry_err = (
                            self._ranking_plan_error(planning_question, retry_normalized, context)
                            or self._analysis_intent_error(planning_question, retry_normalized, context)
                            or self._validate_plan_semantics(planning_question, retry_normalized, context)
                        )
                        if not retry_err:
                            plan_data = retry_data
                            normalized_plan = retry_normalized
                            llm_semantic_err = None
                            planning_error = None
                    except Exception as retry_exc:
                        provider_name = getattr(self.model, "last_used_provider", None) or self.config.provider
                        model_name = getattr(self.model, "last_used_model", None) or self.config.model
                        logger.warning(
                            "analyst_planner_retry_failed provider=%s model=%s error_type=%s status_code=%s",
                            provider_name, model_name,
                            type(retry_exc).__name__, llm_error_status(retry_exc),
                        )
                if repaired is not None and (
                    planning_error
                    or (not normalized_plan.get("filters") and repaired.get("filters"))
                    or (not llm_semantic_err and not normalized_plan.get("filters")
                        and not self._matches_repaired_plan(
                            normalized_plan, repaired,
                            strict_operation=self._is_employee_count_request(
                                re.sub(r"[^a-z0-9]+", " ", planning_question.lower()).strip()
                            ),
                        ))
                ):
                    if not self._validate_plan_semantics(planning_question, repaired, context):
                        plan_data = repaired
                logger.info(
                    "analyst_plan_selected request_id=%s batch_id=%s operation=%s group_by=%s filters=%s sort_by=%s sort_direction=%s limit=%s deterministic_used=%s semantic_ok=%s",
                    current_diagnostic_context().get("request_id", ""),
                    state.get("batch_id", ""),
                    plan_data.get("operation"),
                    ",".join(plan_data.get("group_by") or []),
                    ",".join(f"{f.get('column')}:{f.get('operator')}" for f in (plan_data.get("filters") or []) if isinstance(f, dict)),
                    plan_data.get("sort_by"),
                    plan_data.get("sort_direction"),
                    plan_data.get("limit"),
                    plan_data is repaired,
                    not bool(self._validate_plan_semantics(planning_question, plan_data, context)),
                )
                return {"analysis_plan": plan_data, "intent": "dynamic_analysis", "column": None,
                        "pending_question": planning_question if plan_data.get("operation") == "clarify" else "",
                        "previous_intent": prior or "", "model_status": "planned"}
            except Exception as exc:
                provider_name = getattr(self.model, "last_used_provider", None) or self.config.provider
                model_name = getattr(self.model, "last_used_model", None) or self.config.model
                err_status = llm_error_status(exc)
                logger.warning(
                    "analyst_planner_unavailable provider=%s model=%s error_type=%s status_code=%s",
                    provider_name, model_name, type(exc).__name__, err_status,
                )
                if type(exc).__name__ in {"ValidationError", "OutputParserException"}:
                    repaired = self._repairable_structured_plan(
                        planning_question, context,
                        state.get("previous_analysis_plan", {})
                        if self._is_contextual_followup(planning_question) else {},
                    )
                    if repaired is not None:
                        return {
                            "analysis_plan": repaired, "intent": "dynamic_analysis", "column": None,
                            "pending_question": planning_question if repaired.get("operation") == "clarify" else "",
                            "previous_intent": prior or "", "model_status": "repaired",
                        }
                # A model timeout/unavailable provider must not block an
                # unambiguous schema-grounded plan. This compiler emits only a
                # structured plan; normal plan/schema/SQL validation still runs.
                legacy_plan = self._repairable_structured_plan(
                    planning_question, context,
                    state.get("previous_analysis_plan", {})
                    if self._is_contextual_followup(planning_question) else {},
                )
                general_plan = self._general_schema_plan(planning_question, context)
                repaired = self._select_schema_fallback(planning_question, legacy_plan, general_plan)
                if repaired is None:
                    repaired = self._simple_schema_plan(planning_question, context)
                if repaired is None:
                    repaired = self._deterministic_record_filter_plan(planning_question, context)
                if repaired is not None:
                    repaired = self._complete_observed_category_filters(
                        planning_question, repaired, context,
                    )
                if repaired is not None and self._validate_plan_semantics(planning_question, repaired, context):
                    repaired = None
                if repaired is not None:
                    logger.info("analyst_deterministic_plan_fallback request_id=%s batch_id=%s operation=%s reason=%s",
                                current_diagnostic_context().get("request_id", ""),
                                state.get("batch_id", ""), repaired.get("operation"), type(exc).__name__)
                    return {
                        "analysis_plan": repaired, "intent": "dynamic_analysis", "column": None,
                        "pending_question": planning_question if repaired.get("operation") == "clarify" else "",
                        "previous_intent": prior or "", "model_status": "deterministic_schema_fallback",
                    }
                fallback_intent, fallback_column = classify_question(planning_question, prior)
                if (fallback_intent != "unsupported"
                        and not self._requires_dynamic_planner(planning_question, fallback_intent)
                        and not (fallback_intent in {"employee_count", "valid_employee_count"}
                                 and self._has_count_qualifier(planning_question, context))):
                    return {"intent": fallback_intent, "column": fallback_column,
                            "previous_intent": prior or "", "model_status": "fallback"}
                if self._is_clearly_unrelated_question(planning_question, context):
                    return {
                        "analysis_plan": {"operation": "unrelated"},
                        "intent": "dynamic_analysis",
                        "column": None,
                        "pending_question": "",
                        "previous_intent": prior or "",
                        "model_status": "deterministic_scope_guard",
                    }
                provider_name = getattr(self.model, "last_used_provider", None) or self.config.provider
                err_category, _retryable, err_status, _retry_after = classify_llm_error(exc)
                reason_detail = f"{provider_name}:{type(exc).__name__}"
                if err_status is not None:
                    reason_detail += f" (status {err_status})"
                if err_category != "unknown":
                    reason_detail += f" [{err_category}]"
                return self._dynamic_unavailable(reason_detail)
        # The provider may be intentionally disabled. Continue to answer
        # supported aggregations from discovered schema using the same safe
        # analysis-plan executor.
        legacy_plan = self._repairable_structured_plan(
            planning_question, context,
            state.get("previous_analysis_plan", {})
            if self._is_contextual_followup(planning_question) else {},
        )
        general_plan = self._general_schema_plan(planning_question, context)
        deterministic_plan = self._select_schema_fallback(planning_question, legacy_plan, general_plan)
        if deterministic_plan is None and self._simple_schema_question(planning_question):
            deterministic_plan = self._simple_schema_plan(planning_question, context)
        if deterministic_plan is not None:
            deterministic_plan = self._complete_observed_category_filters(
                planning_question, deterministic_plan, context,
            )
            semantic_error = self._validate_plan_semantics(planning_question, deterministic_plan, context)
            if semantic_error:
                return {"analysis_plan": {"operation": "clarify", "clarification": semantic_error},
                        "intent": "dynamic_analysis", "column": None,
                        "previous_intent": prior or "", "model_status": "deterministic_clarification"}
            return {"analysis_plan": deterministic_plan, "intent": "dynamic_analysis", "column": None,
                    "pending_question": planning_question if deterministic_plan.get("operation") == "clarify" else "",
                    "previous_intent": prior or "", "model_status": "deterministic_schema_plan"}
        intent, column = classify_question(planning_question, prior)
        if self._requires_dynamic_planner(planning_question, intent):
            return self._dynamic_unavailable()
        return {"intent": intent, "column": column, "previous_intent": prior or ""}

    @_timed_stage("schema_and_mapping")
    def dataset_context(self, state: AnalystState) -> dict[str, Any]:
        try:
            batch_id = state.get("batch_id", "")
            simple_context = getattr(self.tools, "get_simple_dataset_context", None)
            if self._simple_schema_question(state.get("question", "")) and callable(simple_context):
                context = simple_context(batch_id)
            else:
                context = self.tools.get_dataset_context(batch_id)
        except NoDatasetSelected as exc:
            return {"error_code": exc.code, "error_message": str(exc)}
        except PipelineNotComplete as exc:
            return {"error_code": exc.code, "error_message": str(exc)}
        except AnalystDataError as exc:
            return {"error_code": exc.code, "error_message": str(exc)}
        except Exception as exc:
            context = current_diagnostic_context()
            logger.error(
                "analyst_context_failed request_id=%s batch_id=%s stage=schema_discovery error_type=%s",
                context.get("request_id", ""), state.get("batch_id", ""), type(exc).__name__,
            )
            return {"error_code": "SNOWFLAKE_UNAVAILABLE", "error_message": "I could not read the selected upload from Snowflake. Check the backend connection and try again."}

        logger.info("analyst_schema_discovered request_id=%s batch_id=%s table=%s column_count=%d columns=%s",
                    current_diagnostic_context().get("request_id", ""), context.get("batch_id", ""),
                    "WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD", len(context.get("columns", [])),
                    ",".join(sorted(str(column.get("name", "")) for column in context.get("columns", []))))

        # Schema discovery is enough for safe analysis. Semantic mappings are
        # optional; a provider or PostgreSQL failure must not erase usable context.
        try:
            inferred_roles = self._infer_column_roles(context)
            needs_llm_mapping = not any(
                inferred_roles.get(role_key)
                for role_key in ("identifiers", "departments", "locations", "salary_or_compensation", "dates")
            )
            if (not self._simple_schema_question(state.get("question", ""))
                    and needs_llm_mapping
                    and not context.get("semantic_mappings") and self.model is not None
                    and hasattr(self.model, "with_structured_output")):
                payload = {"schema": context["columns"]}
                mapper = self.model.with_structured_output(SemanticMappingSet)
                mapped = _invoke_timed("semantic_mapping", mapper, [
                    SystemMessage(content="Infer conservative business meanings and synonyms for columns in the supplied schema only. Never merge distinct concepts. Use exact physical column_name. Do not infer from identifiers or personal data. Return only structured mappings."),
                    HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
                ])
                candidates = mapped.model_dump().get("mappings", [])
                schema = {str(column["name"]).casefold() for column in context["columns"]}
                valid, seen = [], {}
                for item in candidates:
                    column = str(item.get("column_name", "")).casefold()
                    if column not in schema:
                        continue
                    types = next(c.get("stored_types", []) for c in context["columns"] if c["name"].casefold() == column)
                    aliases = [str(alias).strip()[:80] for alias in item.get("aliases", []) if str(alias).strip()]
                    semantic_name = str(item.get("semantic_name", "")).strip()[:80]
                    if not semantic_name:
                        continue
                    mapping = {"column_name": column, "semantic_name": semantic_name,
                               "aliases": aliases, "profile": {"stored_types": types}}
                    for alias in [semantic_name, *aliases]:
                        normalized = re.sub(r"[^a-z0-9]+", " ", alias.casefold()).strip()
                        if normalized:
                            seen.setdefault(normalized, set()).add(column)
                    valid.append(mapping)
                ambiguous = {alias for alias, columns in seen.items() if len(columns) > 1}
                for mapping in valid:
                    mapping["aliases"] = [alias for alias in mapping["aliases"]
                        if re.sub(r"[^a-z0-9]+", " ", alias.casefold()).strip() not in ambiguous]
                context["semantic_mappings"] = [mapping for mapping in valid if mapping["aliases"]]
                if context["semantic_mappings"]:
                    from .persistence import save_mappings
                    save_mappings(context["batch_id"], context["semantic_mappings"], context["columns"])
        except Exception:
            logger.warning("analyst_semantic_enrichment_unavailable batch_id=%s; using discovered schema",
                           context.get("batch_id", ""), exc_info=True)
        try:
            self.tools.cache_dataset_context(context)
        except (AttributeError, TypeError, ValueError):
            pass
        return {"dataset_context": context}

    @staticmethod
    def _validate_plan_semantics(question: str, plan: dict[str, Any], context: dict[str, Any]) -> str | None:
        """Verify that filtered/grouped questions retain their required semantic conditions."""
        text = re.sub(r"\s+", " ", (question or "").strip().lower())
        op = str(plan.get("operation") or "")
        if op == "row_count":
            if AnalystNodes._is_employee_count_request(text):
                return "A source-row count cannot answer an employee count; use the discovered distinct employee identifier."
            if plan.get("filters"):
                return "A total source-row count cannot apply filters; use a validated filtered aggregation instead."
            return None
        if op in {"clarify", "unrelated", "summary", "schema", "quality", "insights", "multi_step"}:
            return None
        filters = [f for f in (plan.get("filters") or []) if isinstance(f, dict)]
        filter_cols = {str(f.get("column") or "").lower() for f in filters}
        metrics = [m for m in (plan.get("metrics") or []) if isinstance(m, dict)]
        has_conditional_metric = any(isinstance(m.get("condition"), dict) for m in metrics)
        mappings = [item for item in context.get("semantic_mappings", []) or [] if isinstance(item, dict)]

        def column_matches(column: str, terms: tuple[str, ...]) -> bool:
            physical = re.sub(r"[^a-z0-9]+", "", str(column).casefold())
            if any(term in physical for term in terms):
                return True
            for mapping in mappings:
                if str(mapping.get("column_name", "")).casefold() != str(column).casefold():
                    continue
                labels = [mapping.get("semantic_name", ""), *(mapping.get("aliases", []) or [])]
                if any(any(term in re.sub(r"[^a-z0-9]+", "", str(label).casefold())
                           for term in terms) for label in labels):
                    return True
            return False

        employee_count_request = AnalystNodes._is_employee_count_request(text)
        identifier_columns = list(AnalystNodes._infer_column_roles(context).get("identifiers", []))
        schema_names = {
            str(item.get("name", "")).casefold()
            for item in context.get("columns", []) or []
            if isinstance(item, dict) and item.get("name")
        }
        # Include only batch-validated mapping targets. This covers datasets
        # whose physical ID name is opaque but whose persisted semantic mapping
        # identifies it as an employee/person identifier.
        for mapping in mappings:
            physical = str(mapping.get("column_name") or "")
            labels = [mapping.get("semantic_name", ""), *(mapping.get("aliases", []) or [])]
            if (physical.casefold() in schema_names and any(re.search(
                    r"\b(?:employee|person|staff|worker)\s*(?:id|identifier|number|key|reference)\b",
                    str(label), re.I,
            ) for label in labels)):
                identifier_columns.append(physical)
        identifier_columns = list(dict.fromkeys(identifier_columns))
        if employee_count_request and op in {"aggregate", "group_by", "top_n", "date_trend"}:
            if len(identifier_columns) != 1:
                return (
                    "I cannot verify a distinct employee count because the selected dataset does not expose "
                    "one unambiguous employee identifier. Please ask for a source-row count or provide a valid identifier mapping."
                )
            if not any(
                str(metric.get("function", "")).casefold() == "count_distinct"
                and str(metric.get("column", "")).casefold() == identifier_columns[0].casefold()
                for metric in metrics
            ):
                return (
                    "An employee-count analysis must count distinct values in the discovered identifier column "
                    f"{identifier_columns[0]}; COUNT(*) would count rows instead."
                )
        if (
            re.search(r"\b(?:male\s+and\s+female|female\s+and\s+male|men\s+and\s+women|women\s+and\s+men|gender[- ]wise|by\s+gender|per\s+gender)\b", text)
            and op in {"aggregate", "row_count"}
            and not plan.get("group_by")
        ):
            return "A gender-count breakdown must group by the gender column rather than returning a single total count."

        if employee_count_request and AnalystNodes._has_explicit_count_scope(text):
            filter_values = [re.sub(r"\s+", " ", str(item.get("value", "")).strip().casefold())
                             for item in filters if item.get("value") is not None]
            for expected_value in AnalystNodes._explicit_count_scope_values(question, context):
                normalized = re.sub(r"\s+", " ", expected_value.strip().casefold())
                if normalized not in filter_values:
                    return f"The filtered employee-count plan omitted the requested condition value '{expected_value}'."

        # The batch context includes bounded, non-PII category profiles. Use them
        # to verify every literal category named in a question, including gender,
        # status, location, and role filters that do not use the word "in".
        represented_categories = {
            (str(item.get("column", "")).casefold(),
             re.sub(r"[^a-z0-9]+", " ", str(item.get("value", "")).casefold()).strip())
            for item in filters if isinstance(item, dict) and item.get("value") is not None
        }
        for metric in metrics:
            condition = metric.get("condition") if isinstance(metric, dict) else None
            if isinstance(condition, dict) and condition.get("column") and condition.get("value") is not None:
                represented_categories.add((str(condition["column"]).casefold(),
                    re.sub(r"[^a-z0-9]+", " ", str(condition["value"]).casefold()).strip()))
        for expected_column, expected_value in AnalystNodes._observed_category_conditions(question, context):
            normalized_value = re.sub(r"[^a-z0-9]+", " ", expected_value.casefold()).strip()
            if (expected_column.casefold(), normalized_value) not in represented_categories:
                return (
                    "The analysis plan omitted the observed category condition "
                    f"{expected_column} = {expected_value}."
                )

        numeric_condition = AnalystNodes._requested_numeric_condition(question, context)
        if numeric_condition:
            expected_column, expected_operator, expected_value = numeric_condition
            matching = any(
                str(item.get("column", "")).casefold() == expected_column.casefold()
                and str(item.get("operator", "")).casefold() == expected_operator
                and re.sub(r"[^0-9.]", "", str(item.get("value", ""))) == expected_value
                for item in filters
            )
            if not matching:
                for h_item in (plan.get("having") or []):
                    if not isinstance(h_item, dict):
                        continue
                    h_match = re.fullmatch(r"metric_([1-9][0-9]*)", str(h_item.get("metric") or ""))
                    if not h_match:
                        continue
                    m_idx = int(h_match.group(1)) - 1
                    if (0 <= m_idx < len(metrics)
                            and str(metrics[m_idx].get("column", "")).casefold() == expected_column.casefold()
                            and str(h_item.get("operator", "")).casefold() == expected_operator):
                        try:
                            if float(h_item.get("value")) == float(expected_value):
                                matching = True
                                break
                        except (TypeError, ValueError):
                            pass
            if not matching:
                matching = any(
                    isinstance(metric.get("condition"), dict)
                    and str(metric["condition"].get("column", "")).casefold() == expected_column.casefold()
                    and str(metric["condition"].get("operator", "")).casefold() == expected_operator
                    and re.sub(r"[^0-9.]", "", str(metric["condition"].get("value", ""))) == expected_value
                    for metric in metrics
                )
            if not matching:
                for h_item in (plan.get("having") or []):
                    if not isinstance(h_item, dict):
                        continue
                    h_match = re.fullmatch(r"metric_([1-9][0-9]*)", str(h_item.get("metric") or ""))
                    if not h_match:
                        continue
                    m_idx = int(h_match.group(1)) - 1
                    if (0 <= m_idx < len(metrics)
                            and str(metrics[m_idx].get("column", "")).casefold() == expected_column.casefold()
                            and str(h_item.get("operator", "")).casefold() == expected_operator):
                        try:
                            if float(h_item.get("value")) == float(expected_value):
                                matching = True
                                break
                        except (TypeError, ValueError):
                            pass
            if not matching:
                return (
                    "The plan omitted or changed the requested numeric condition "
                    f"{expected_column} {expected_operator} {expected_value}."
                )

        # A row-list request is not a scalar/grouped metric. Keep its detail
        # projection, and require the explicit N/order for individual rankings.
        individual_row_request = bool(re.search(
            r"\b(?:list|show|display|find|return|retrieve)\s+(?:the\s+)?"
            r"(?:(?:top|bottom|first|last)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+|"
            r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+)?"
            r"(?:(?:most\s+recently\s+hired|most\s+recent|least\s+recent)\s+)?"
            r"(?:employees?|workers?|staff|people|persons?|students?|customers?|records?|rows?)\b",
            text,
        )) and not bool(re.search(
            r"\b(?:by|per|each|every|frequency|distribution|breakdown)\b", text,
        ))
        requests_rows = individual_row_request
        asks_count_or_metric = bool(re.search(
            r"\b(?:how many|count|number of|average|avg|mean|sum|median|minimum|maximum)\b", text,
        ))
        if requests_rows and not asks_count_or_metric:
            if op != "records":
                return "The request asks for matching records, but the plan is not a record-list query."
            if not plan.get("columns"):
                return "The record-list plan has no selected detail columns."
            expected_record_plan = AnalystNodes._schema_grounded_ordinary_plan(question, context)
            if expected_record_plan and expected_record_plan.get("operation") == "records":
                expected_columns = {str(column).casefold() for column in expected_record_plan.get("columns", [])}
                actual_columns = {str(column).casefold() for column in plan.get("columns", [])}
                missing_columns = sorted(expected_columns - actual_columns)
                if missing_columns:
                    return (
                        "The record-list plan omitted requested identity or detail fields: "
                        + ", ".join(missing_columns) + "."
                    )
                actual_filters = {
                    (str(item.get("column", "")).casefold(), str(item.get("operator", "")).casefold(),
                     str(item.get("value", "")).strip().casefold())
                    for item in filters
                }
                for expected_filter in expected_record_plan.get("filters", []):
                    filter_key = (
                        str(expected_filter.get("column", "")).casefold(),
                        str(expected_filter.get("operator", "")).casefold(),
                        str(expected_filter.get("value", "")).strip().casefold(),
                    )
                    if filter_key not in actual_filters:
                        return (
                            "The record-list plan omitted the requested "
                            f"{expected_filter.get('column')} filter."
                        )

        requested_n_match = re.search(
            r"\b(?:top|bottom|first|last)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b|"
            r"\b(?:show|list|display|return)\s+(?:the\s+)?(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
            r"(?=(?:most|least|highest|lowest|recent|oldest|employees?|workers?|staff|people))",
            text,
        )
        if requested_n_match and (op == "records" or not plan.get("group_by")):
            token = requested_n_match.group(1) or requested_n_match.group(2)
            words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                     "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
            expected_n = min(int(token) if token.isdigit() else words[token], 100)
            if op != "records" or plan.get("limit") != expected_n or not plan.get("sort_by"):
                return f"The requested top/bottom {expected_n} result must be an ordered record query with that limit."

        # Filtered count/record questions must never silently degrade into unfiltered totals.
        if (re.search(r"\b(how many|count|number of)\b.*\bemployees?\b.*\b(active|inactive|resigned|contract)\b", text)
                and not re.search(r"\bactive\s+and\s+inactive\b", text)):
            if not filters and not has_conditional_metric:
                return "The generated plan omitted the requested employment status filter."

        if re.search(r"\bborn\s+(?:after|before|in)\s+\d{4}\b|\bborn\s+between\s+\d{4}\s+and\s+\d{4}\b", text):
            if not any(column_matches(col, ("birth", "dob")) for col in filter_cols):
                return "The generated plan omitted the required date-of-birth filter."

        if re.search(r"\b(?:top|bottom)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:employees?|staff|workers?|people)\s+(?:by|ordered by|sorted by)\b", text):
            if not plan.get("sort_by") or not plan.get("limit"):
                return "The generated employee ranking plan omitted sort_by or limit."

        if re.search(r"\b(?:joined|hired)\s+(?:after|before|in)\s+\d{4}\b", text) and not re.search(r"\b(each|every|per)\s+year\b", text):
            if not any(column_matches(col, ("hire", "join", "start", "commencement", "employmentstart")) for col in filter_cols):
                return "The generated plan omitted the required hire-date filter."

        if re.search(r"\b(earn|earning|salary|pay|income)\b.*\b(above|over|greater than|more than|below|under|less than)\s+[\d,]+\b", text):
            if not any(column_matches(col, ("salary", "income", "pay", "compensation", "ctc", "wage", "earning")) for col in filter_cols):
                return "The generated plan omitted the required salary comparison filter."

        if (re.search(r"\baverage\s+salary\s+by\s+location\b", text)
                and op in {"group_by", "top_n"}):
            group_cols = {str(g).lower() for g in (plan.get("group_by") or [])}
            if not any(any(k in g for k in ("location", "city", "site", "office")) for g in group_cols):
                return "The generated plan did not group by the requested location column."
            if not any(str(m.get("function") or "").lower() == "avg" for m in metrics):
                return "The generated plan did not compute AVG salary."

        return None

    @staticmethod
    def _analysis_result_error(
        question: str, plan: dict[str, Any], evidence: dict[str, Any], batch_id: str,
    ) -> str | None:
        """Check returned records against the question, plan, and executed query metadata."""
        if not isinstance(evidence, dict):
            return "The warehouse returned an invalid analysis result."
        returned_batch = evidence.get("batch_id")
        if returned_batch and str(returned_batch) != str(batch_id):
            return "The warehouse result does not belong to the selected batch."
        if plan.get("operation") != "records":
            return None
        expected = [str(column) for column in plan.get("columns", [])]
        actual = [str(column) for column in evidence.get("columns", [])]
        rows = evidence.get("rows")
        if not expected:
            return None
        if not isinstance(rows, list):
            return "The warehouse result is missing the requested record fields or rows."
        if not actual and rows and isinstance(rows[0], dict):
            actual = list(rows[0])
        missing = [column for column in expected if column not in actual]
        if actual and missing:
            return "The warehouse result omitted requested record fields: " + ", ".join(missing) + "."
        if actual and any(not isinstance(row, dict) or any(column not in row for column in expected) for row in rows):
            return "At least one returned record is missing requested fields; the result was not reported as complete."
        filters = [item for item in plan.get("filters", []) if isinstance(item, dict)]
        logic = str(plan.get("filter_logic", "and")).casefold()
        for condition in filters:
            if condition.get("column") not in actual:
                return f"The returned records omit the requested filter field {condition.get('column')}."

        def matches_filter(row: dict[str, Any], condition: dict[str, Any]) -> bool:
            raw = row.get(str(condition.get("column")))
            operator = str(condition.get("operator") or "")
            value = condition.get("value")
            missing = raw is None or (isinstance(raw, str) and not raw.strip())
            if operator == "is_null":
                return missing
            if operator == "not_null":
                return not missing
            if missing or value is None:
                return False
            if operator in {"gt", "gte", "lt", "lte"}:
                try:
                    left, right = float(str(raw).replace(",", "")), float(str(value).replace(",", ""))
                except (TypeError, ValueError):
                    return False
            elif operator.startswith("date_"):
                left, right = str(raw)[:10], str(value)[:10]
                if operator == "date_gt": operator = "gt"
                elif operator == "date_gte": operator = "gte"
                elif operator == "date_lt": operator = "lt"
                elif operator == "date_lte": operator = "lte"
            else:
                left, right = str(raw).strip().casefold(), str(value).strip().casefold()
            if operator == "eq": return left == right
            if operator == "ne": return left != right
            if operator == "contains": return str(right) in str(left)
            if operator == "gt": return left > right
            if operator == "gte": return left >= right
            if operator == "lt": return left < right
            if operator == "lte": return left <= right
            return False

        for row in rows:
            results = [matches_filter(row, condition) for condition in filters]
            if filters and not (all(results) if logic == "and" else any(results)):
                return "A returned record does not satisfy the requested filter conditions."

        sort_by = plan.get("sort_by")
        if sort_by and rows:
            if sort_by not in actual or any(sort_by not in row for row in rows):
                return f"The sorted result omitted the requested sort field {sort_by}."
            values = [row.get(sort_by) for row in rows if row.get(sort_by) is not None]
            numeric = plan.get("sort_kind") == "numeric"
            if numeric:
                try:
                    values = [float(str(value).replace(",", "")) for value in values]
                except (TypeError, ValueError):
                    return f"The sorted result contains a non-numeric value for {sort_by}."
            else:
                values = [str(value).casefold() for value in values]
            pairs = zip(values, values[1:])
            direction = str(plan.get("sort_direction", "desc"))
            if any((left < right if direction == "desc" else left > right) for left, right in pairs):
                return f"The returned records are not ordered by {sort_by} in the requested direction."
        limit = plan.get("limit")
        if isinstance(limit, int) and len(rows) > limit:
            return "The warehouse returned more records than the requested limit; the result was not reported as complete."
        query = evidence.get("query_template")
        if isinstance(query, str) and isinstance(limit, int):
            if "ORDER BY" not in query.upper() or "LIMIT %S" not in query.upper():
                return "The executed record query did not preserve the requested ordering and limit."
        # The original question participates in the contract even when the
        # planner has already translated its wording to a physical field.
        if re.search(r"\b(?:top|bottom|first|last)\s+\d+\b", question, re.I) and not sort_by:
            return "The requested ranked records have no validated sort field."
        return None

    @staticmethod
    def _repair_employee_count_metric(
        question: str, plan: dict[str, Any], context: dict[str, Any],
    ) -> dict[str, Any]:
        """Replace row-count metrics only when an employee ID is unambiguous."""
        text = re.sub(r"\s+", " ", str(question or "").strip()).casefold()
        if (plan.get("operation") not in {"aggregate", "group_by", "top_n"}
                or not AnalystNodes._is_employee_count_request(text)):
            return plan
        metrics = plan.get("metrics") or []
        if not metrics or not all(isinstance(metric, dict) for metric in metrics):
            return plan
        schema_names = {
            str(item.get("name", "")).casefold(): str(item.get("name", ""))
            for item in context.get("columns", []) or []
            if isinstance(item, dict) and item.get("name")
        }
        identifiers = [
            str(name) for name in AnalystNodes._infer_column_roles(context).get("identifiers", [])
            if str(name).casefold() in schema_names
        ]
        for mapping in context.get("semantic_mappings", []) or []:
            if not isinstance(mapping, dict):
                continue
            physical = str(mapping.get("column_name") or "")
            labels = [mapping.get("semantic_name", ""), *(mapping.get("aliases", []) or [])]
            if (physical.casefold() in schema_names and any(re.search(
                    r"\b(?:employee|person|staff|worker)\s*(?:id|identifier|number|key|reference)\b",
                    str(label), re.I,
            ) for label in labels)):
                identifiers.append(schema_names[physical.casefold()])
        identifiers = list(dict.fromkeys(name.casefold() for name in identifiers))
        if len(identifiers) != 1:
            return plan
        identifier = schema_names[identifiers[0]]
        repaired_metrics = []
        changed = False
        for metric in metrics:
            function = str(metric.get("function") or "").casefold()
            metric_column = str(metric.get("column") or "")
            if function == "count_distinct":
                if metric_column.casefold() != identifier.casefold():
                    return plan
                repaired_metrics.append(metric)
            elif function == "count" and (
                not metric_column or metric_column.casefold() == identifier.casefold()
            ):
                repaired_metrics.append({
                    **metric,
                    "function": "count_distinct",
                    "column": identifier,
                    "alias": metric.get("alias") or "employee_count",
                })
                changed = True
            else:
                repaired_metrics.append(metric)
        if not changed:
            return plan
        repaired = dict(plan)
        repaired["metrics"] = repaired_metrics
        which_rank = bool(re.search(
            r"\b(?:which|who|what)\b.*\b(?:most|fewest|highest|lowest|least)\b", text,
        ))
        top_n = re.search(r"\b(?:top|bottom)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", text)
        ranking = which_rank or bool(top_n)
        if ranking:
            repaired["operation"] = "top_n"
            metric_index = next((index for index, metric in enumerate(repaired_metrics, start=1)
                                 if metric.get("function") == "count_distinct"
                                 and str(metric.get("column") or "").casefold() == identifier.casefold()), 1)
            repaired["sort_by"] = f"metric_{metric_index}"
            repaired["sort_direction"] = "asc" if re.search(
                r"\b(?:bottom|fewest|least|lowest)\b", text,
            ) else "desc"
            if top_n:
                word_to_int = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                               "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
                token = top_n.group(1)
                repaired["limit"] = min(int(token) if token.isdigit() else word_to_int[token], 100)
            else:
                repaired["limit"] = 1
        elif re.search(r"\b(?:sort|sorted|order|ordered|descending|ascending)\b", text):
            metric_index = next((index for index, metric in enumerate(repaired_metrics, start=1)
                                 if metric.get("function") == "count_distinct"
                                 and str(metric.get("column") or "").casefold() == identifier.casefold()), 1)
            repaired["sort_by"] = f"metric_{metric_index}"
            explicit_descending = bool(re.search(
                r"\b(?:highest first|highest to lowest|descending)\b", text,
            ))
            explicit_ascending = bool(re.search(
                r"\b(?:fewest|least|lowest first|lowest to highest|ascending)\b", text,
            ))
            repaired["sort_direction"] = "asc" if explicit_ascending and not explicit_descending else "desc"
        return repaired

    @staticmethod
    def _repair_employee_row_count_plan(
        question: str, plan: dict[str, Any], context: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Correct a source-row plan only when a safe employee-count plan is provable."""
        text = re.sub(r"\s+", " ", str(question or "").strip()).casefold()
        if plan.get("operation") != "row_count" or not AnalystNodes._is_employee_count_request(text):
            return None
        grouping_text = re.sub(r"\bfilter(?:ed)?\s+by\b", "filter", text)
        if re.search(r"\b(?:each|per|group(?:ed)? by|by department|by location|by status)\b", grouping_text):
            return None

        schema_names = [
            str(item["name"]) for item in context.get("columns", [])
            if isinstance(item, dict) and item.get("name")
        ]
        identifiers = list(AnalystNodes._infer_column_roles(context).get("identifiers", []))
        for mapping in context.get("semantic_mappings", []) or []:
            if not isinstance(mapping, dict):
                continue
            physical = str(mapping.get("column_name") or "")
            labels = [mapping.get("semantic_name", ""), *(mapping.get("aliases", []) or [])]
            if physical in schema_names and any(re.search(
                r"\b(?:employee|person|staff|worker)\s*(?:id|identifier|number|key|reference)\b",
                str(label), re.I,
            ) for label in labels):
                identifiers.append(physical)
        identifiers = list(dict.fromkeys(identifiers))
        if len(identifiers) != 1:
            return None

        raw_filters = plan.get("filters") or []
        if len(raw_filters) > 3:
            return None
        filters = []
        for raw_filter in raw_filters:
            try:
                checked = PlanFilter.model_validate(raw_filter)
            except Exception:
                return None
            actual_column = next((name for name in schema_names if name.casefold() == checked.column.casefold()), None)
            if actual_column is None:
                return None
            checked.column = actual_column
            if checked.operator not in {"is_null", "not_null"}:
                value_text = re.sub(r"[^a-z0-9]+", "", str(checked.value).casefold())
                question_text = re.sub(r"[^a-z0-9]+", "", text)
                value_supported = bool(value_text and value_text in question_text)
                if checked.operator.startswith("date_") and not value_supported:
                    year = re.match(r"\d{4}", str(checked.value))
                    value_supported = bool(year and year.group(0) in question_text)
                if not value_supported:
                    return None
            filters.append(checked.model_dump(exclude_none=True))

        asks_subset = bool(re.search(
            r"\b(?:in|at|from|where|whose)\s+(?!the\b|this\b|that\b|all\b|entire\b|whole\b|selected\b|dataset\b|batch\b|upload\b)[a-z0-9]",
            text,
        ) or re.search(r"\bfilter(?:ed)?\s+by\b", text))
        if asks_subset and not filters:
            return None

        candidate = {
            "operation": "aggregate",
            "metrics": [{"function": "count_distinct", "column": identifiers[0], "alias": "employee_count"}],
            "filters": filters,
            "filter_logic": plan.get("filter_logic", "and"),
            "chart_type": "table",
        }
        try:
            candidate = AnalysisPlan.model_validate(candidate).model_dump(exclude_none=True)
        except Exception:
            return None
        if (AnalystNodes._ranking_plan_error(question, candidate, context)
                or AnalystNodes._validate_plan_semantics(question, candidate, context)
                or AnalystNodes._analysis_intent_error(question, candidate, context)):
            return None
        return candidate

    def tool_selection(self, state: AnalystState) -> dict[str, Any]:
        if state.get("error_code"):
            return {"selected_tool": ""}
        plan = state.get("analysis_plan") or {}
        if plan:
            plan = self._normalize_ranking_plan(state.get("question", ""), plan)
            question = state.get("question", "")
            if plan.get("operation") == "row_count":
                repaired_count = self._repair_employee_row_count_plan(
                    question, plan, state.get("dataset_context", {}),
                )
                if repaired_count is not None:
                    plan = repaired_count
            plan = self._repair_employee_count_metric(
                question, plan, state.get("dataset_context", {}),
            )
            if (plan.get("operation") == "top_n" and plan.get("limit") == 1
                    and re.search(r"\bwhich\b.*\b(highest|lowest|most|fewest)\b", question, re.I)
                    and not re.search(r"\b(top|bottom|first|last)\s+\d+\b", question, re.I)
                    and re.fullmatch(r"metric_[1-9][0-9]*", str(plan.get("sort_by") or ""))):
                plan["include_ties"] = True
            if plan.get("operation") == "unrelated":
                return {"selected_tool": "", "error_code": "UNRELATED_QUESTION",
                        "error_message": "This question is not related to the currently selected dataset. I can help you analyze the available data."}
            if plan.get("operation") == "clarify":
                reason = str(plan.get("clarification") or "Which column or metric would you like me to analyze?")[:500]
                return {"selected_tool": "", "error_code": "CLARIFICATION_REQUIRED", "error_message": reason}
            if plan.get("operation") == "multi_step" and not plan.get("steps"):
                return {"selected_tool": "", "error_code": "ANALYSIS_PLAN_INVALID",
                        "error_message": "I could not identify the analysis steps needed. Please clarify what you want compared or summarized."}
            if plan.get("operation") not in {"summary", "row_count", "schema", "quality", "distinct", "aggregate", "group_by", "top_n", "top_n_per_group", "compare_to_group_avg", "extrema_records", "above_global_avg", "filter", "date_trend", "correlation", "outliers", "range_bands", "records", "multi_step", "insights"}:
                return {"selected_tool": "", "error_code": "UNSUPPORTED_ANALYSIS",
                        "error_message": "That analysis operation is not available for this dataset."}
            if plan.get("operation") in {"aggregate", "group_by", "top_n", "filter", "date_trend"} and not plan.get("metrics"):
                return {"selected_tool": "", "error_code": "ANALYSIS_PLAN_INVALID",
                        "error_message": "The analysis plan does not specify a metric. Please clarify what should be counted or calculated."}
            ranking_error = self._ranking_plan_error(state.get("question", ""), plan, state.get("dataset_context", {}))
            if not ranking_error:
                ranking_error = self._validate_plan_semantics(state.get("question", ""), plan, state.get("dataset_context", {}))
            if ranking_error:
                logger.warning(
                    "analyst_plan_validation_rejected request_id=%s batch_id=%s operation=%s reason=%s",
                    current_diagnostic_context().get("request_id", ""),
                    state.get("batch_id", ""),
                    plan.get("operation"),
                    ranking_error,
                )
                return {"selected_tool": "", "error_code": "ANALYSIS_PLAN_INVALID",
                        "error_message": ranking_error}
            intent_error = self._analysis_intent_error(state.get("question", ""), plan, state.get("dataset_context", {}))
            if intent_error:
                return {"selected_tool": "", "error_code": "ANALYSIS_PLAN_INVALID",
                        "error_message": intent_error}
            return {"selected_tool": "execute_analysis_plan", "analysis_plan": plan}
        intent = state.get("intent", "unsupported")
        tool = INTENTS.get(intent)
        if not tool:
            question = " ".join(str(state.get("question", "")).split())[:120]
            return {"selected_tool": "", "error_code": "UNSUPPORTED_QUESTION",
                    "error_message": (f"I could not map ‘{question}’ to a safe analysis for this upload. "
                                      "Ask about a metric or column present in the selected dataset.")}
        if intent in {"unique_values", "numeric_statistics", "categorical_summary", "employee_lookup"} and not state.get("column"):
            return {"selected_tool": tool, "error_code": "COLUMN_REQUIRED",
                    "error_message": "Please name the column to analyze, for example: Show numeric statistics for Age."}
        return {"selected_tool": tool}

    @_timed_stage("snowflake_analysis")
    def analysis(self, state: AnalystState) -> dict[str, Any]:
        name = state.get("selected_tool", "")
        intent = state.get("intent", "")
        context = state.get("dataset_context") or {}
        columns = sorted(str(item.get("name", "")) for item in context.get("columns", []) if isinstance(item, dict))
        with diagnostic_context(batch_id=state.get("batch_id", ""), intent=intent, stage="snowflake_execution"):
            logger.info("analyst_analysis_started request_id=%s batch_id=%s intent=%s tool=%s columns=%s",
                        current_diagnostic_context().get("request_id", ""), state.get("batch_id", ""),
                        intent, name, ",".join(columns))
            try:
                if name == "execute_analysis_plan":
                    evidence = self.tools.execute_analysis_plan(state["batch_id"], state["analysis_plan"])
                    # The production warehouse executor includes source and
                    # projection metadata. Lightweight tool doubles may not;
                    # validate the evidence contract when that metadata exists.
                    if (isinstance(evidence, dict) and evidence.get("source")
                            and evidence.get("query_template")
                            and "query_parameter_count" in evidence):
                        result_error = self._analysis_result_error(
                            state.get("question", ""), state["analysis_plan"], evidence,
                            state.get("batch_id", ""),
                        )
                        if result_error:
                            return {"error_code": "ANALYSIS_RESULT_INCOMPLETE", "error_message": result_error}
                    return {"supporting_data": evidence}
                method = getattr(self.tools, name)
                if name in {"get_unique_values", "get_numeric_statistics", "get_categorical_summary", "get_employee_records_by_id"}:
                    evidence = method(state["batch_id"], state["column"])
                else:
                    evidence = method(state["batch_id"])
                return {"supporting_data": evidence}
            except SQLValidationError as exc:
                safe_message = sanitize_error_message(exc)
                logger.error(
                    "analyst_analysis_failed request_id=%s batch_id=%s intent=%s tool=%s columns=%s stage=sql_validation error_type=%s error=%s",
                    current_diagnostic_context().get("request_id", ""), state.get("batch_id", ""),
                    intent, name, ",".join(columns), type(exc).__name__, safe_message,
                )
                return {"error_code": "SQL_VALIDATION_FAILED", "error_message": (
                    f"SQL validation failed before query execution ({type(exc).__name__}: {safe_message}). "
                    "No warehouse data was queried or changed."
                )}
            except ColumnUnavailable as exc:
                return {"error_code": exc.code, "error_message": str(exc)}
            except AnalystDataError as exc:
                return {"error_code": exc.code, "error_message": str(exc)}
            except ValueError as exc:
                safe_message = sanitize_error_message(exc)
                logger.error(
                    "analyst_analysis_failed request_id=%s batch_id=%s intent=%s tool=%s columns=%s stage=sql_generation error_type=%s error=%s",
                    current_diagnostic_context().get("request_id", ""), state.get("batch_id", ""),
                    intent, name, ",".join(columns), type(exc).__name__, safe_message,
                )
                return {"error_code": "SQL_GENERATION_FAILED", "error_message": (
                    f"SQL generation failed before query execution ({type(exc).__name__}: {safe_message}). "
                    "No warehouse data was queried or changed."
                )}
            except Exception as exc:
                error_code = getattr(exc, "errno", None) or getattr(exc, "sqlstate", None) or type(exc).__name__
                safe_message = sanitize_error_message(exc)
                logger.error(
                    "analyst_analysis_failed request_id=%s batch_id=%s intent=%s tool=%s columns=%s stage=snowflake_execution error_code=%s error_type=%s error=%s",
                    current_diagnostic_context().get("request_id", ""), state.get("batch_id", ""),
                    intent, name, ",".join(columns), error_code, type(exc).__name__, safe_message,
                )
                return {"error_code": "ANALYSIS_FAILED", "error_message": (
                    f"The read-only analysis query failed during query execution ({type(exc).__name__}: {safe_message}). "
                    "No warehouse data was changed."
                )}

    def error_handling(self, state: AnalystState) -> dict[str, Any]:
        # Error details are generated by trusted code, never by an LLM query.
        return {"answer": state.get("error_message", "The analysis could not be completed.")}

    @_timed_stage("answer_formatting")
    def response(self, state: AnalystState) -> dict[str, Any]:
        evidence = state.get("supporting_data")
        if evidence is None:
            answer = state.get("error_message", "I could not answer that from the selected upload.")
            return {"answer": answer, "model_status": "not_used", "messages": [AIMessage(content=answer)]}
        if state.get("analysis_plan"):
            answer = self._dynamic_answer(state["analysis_plan"], evidence)
            return {"answer": answer, "model_status": state.get("model_status") or "planned",
                    "messages": [AIMessage(content=answer)]}
        if state.get("intent") in {
            "column_types", "total_columns", "total_rows", "missing_values", "missing_by_column", "valid_records", "invalid_records",
            "invalid_values", "invalid_by_column", "duplicates", "quality_report", "employee_count", "valid_employee_count",
            "location_summary", "department_summary", "attendance_summary", "employee_status", "employee_lookup",
        }:
            question = str(state.get("question", "")).casefold()
            if (state.get("intent") == "employee_status"
                    and re.search(r"\b(currently working|currently employed|current workforce)\b", question)
                    and not re.search(r"\b(active employees|employees are active)\b", question)):
                observed = sorted({str(row.get("status")) for row in evidence.get("rows", [])
                                  if row.get("status") and row.get("status") != "(Missing status)"})
                values = ", ".join(observed) if observed else "no nonmissing status categories"
                answer = (
                    f"The selected batch contains these observed employment-status values: {values}. "
                    "The project has no approved rule defining which statuses count as currently working. "
                    "Please specify the status values to include; I will not infer a workforce definition."
                )
            else:
                answer = self._deterministic_answer(state["intent"], evidence)
            return {"answer": answer,
                    "model_status": state.get("model_status") if state.get("intent") in {
                        "employee_count", "valid_employee_count", "location_summary", "department_summary",
                        "employee_status", "employee_lookup",
                    } else "not_used",
                    "messages": [AIMessage(content=answer)]}
        if self.model is None:
            answer = f"{self._deterministic_answer(state['intent'], evidence)}\n\n{DETERMINISTIC_NOTICE}"
            return {"answer": answer, "model_status": "not_configured", "messages": [AIMessage(content=answer)]}
        answer = (
            "The analysis completed, but a safe narrative is unavailable for this legacy result. "
            "Review the result in the authenticated application."
        )
        return {"answer": answer, "model_status": "not_used", "messages": [AIMessage(content=answer)]}

    @staticmethod
    def _deterministic_answer(intent: str, data: dict[str, Any]) -> str:
        batch = data.get("batch_id")
        if intent == "missing_values":
            details = "; ".join(f"{item.get('column')}: {item.get('count')}" for item in data.get("by_column", []))
            breakdown = f" By column: {details}." if details else " No missing values were recorded by column."
            optional = data.get("optional_columns_excluded_from_total", [])
            optional_note = f" Optional fields reported separately: {', '.join(optional)}." if optional else ""
            return (f"Total missing cells recorded after pipeline standardization: {data.get('missing_values', 0)} "
                    f"across business columns, measured against "
                    f"{data.get('denominator', 'the selected batch source rows')}.{breakdown}{optional_note} "
                    f"Affected-row samples are included in the evidence. Batch: {batch}; source: {data.get('source')}.")
        if intent == "invalid_values":
            return (f"The selected batch has {data.get('validation_issue_count', 0)} recorded validation issue occurrences "
                    f"across {data.get('rows_with_validation_issues', 0)} source rows. "
                    f"Cell-level invalid counts are unavailable from the stored pipeline reasons. Batch: {batch}.")
        if intent == "duplicates":
            return (f"Pipeline duplicate extra rows: {data.get('pipeline_duplicate_extra_rows', data.get('duplicate_records', 0))}. "
                    f"Repeated identifier groups: {data.get('duplicate_identifier_groups', 'unavailable')}; "
                    f"rows involved: {data.get('rows_in_duplicate_identifier_groups', 'unavailable')}; "
                    f"extra occurrences: {data.get('duplicate_identifier_extra_occurrences', 'unavailable')}. "
                    f"Exact duplicate groups: {data.get('exact_duplicate_groups', 'unavailable')}; "
                    f"rows involved: {data.get('rows_in_exact_duplicate_groups', 'unavailable')}; "
                    f"extra occurrences: {data.get('exact_duplicate_extra_occurrences', 'unavailable')}. "
                    f"The evidence table contains complete source rows, source row numbers, original/repeated roles, and recorded rejection reasons. "
                    f"Rows come from Bronze; Silver supplies duplicate classification. Batch: {batch}; source: {data.get('source')}.")
        if intent == "total_rows":
            distinct = data.get("distinct_employee_ids")
            people = (f" Distinct {data.get('identifier_column')} values: {distinct}." if distinct is not None else "")
            return (f"The selected batch contains {data.get('total_rows')} Bronze source rows, "
                    f"{data.get('valid_rows')} valid Silver rows, {data.get('rejected_rows')} rejected rows, "
                    f"and {data.get('duplicate_rows')} duplicate rows.{people} "
                    f"Source: {data.get('source')}; batch: {batch}.")
        if intent == "column_types":
            columns = data.get("columns", [])
            details = []
            for item in columns:
                name = item.get("name", item.get("column", "unknown"))
                stored_types = item.get("stored_types") or []
                type_names = stored_types.keys() if isinstance(stored_types, dict) else stored_types
                details.append(f"{name} ({', '.join(map(str, type_names)) or 'unknown'})")
            return f"The selected dataset has {len(columns)} columns with Snowflake-observed stored types: {', '.join(details)}. Batch: {batch}."
        if intent == "total_columns":
            columns = data.get("columns", [])
            return f"The selected dataset has {len(columns)} columns: {', '.join(str(x.get('name', x.get('column'))) for x in columns)}. Batch: {batch}."
        if intent == "valid_employee_count":
            return (f"This batch contains {data.get('valid_distinct_employee_ids', 0)} distinct employees with valid Silver records, "
                    f"counted by the discovered identifier column {data.get('identifier_column')}. "
                    f"The denominator is valid rows in this selected batch; rejected and duplicate rows are excluded. "
                    f"Batch: {batch}; source: {data.get('source')}.")
        if intent == "employee_count":
            return (f"This batch contains {data.get('total_source_rows', 0)} source rows and "
                    f"{data.get('distinct_employee_ids', data.get('employee_count', 0))} distinct nonblank values in "
                    f"the discovered identifier column {data.get('identifier_column')}. Of those, "
                    f"{data.get('valid_distinct_employee_ids', 0)} occur on valid rows. "
                    f"Duplicate/rejected row counts are separate pipeline statuses, not additional distinct employees. "
                    f"Batch: {batch}; source: {data.get('source')}.")
        if intent == "missing_department_employees":
            return f"{data.get('employee_records', 0)} employee records have a missing department value. The response includes up to {len(data.get('sample', []))} matching identifiers from this batch."
        if intent in {"department_summary", "location_summary"}:
            rows = data.get("groups", data.get("rows", data.get("departments", [])))
            if not rows:
                return f"No values were available for {data.get('group_column', 'the requested category')} among valid rows in this batch."
            top = rows[0]
            if top.get("employees") is None:
                measure = f"{top['records']} valid records"
            else:
                measure = f"{top['employees']} distinct people across {top['records']} valid records"
            values = "; ".join(
                f"{item.get('value', item.get('department'))}: "
                f"{item.get('employees') if item.get('employees') is not None else item.get('records')}"
                + (f" employees ({item['percent_of_employees']:.2f}% of valid distinct employees)"
                   if item.get("percent_of_employees") is not None and item.get("employees") is not None else "")
                for item in rows
            )
            missing_note = ""
            if intent == "department_summary":
                missing_count = (data.get("missing_department_employees")
                                 if data.get("missing_department_employees") is not None
                                 else data.get("missing_department_records", 0))
                count_label = data.get("missing_department_count_type", "valid records")
                missing_note = (f" Null or blank department values are shown separately as "
                                f"'(Missing department)' ({missing_count} {count_label}); "
                                "they are not assigned to a named department.")
            percentage_note = (
                "Percentages use all valid distinct identifiers in the selected batch as the denominator."
                if any(item.get("percent_of_employees") is not None for item in rows)
                else "Employee percentages are unavailable because the selected schema has no unique employee identifier."
            )
            return (f"Counts by {data.get('group_column', 'category')}: {values}. "
                    f"The largest group is {top.get('value', top.get('department'))} ({measure}). "
                    f"{percentage_note} "
                    f"{missing_note} "
                    f"{data.get('grouping_note', data.get('note', ''))} "
                    f"{len(rows)} groups are shown; source: {data.get('source')}; batch: {batch}.")
        if intent == "salary_statistics":
            rows = data.get("by_source_column", [])
            if not rows:
                return "No numeric salary values were available in this batch."
            return "Salary statistics by source column: " + "; ".join(f"{r['column']}: {r['count']} values, average {r['average']}, median {r['median']}" for r in rows) + ". " + data.get("note", "")
        if intent == "attendance_summary":
            return (f"Attendance statistics for {data.get('column')}: {data.get('observations')} numeric observations, "
                    f"average {data.get('average')}, median {data.get('median')}, minimum {data.get('minimum')}, "
                    f"maximum {data.get('maximum')}, total attendance days: {data.get('total_attendance_days')}. "
                    f"Missing values: {data.get('missing_values')}; "
                    f"non-numeric values: {data.get('invalid_values')}. Source: {data.get('source')}; batch: {batch}.")
        if intent == "employee_status":
            values = "; ".join(f"{row['status']}: {row['employees']} employees" for row in data.get("rows", []))
            active_n = data.get("active_employees", 0)
            inactive_n = data.get("inactive_employees", 0)
            unclassified = data.get("unclassified_statuses") or []
            unclassified_note = (
                f" Categories needing explicit business classification before grouping into active/inactive: {', '.join(unclassified)}."
                if unclassified else ""
            )
            return (f"Active employees: {active_n}; Inactive employees: {inactive_n} (grouped by "
                    f"{data.get('status_column')}, case-insensitive).{unclassified_note} "
                    f"Full status breakdown: {values}. {data.get('note', '')} Batch: {batch}.")
        if intent == "employee_lookup":
            rows = data.get("rows", [])
            match_count = len(rows)
            statuses = [str(row.get("_row_status") or "UNKNOWN") for row in rows]
            status_summary = "; ".join(
                f"{status}: {statuses.count(status)}"
                for status in sorted(set(statuses))
            )
            multiple_note = (
                f"There are {match_count} matching Bronze source records, so the ID is not unique."
                if match_count > 1 else
                f"There is {match_count} matching Bronze source record."
            )
            return (f"{multiple_note} Match(es) for {data.get('identifier_column')}="
                    f"{data.get('identifier_value')} in this batch. Pipeline status by match: {status_summary}. "
                    f"The complete source fields and population/status are in the result table. "
                    f"Bronze is queried for source lookup; Silver status supplies validation/duplicate classification. "
                    f"Batch: {batch}; source: {data.get('source')}.")
        if intent == "date_range":
            rows = data.get("date_columns", [])
            if not rows:
                return "No date range could be calculated from date-like columns in this batch."
            return "Date coverage by column: " + "; ".join(f"{r['column']}: {r['earliest']} to {r['latest']} ({r['dated_values']} date values)" for r in rows) + "."
        if intent == "quality_report":
            return f"Quality report for batch {batch}: {data.get('valid_rows', 0)} valid, {data.get('rejected_rows', 0)} rejected, {data.get('duplicate_rows', 0)} duplicate, and {data.get('missing_values', 0)} missing values. Valid-row percentage: {data.get('quality_percent') if data.get('quality_percent') is not None else 'unavailable'}%. Reconciled: {data.get('reconciled')}."
        if intent == "valid_records":
            return (f"Total source records: {data.get('total_rows', 0)}. Valid records: {data.get('valid_rows', 0)}. "
                    f"Rejected records: {data.get('rejected_rows', 0)}. Duplicate records: {data.get('duplicate_rows', 0)}. "
                    f"Unclassified records: {data.get('unclassified_rows', 0)}. Status counts reconcile with source: {data.get('reconciled')}. Batch: {batch}.")
        if intent == "invalid_records":
            return (f"Rejected records that failed validation: {data.get('rejected_rows', 0)}. "
                    f"Duplicate records, tracked separately by the pipeline: {data.get('duplicate_rows', 0)}. "
                    f"Unclassified records: {data.get('unclassified_rows', 0)}. Status counts reconcile with source: {data.get('reconciled')}. "
                    f"Total source records: {data.get('total_rows', 0)}. Returned {len(data.get('rows', []))} complete rejected source rows "
                    f"with validation reasons in the evidence table. Batch: {batch}.")
        if intent == "summary":
            dataset = data.get("dataset", {})
            quality = data.get("quality", {})
            return f"{dataset.get('file_name')} is a {dataset.get('file_format')} upload classified as {dataset.get('dataset_type') or 'unknown'}. It contains {dataset.get('total_rows', 0)} records and {dataset.get('column_count', 0)} detected columns. {quality.get('valid_rows', 0)} rows are valid, {quality.get('rejected_rows', 0)} rejected, and {quality.get('duplicate_rows', 0)} duplicates. Batch: {batch}."
        if intent == "missing_by_column":
            rows = data.get("by_column", [])
            details = "; ".join(
                f"{x['column']}: {x['count']} ({x.get('percent_of_source_rows')}% of source rows"
                + ("; optional field, excluded from the business-field total" if x.get("optional") else "") + ")"
                for x in rows
            )
            return "Missing values by column: " + (details if details else "none were recorded.") + f" Batch: {batch}."
        if intent == "invalid_by_column":
            rows = data.get("by_reason", [])
            return "Recorded validation issue occurrences (not invalid cells): " + ("; ".join(f"{x['reason']}: {x['count']} occurrences across {x.get('rows_affected', 0)} rows" for x in rows) if rows else "none were recorded.") + f" Batch: {batch}."
        return f"The selected batch analysis completed. Evidence: {json.dumps(data, default=str, ensure_ascii=False)}"

    @staticmethod
    def _dynamic_answer(plan: dict[str, Any], data: dict[str, Any]) -> str:
        """Build the narrative from returned Snowflake values, without sending rows to the LLM."""
        operation = plan.get("operation") or data.get("operation")
        if plan.get("projected_salary_increase_pct") is not None:
            rows = data.get("rows", [])
            metric = (plan.get("metrics") or [{}])[0]
            key = metric.get("alias") or f"{metric.get('function')}_{metric.get('column')}"
            current = rows[0].get(key) if rows else None
            if current is None:
                return "The selected batch did not provide a usable salary total, so I cannot calculate the projected salary budget."
            pct = float(plan["projected_salary_increase_pct"])
            current_val = float(current)
            increase_amt = current_val * (pct / 100.0)
            projected = current_val + increase_amt
            return (
                f"Projected salary budget calculation (hypothetical {pct:g}% increase): "
                f"current total salary expenditure is {current_val:,.2f}; "
                f"a {pct:g}% increase adds {increase_amt:,.2f}, giving a projected total budget of {projected:,.2f}. "
                "Calculated strictly from actual valid Snowflake records; no warehouse data was changed."
            )
        if plan.get("hypothetical_delta") is not None:
            rows = data.get("rows", [])
            metric = (plan.get("metrics") or [{}])[0]
            current = rows[0].get(metric.get("alias") or f"{metric.get('function')}_{metric.get('column')}") if rows else None
            if current is None:
                return "The selected batch did not provide a usable current headcount, so I cannot calculate the hypothetical total."
            delta = int(plan["hypothetical_delta"])
            projected = int(current) + delta
            return (f"Hypothetical calculation: current valid distinct headcount is {int(current)}; "
                    f"adding {delta} proposed hires gives {projected}. This assumes each proposed hire is a new, distinct employee; "
                    "no warehouse records were changed.")
        if operation == "row_count":
            return f"This upload contains {data.get('total_rows', 0)} source records. Batch: {data.get('batch_id')}."
        if operation == "summary":
            dataset = data.get("dataset", {})
            quality = data.get("quality", {})
            return (f"{dataset.get('file_name')} contains {dataset.get('total_rows', 0)} records and "
                    f"{dataset.get('column_count', 0)} columns. {quality.get('valid_rows', 0)} rows are valid, "
                    f"{quality.get('rejected_rows', 0)} rejected, and {quality.get('duplicate_rows', 0)} duplicates. "
                    f"Batch: {data.get('batch_id')}.")
        if operation == "schema":
            columns = data.get("columns", [])
            descriptions = []
            for item in columns:
                name = item.get("column", item.get("name", "unknown"))
                types = item.get("stored_types", [])
                type_names = types.keys() if isinstance(types, dict) else types
                descriptions.append(f"{name} ({', '.join(map(str, type_names)) or 'unknown'})")
            return "Snowflake observed these columns and stored types: " + (", ".join(descriptions) or "none") + "."
        if operation == "quality":
            return (f"This batch has {data.get('valid_rows', 0)} valid, {data.get('rejected_rows', 0)} rejected, "
                    f"{data.get('duplicate_rows', 0)} duplicate records, and {data.get('missing_values', 0)} missing values. "
                    f"Quality reconciliation: {data.get('reconciled')}.")
        if operation in {"multi_step", "insights"}:
            steps = data.get("steps", [])
            if not steps:
                return "No analysis steps returned results for this batch."
            details = [f"{step.get('label')}: {AnalystNodes._dynamic_answer(step.get('plan', {}), step.get('result', {}))}" for step in steps]
            return "I ran these evidence-based analyses on the selected batch:\n" + "\n".join(details)
        rows = data.get("rows", [])
        if operation == "records" and not rows:
            return f"No matching employee records were found in the selected dataset (batch {data.get('batch_id')})."
        if not rows:
            if plan.get("having") and data.get("group_by"):
                group_label = str(data["group_by"][0]).replace("_", " ")
                return f"No {group_label} met the specified threshold condition in the selected dataset (batch {data.get('batch_id')})."
            return data.get("note") or "No matching records were found for this analysis in the selected dataset."
        if operation == "distinct":
            col_label = str(data.get("column") or "field").replace("_", " ")
            return f"Found {len(rows)} distinct values for {col_label} in the selected dataset; the table below lists their frequencies."
        if operation == "correlation":
            row = rows[0]
            value = row.get("correlation")
            if value is None:
                return f"A correlation for {', '.join(data.get('analyzed_columns', []))} could not be calculated from the paired numeric records."
            return (f"The correlation between {row.get('column_1')} and {row.get('column_2')} is {value}, "
                    f"calculated from {row.get('paired_records', 0)} paired records in this batch.")
        if operation == "range_bands":
            total = data.get("total_accounted_rows", sum(int(row.get("record_count", 0) or 0) for row in rows))
            column = (data.get("analyzed_columns") or plan.get("columns") or ["the selected numeric column"])[0]
            if data.get("band_method") == "quartile":
                counted = "distinct employees" if data.get("count_column") else "records"
                return (f"Classified {total} valid records by {column} using four batch-derived quartile bins. "
                        f"The table reports {counted}, observed bounds, missing values and nonnumeric values separately.")
            return (f"The selected batch classified {total} valid records by {column}. The table and chart include the configured ranges, "
                    "missing values, invalid numeric values, and values outside the configured ranges.")
        if operation == "outliers":
            row = rows[0]
            return (f"Using the 1.5×IQR rule, found {row.get('outlier_count', 0)} unusual values in {row.get('column')}. "
                    f"Q1={row.get('q1')}, Q3={row.get('q3')}, lower bound={row.get('lower_bound')}, upper bound={row.get('upper_bound')}.")
        if operation == "extrema_records":
            direction = "lowest" if data.get("sort_direction") == "asc" else "highest"
            sort_col = str(data.get("sort_by", "value")).replace("_", " ")
            tie_note = f" ({len(rows)} tied records)" if len(rows) > 1 else ""
            if len(rows) == 1:
                row = rows[0]
                name = row.get("employee_name") or row.get("first_name") or row.get("employee_id") or row.get("employee_number") or "Employee"
                val = row.get(data.get("sort_by", ""))
                dept = f" in {row['department']}" if row.get("department") else (f" in {row['department_name']}" if row.get("department_name") else "")
                return f"{name}{dept} has the {direction} {sort_col} at {val}."
            details = "; ".join(
                ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in row.items())
                for row in rows[:10]
            )
            return f"Employees with the {direction} {sort_col}{tie_note}: {details}."
        if operation == "above_global_avg":
            metric_col = data.get("metric_column", "salary")
            avg_key = f"company_avg_{metric_col}"
            avg_val = rows[0].get(avg_key) if rows else None
            avg_text = f"{float(avg_val):,.2f}" if avg_val is not None else "unavailable"
            sample_names = [
                str(r.get("employee_name") or r.get("first_name") or r.get("employee_id") or r.get("employee_number"))
                for r in rows[:3]
                if r.get("employee_name") or r.get("first_name") or r.get("employee_id") or r.get("employee_number")
            ]
            who = f", including {', '.join(sample_names)}" if sample_names else ""
            return (
                f"Found {len(rows)} valid employee(s) earning above the overall average "
                f"{metric_col.replace('_', ' ')} of {avg_text}{who}. "
                "See the table below for full employee details and differences from the average."
            )
        if operation == "top_n_per_group":
            groups = data.get("group_by", [])
            group_label = ", ".join(groups) or "group"
            limit = data.get("limit", plan.get("limit", 3))
            direction = "lowest" if data.get("sort_direction") == "asc" else "highest"
            return (
                f"Found up to the top {limit} {direction} records per {group_label} "
                f"({len(rows)} rows total), ordered by {data.get('sort_by')}. "
                f"See the table below for every ranked record in each {group_label}."
            )
        if operation == "compare_to_group_avg":
            groups = data.get("group_by", [])
            group_label = ", ".join(groups) or "group"
            above = sum(1 for row in rows if row.get("diff_from_group_avg") is not None and float(row["diff_from_group_avg"]) > 0)
            below = sum(1 for row in rows if row.get("diff_from_group_avg") is not None and float(row["diff_from_group_avg"]) < 0)
            equal = sum(1 for row in rows if row.get("diff_from_group_avg") is not None and float(row["diff_from_group_avg"]) == 0)
            return (
                f"Compared {len(rows)} valid records against their {group_label} average: "
                f"{above} above average, {below} below average, and {equal} equal to their {group_label} average. "
                "The table lists each record's value, group average, difference, and percentage difference."
            )
        if operation == "records":
            projection = ", ".join(col.replace("_", " ") for col in data.get("columns", plan.get("columns", [])))
            requested_limit = plan.get("limit")
            shortfall = (
                f" The request was for {requested_limit} rows, but only {len(rows)} matching valid records exist in this batch."
                if isinstance(requested_limit, int) and len(rows) < requested_limit else ""
            )
            sample_names = [
                str(r.get("employee_name") or r.get("first_name") or r.get("employee_id") or r.get("employee_number"))
                for r in rows[:3]
                if r.get("employee_name") or r.get("first_name") or r.get("employee_id") or r.get("employee_number")
            ]
            who = f" (including {', '.join(sample_names)})" if sample_names else ""
            if plan.get("sort_by"):
                direction = "ascending" if plan.get("sort_direction") == "asc" else "descending"
                return (f"Found {len(rows)} matching valid employee record(s){who}, sorted by "
                        f"{str(plan.get('sort_by')).replace('_', ' ')} {direction}. "
                        f"The table below shows {projection}.{shortfall}")
            return (f"Found {len(rows)} matching valid employee record(s){who}. "
                    f"The table below shows {projection}.{shortfall}")
        if not data.get("group_by"):
            row = rows[0]
            facts = [f"{key.replace('_', ' ')}={value}" for key, value in row.items()]
            return "Based on the selected dataset: " + "; ".join(facts) + f" (batch {data.get('batch_id')})."
        first = rows[0]
        last = rows[-1] if len(rows) > 1 else None
        groups = data.get("group_by", [])
        group_label = ", ".join(g.replace("_", " ") for g in groups)
        def _fmt_group(row):
            if len(groups) == 1:
                return str(row.get("group_1"))
            return ", ".join(f"{column.replace('_', ' ')}={row.get(f'group_{index + 1}')}" for index, column in enumerate(groups))
        def _fmt_metrics(row):
            parts = []
            for index, metric in enumerate((plan.get("metrics") or [{"function": "count", "column": None}]), start=1):
                label = metric.get("function", "count")
                metric_column = metric.get("column") or "records"
                if label == "percentage":
                    key = metric.get("alias") or f"percentage_metric_{index}"
                    display_label = (metric.get("alias") or "percentage").replace("_", " ")
                    val = row.get(key)
                    parts.append(f"{display_label}={f'{val:.2f}' if isinstance(val, float) else val}%")
                else:
                    key = metric.get("alias") or f"{label}_{metric_column}"
                    display_label = (metric.get("alias") or f"{label} {metric_column}").replace("_", " ")
                    val = row.get(key)
                    formatted = f"{val:,.2f}" if isinstance(val, float) else (f"{val:,}" if isinstance(val, int) else val)
                    parts.append(f"{display_label}={formatted}")
            return "; ".join(parts)
        group_text = _fmt_group(first)
        metric_text = _fmt_metrics(first)
        if plan.get("include_ties") and len(rows) > 1:
            tied_groups = [_fmt_group(row) for row in rows[:20]]
            suffix = f" and {len(rows) - 20} more" if len(rows) > 20 else ""
            return f"The leading {group_label}s are tied: {', '.join(tied_groups)}{suffix} ({metric_text})."
        if operation == "top_n":
            return f"{group_text} leads with {metric_text}. See the table and chart below for details."
        if plan.get("having"):
            listed = ", ".join(f"{_fmt_group(r)} ({_fmt_metrics(r)})" for r in rows[:5])
            extra = f" and {len(rows) - 5} more" if len(rows) > 5 else ""
            return (
                f"Analyzed the selected dataset by {group_label}. "
                f"{len(rows)} {group_label}(s) meet the condition: {listed}{extra}. "
                "See the table below for the full results."
            )
        comparison_note = f" The lowest/last listed {group_label} is {_fmt_group(last)} ({_fmt_metrics(last)})." if last else ""
        return (
            f"Analyzed {len(rows)} {group_label}(s) in the selected dataset. "
            f"{group_text} is first with {metric_text}.{comparison_note} "
            "See the table and chart below for the full breakdown."
        )
