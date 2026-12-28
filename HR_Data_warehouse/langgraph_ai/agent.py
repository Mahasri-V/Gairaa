"""Public service facade for chat, batch context, and conversation reset."""

from __future__ import annotations

import logging
import time
from contextlib import nullcontext
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.messages import AIMessage

from .config import AnalystConfig, make_chat_model
from .conversation import ConversationRegistry
from .diagnostics import current_diagnostic_context
from .graph import build_graph
from .observability import SafeGraphTrace, TraceSettings, trace_context, tracing_disabled_context
from .tools import AnalystDataError, SnowflakeAnalystTools, validate_batch_id


logger = logging.getLogger(__name__)


class AnalystAgent:
    def __init__(self, tools: SnowflakeAnalystTools | None = None, config: AnalystConfig | None = None, model=None, registry=None):
        self.config = config or AnalystConfig.from_env()
        self.tools = tools or SnowflakeAnalystTools(config=self.config)
        self.registry = registry or ConversationRegistry(
            ttl_seconds=self.config.conversation_ttl_seconds,
            max_entries=self.config.max_conversations,
        )
        llm = model if model is not None else make_chat_model(self.config)
        self.model = llm
        logger.info(
            "analyst_agent_initialized provider=%s model=%s llm_configured=%s",
            self.config.provider,
            self.config.model or "none",
            self.config.llm_configured,
        )
        self.graph, self.checkpointer = build_graph(self.tools, self.config, llm)

    def dataset_context(self, batch_id: str) -> dict[str, Any]:
        canonical = validate_batch_id(batch_id)
        return self.tools.get_dataset_context(canonical)

    def suggested_questions(self, batch_id: str) -> dict[str, Any]:
        canonical = validate_batch_id(batch_id)
        get_simple_context = getattr(self.tools, "get_simple_dataset_context", None)
        context = get_simple_context(canonical) if callable(get_simple_context) else self.dataset_context(canonical)
        columns = [
            str(item.get("name", "")).casefold()
            for item in context.get("columns", [])
            if isinstance(item, dict) and item.get("name")
        ]
        questions = ["Give me a dataset summary.", "Give me the overall data quality report."]
        has_department = any(any(term in name for term in ("department", "division", "team")) for name in columns)
        has_location = any(any(term in name for term in ("location", "office", "site", "city")) for name in columns)
        has_identifier = any(
            any(term in name for term in ("employee", "staff", "worker", "person"))
            and name.endswith(("_id", "_key", "_number", "_identifier", "_no"))
            for name in columns
        )
        has_salary = any(
            any(term in name for term in ("salary", "compensation", "wage", "income", "earnings", "pay"))
            for name in columns
        )
        has_attendance = str(context.get("dataset_type") or "").casefold() == "attendance" or any(
            any(term in name for term in ("attendance", "present_days", "absence", "leave_days"))
            for name in columns
        )
        if has_salary:
            if has_department:
                questions.append("Show average salary by department.")
            elif has_location:
                questions.append("Show average salary by location.")
            else:
                questions.append("Show average salary.")
        if has_identifier and has_department:
            questions.append("Show employee count by department.")
        elif has_department:
            questions.append("Show record count by department.")
        if has_identifier and has_location:
            questions.append("Show employee count by location.")
        elif has_location:
            questions.append("Show record count by location.")
        if has_attendance:
            questions.append("Give me the attendance summary.")
        return {"batch_id": canonical, "suggested_questions": questions}

    def clear_conversation(self, conversation_id: str | None) -> bool:
        if not conversation_id:
            return False
        removed = self.registry.clear(conversation_id)
        try:
            self.checkpointer.delete_thread(conversation_id)
        except (AttributeError, KeyError):
            pass
        return removed

    def _purge_expired_threads(self):
        for conversation_id in self.registry.purge():
            try:
                self.checkpointer.delete_thread(conversation_id)
            except (AttributeError, KeyError):
                pass

    @staticmethod
    def _evidence_matches_batch(evidence: Any, batch_id: str) -> bool:
        if not isinstance(evidence, dict) or evidence.get("batch_id") != batch_id:
            return False
        for step in evidence.get("steps", []):
            if not isinstance(step, dict) or not AnalystAgent._evidence_matches_batch(step.get("result"), batch_id):
                return False
        return True

    def ask(self, batch_id: str | None, question: str, conversation_id: str | None = None, history=None) -> dict[str, Any]:
        if not question or not question.strip():
            raise ValueError("Question must not be empty.")
        if len(question) > 2000:
            raise ValueError("Question must be 2,000 characters or fewer.")
        try:
            canonical = validate_batch_id(batch_id)
        except AnalystDataError as exc:
            return {"answer": str(exc), "conversation_id": None,
                    "batch_id": batch_id, "analysis_type": "error",
                    "supporting_data": None, "error_code": exc.code,
                    "model_status": "not_used"}
        self._purge_expired_threads()
        thread_id, _fresh_thread = self.registry.resolve(conversation_id, canonical)
        prior=[]
        for message in (history or [])[-20:]:
            role=message.get('role'); content=message.get('content','')
            if role in {'user','assistant'} and isinstance(content,str):
                prior.append(HumanMessage(content=content) if role=='user' else AIMessage(content=content))
        started = time.perf_counter()
        trace = SafeGraphTrace(
            TraceSettings.from_env(),
            request_id=current_diagnostic_context().get("request_id"),
        )
        graph_input = {
            "question": question.strip(), "batch_id": canonical,
            "conversation_id": thread_id, "messages": prior + [HumanMessage(content=question.strip())],
        }
        try:
            # We own trace creation and only send metric-only records. Explicitly
            # disable LangChain's implicit callback tracing here so prompts,
            # graph state, query results, and raw exceptions cannot escape.
            client = getattr(self.tools, "client", None)
            session = getattr(client, "request_session", None)
            with trace_context(trace), tracing_disabled_context(), (session() if callable(session) else nullcontext()):
                if trace.enabled:
                    result = {}
                    for event in self.graph.stream(
                        graph_input,
                        {"configurable": {"thread_id": thread_id}},
                        stream_mode="updates",
                    ):
                        if not isinstance(event, dict):
                            continue
                        for node_name, node_update in event.items():
                            if isinstance(node_update, dict):
                                result.update(node_update)
                            stage = {"start_request": "question_received", "dataset_context": "schema_discovery",
                                     "understand_question": "question_understanding", "tool_selection": "semantic_validation",
                                     "analysis": "analysis", "response": "answer_generation"}.get(node_name, "error_handling")
                            failed = isinstance(node_update, dict) and bool(node_update.get("error_code"))
                            trace.stage_completed(stage, status="failed" if failed else "success")
                else:
                    result = self.graph.invoke(
                        graph_input,
                        {"configurable": {"thread_id": thread_id}},
                    )
        except Exception as exc:
            metrics = trace.finish(status="failed", category="workflow_execution_error")
            logger.error(
                "analyst_graph_failed batch_id=%s conversation_id=%s error_type=%s",
                canonical, thread_id, type(exc).__name__,
            )
            # The API adapter should log a correlation ID server-side. Avoid
            # returning connector/API internals that could expose secrets.
            failure={"answer": "The analyst workflow failed unexpectedly. Check the backend logs and try again.",
                    "conversation_id": thread_id, "batch_id": canonical,
                    "analysis_type": "error", "supporting_data": None,
                    "error_code": "WORKFLOW_FAILED", **metrics}
            return failure
        actual_provider = getattr(getattr(self, "model", None), "last_used_provider", None) or getattr(self.config, "provider", "none")
        actual_model_name = None
        m_status = result.get("model_status")
        if m_status in {"planned", "configured"}:
            actual_model_name = getattr(getattr(self, "model", None), "last_used_model", None) or getattr(self.config, "model", None)
        elif m_status in {
            "deterministic_schema_plan", "deterministic_schema_fallback", "deterministic_schema_filter",
            "deterministic_schema_insights", "deterministic_lookup", "deterministic_clarification",
            "deterministic_quality", "deterministic_grouped_count", "deterministic_schema_count",
        }:
            actual_model_name = "deterministic"
            actual_provider = "deterministic"
        elif m_status in {"not_used", "not_configured"}:
            actual_model_name = "not_used"
            actual_provider = "not_used"
        logger.info("analyst_request_complete batch_id=%s conversation_id=%s duration_ms=%d provider=%s model=%s model_status=%s error_code=%s",
                    canonical, thread_id, round((time.perf_counter() - started) * 1000),
                    actual_provider, actual_model_name or "not_used",
                    result.get("model_status", "not_used"), result.get("error_code", ""))
        intent = result.get("intent", "unsupported")
        evidence = result.get("supporting_data")
        validation_started = time.perf_counter()
        matches = evidence is None or self._evidence_matches_batch(evidence, canonical)
        if evidence is not None:
            trace.stage_completed("result_validation", status="success" if matches else "failed",
                                  elapsed=max(0, round((time.perf_counter() - validation_started) * 1000)))
        if not matches:
            metrics = trace.finish(status="failed", category="EVIDENCE_BATCH_MISMATCH",
                                   question_category="error", model_name=actual_model_name)
            return {"answer": "The analysis result did not match the currently selected batch, so it was discarded. Please retry.",
                    "conversation_id": thread_id, "batch_id": canonical,
                    "analysis_type": "error", "supporting_data": None,
                    "error_code": "EVIDENCE_BATCH_MISMATCH", "model_status": "not_used", **metrics}
        failed = bool(result.get("error_code")) or intent == "error"
        incomplete = not failed and m_status in {"deterministic_schema_fallback", "fallback", "unavailable"}
        status = "failed" if failed else "incomplete" if incomplete else "success"
        category = result.get("error_code") or ("MODEL_UNAVAILABLE" if incomplete else "none")
        metrics = trace.finish(status=status, category=category,
                               question_category=intent, model_name=actual_model_name)
        response={"answer": result.get("answer", "I could not answer that from the selected upload."),
                "conversation_id": thread_id, "batch_id": canonical,
                "analysis_type": intent, "supporting_data": evidence,
                "error_code": result.get("error_code"),
                "model_status": result.get("model_status", "not_used"), **metrics}
        return response


def create_agent(**kwargs) -> AnalystAgent:
    return AnalystAgent(**kwargs)
