"""Standalone FastAPI router; include it only after approval to edit the app."""

from __future__ import annotations

import logging
import time
from typing import Any, TYPE_CHECKING
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field

from .tools import AnalystDataError, DatasetNotFound, NoDatasetSelected, PipelineNotComplete
from . import persistence
from .diagnostics import diagnostic_context, current_diagnostic_context

if TYPE_CHECKING:
    from .agent import AnalystAgent


def _require_authenticated(request: Request) -> None:
    if not getattr(request.state, "user", None):
        raise HTTPException(401, "Authentication is required.")


router = APIRouter(prefix="/api/ai", tags=["AI Data Analyst"], dependencies=[Depends(_require_authenticated)])
_agent: Any = None
logger = logging.getLogger(__name__)
_job_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ai-analyst")

def get_repository():
    """Persistence boundary, injectable by API tests and deployments."""
    return persistence


def _user_id(request: Request | None) -> str | None:
    user = getattr(getattr(request, "state", None), "user", None)
    return str(user["user_id"]) if user else None


def get_agent() -> AnalystAgent:
    """Lazily create one agent/checkpointer per API worker process."""
    global _agent
    if _agent is None:
        from .agent import AnalystAgent

        _agent = AnalystAgent()
    return _agent


class ChatRequest(BaseModel):
    batch_id: UUID | None = None
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, max_length=128)
    request_id: UUID = Field(default_factory=uuid4)

class RenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=100)


_EVALUATION_CATEGORIES = (
    "basic_employee_analytics", "salary_analysis", "department_analysis",
    "attendance_analysis", "training_and_satisfaction", "data_quality",
    "complex_analytics",
)


class EvaluationCaseInput(BaseModel):
    category: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=2000)
    expected_answer: Any | None = None
    expected_source: str = "not_provided"


class EvaluationRequest(BaseModel):
    batch_id: UUID
    cases: list[EvaluationCaseInput] = Field(min_length=1, max_length=30)


def _evaluation_user_id(request: Request | None) -> str:
    user_id = _user_id(request)
    if not user_id:
        raise HTTPException(401, "Authentication is required.")
    return user_id


def _run_evaluation_session(session_id: str, batch_id: str, user_id: str) -> None:
    """Worker persists per-case outcomes; raw exceptions never enter evaluation rows."""
    repository = get_repository()
    session_status = "SUCCESS"
    try:
        cases = repository.list_pending_evaluation_results(session_id, user_id)
        for case in cases:
            started_at = datetime.now(timezone.utc)
            started_clock = time.perf_counter()
            try:
                result = get_agent().ask(batch_id, case["question"])
                elapsed = max(0, round((time.perf_counter() - started_clock) * 1000))
                from .evaluation import compare_answer, safe_actual_result

                actual, omitted = safe_actual_result(result)
                if result.get("error_code") or result.get("execution_status") == "INCOMPLETE":
                    execution_status = "FAILED"
                    accuracy_status, score = "NOT_EVALUATED", 0
                    reason = "The analyst did not complete this question; accuracy was not scored."
                    error_message = str(result.get("error_code") or result.get("error_category") or "INCOMPLETE")[:80]
                    session_status = "PARTIAL"
                else:
                    execution_status = "SUCCESS"
                    accuracy_status, score, reason = compare_answer(
                        case.get("expected_answer"), actual, omitted=omitted
                    )
                    error_message = None
                if case.get("expected_source") in {"manual", "source_verified", "synthetic"}:
                    reason += f" Expected answer provenance supplied as {case['expected_source']}; it is not independently verified by this endpoint."
                repository.update_evaluation_result(
                    session_id, case["test_id"], user_id,
                    actual_answer=actual, started_at=started_at,
                    completed_at=datetime.now(timezone.utc), response_time_ms=elapsed,
                    execution_status=execution_status, accuracy_status=accuracy_status,
                    score=score, evaluation_reason=reason, error_message=error_message,
                    trace_id=result.get("trace_id"),
                )
            except Exception as exc:
                session_status = "ERROR"
                logger.error("evaluation_case_failed session_id=%s test_id=%s error_category=%s",
                             session_id, case["test_id"], type(exc).__name__)
                repository.update_evaluation_result(
                    session_id, case["test_id"], user_id,
                    started_at=started_at, completed_at=datetime.now(timezone.utc),
                    response_time_ms=max(0, round((time.perf_counter() - started_clock) * 1000)),
                    execution_status="ERROR", accuracy_status="NOT_EVALUATED",
                    score=0, evaluation_reason="The analyst evaluation failed before a comparable answer was saved.",
                    error_message="Evaluation execution failed. See the local application log.",
                )
        repository.finish_evaluation_session(session_id, user_id, session_status)
    except Exception as exc:
        logger.error("evaluation_session_failed session_id=%s error_category=%s", session_id, type(exc).__name__)
        try:
            repository.finish_evaluation_session(session_id, user_id, "ERROR")
        except Exception as finish_exc:
            logger.error("evaluation_session_status_save_failed session_id=%s error_category=%s",
                         session_id, type(finish_exc).__name__)


@router.post("/evaluations", status_code=status.HTTP_202_ACCEPTED)
def create_evaluation(body: EvaluationRequest, request: Request = None):
    user_id = _evaluation_user_id(request)
    batch_id = str(body.batch_id)
    repository = get_repository()
    if not repository.owns_batch(batch_id, user_id):
        raise HTTPException(404, "The selected upload batch is not available to this account.")
    from .evaluation import validate_aggregate_question, validate_expected_answer

    cases = []
    for case in body.cases:
        if case.category not in _EVALUATION_CATEGORIES:
            raise HTTPException(422, f"Unsupported evaluation category: {case.category}")
        if case.expected_source not in {"source_verified", "synthetic", "manual", "not_provided"}:
            raise HTTPException(422, "expected_source must be source_verified, synthetic, manual, or not_provided.")
        try:
            validate_aggregate_question(case.question)
            validate_expected_answer(case.expected_answer)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        cases.append(case.model_dump())
    try:
        session_id = repository.create_evaluation_session(user_id, batch_id, cases)
    except PermissionError as exc:
        raise HTTPException(404, "The selected upload batch is not available to this account.") from exc
    except Exception as exc:
        logger.error("evaluation_session_create_failed user_id=%s error_category=%s", user_id, type(exc).__name__)
        raise HTTPException(503, "PostgreSQL could not save the AI evaluation session.") from exc
    try:
        _job_executor.submit(_run_evaluation_session, session_id, batch_id, user_id)
    except Exception as exc:
        logger.error("evaluation_dispatch_failed session_id=%s error_category=%s", session_id, type(exc).__name__)
        try:
            repository.finish_evaluation_session(session_id, user_id, "ERROR")
        except Exception:
            logger.error("evaluation_dispatch_status_save_failed session_id=%s", session_id)
        raise HTTPException(503, "The evaluation session was saved but could not be started.") from exc
    return {"session_id": session_id, "batch_id": batch_id, "session_status": "RUNNING",
            "total_questions": len(cases)}


@router.get("/evaluations/sessions")
def list_evaluation_sessions(request: Request = None, limit: int = 50):
    user_id = _evaluation_user_id(request)
    if limit < 1 or limit > 100:
        raise HTTPException(422, "limit must be between 1 and 100.")
    try:
        return {"sessions": get_repository().list_evaluation_sessions(user_id, limit)}
    except Exception as exc:
        logger.error("evaluation_history_read_failed user_id=%s error_category=%s", user_id, type(exc).__name__)
        raise HTTPException(503, "PostgreSQL evaluation history is unavailable.") from exc


@router.get("/evaluations/sessions/{session_id}")
def get_evaluation_session(session_id: UUID, request: Request = None):
    user_id = _evaluation_user_id(request)
    try:
        session = get_repository().get_evaluation_session(str(session_id), user_id)
    except Exception as exc:
        logger.error("evaluation_session_read_failed user_id=%s error_category=%s", user_id, type(exc).__name__)
        raise HTTPException(503, "PostgreSQL evaluation history is unavailable.") from exc
    if not session:
        raise HTTPException(404, "Evaluation session not found.")
    return session


@router.post("/evaluations/langsmith-dataset")
def create_langsmith_synthetic_dataset(request: Request = None):
    _evaluation_user_id(request)
    try:
        from .evaluation import ensure_langsmith_synthetic_dataset
        return ensure_langsmith_synthetic_dataset()
    except Exception as exc:
        logger.error("langsmith_dataset_setup_failed error_category=%s", type(exc).__name__)
        raise HTTPException(503, "Could not create the synthetic LangSmith dataset. Check the backend configuration and local logs.") from exc

@router.get("/conversations")
def list_conversations(request: Request = None):
    from .persistence import list_conversations
    try:
        user_id=_user_id(request)
        return {"conversations": list_conversations(user_id) if user_id else list_conversations()}
    except Exception as exc: raise HTTPException(503, "Chat history storage is unavailable.") from exc

@router.get("/conversations/{conversation_id}")
def load_conversation(conversation_id: str, request: Request = None):
    from .persistence import get_conversation
    try:
        user_id=_user_id(request)
        item=get_conversation(conversation_id, user_id) if user_id else get_conversation(conversation_id)
        if not item: raise HTTPException(404, "Conversation not found.")
        return item
    except HTTPException: raise
    except Exception as exc: raise HTTPException(503, "Chat history storage is unavailable.") from exc

@router.patch("/conversations/{conversation_id}")
def rename_conversation(conversation_id: str, body: RenameRequest, request: Request = None):
    from .persistence import rename_conversation as rename
    try:
        user_id=_user_id(request)
        ok=rename(conversation_id, body.title.strip(), user_id) if user_id else rename(conversation_id, body.title.strip())
        if not ok: raise HTTPException(404, "Conversation not found.")
        return {"conversation_id":conversation_id,"title":body.title.strip()}
    except HTTPException: raise
    except Exception as exc: raise HTTPException(503, "Chat history storage is unavailable.") from exc


class ChatResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    answer: str
    conversation_id: str | None
    batch_id: str | None
    analysis_type: str
    supporting_data: dict[str, Any] | None = None
    error_code: str | None = None
    model_status: str = "not_used"
    trace_id: str | None = None
    request_id: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    response_time_ms: int | None = None
    execution_status: str | None = None
    error_category: str | None = None
    model_name: str | None = None
    workflow_name: str | None = None


class ChatJobStatus(BaseModel):
    request_id: str
    status: str
    stage: str
    result: ChatResponse | None = None
    error: Any = None


def _job_snapshot(job: dict[str, Any]) -> ChatJobStatus:
    return ChatJobStatus(
        request_id=job["request_id"], status=job["status"], stage=job["stage"],
        result=job.get("result"), error=job.get("error"),
    )


def _job_progress(request_id: str, stage: str) -> None:
    if not get_repository().update_chat_job(request_id, status="running", stage=stage):
        raise RuntimeError("The shared analyst job record disappeared during processing.")


def _process_chat_job(request_id: str, request: ChatRequest, user_id: str | None = None) -> None:
    with diagnostic_context(request_id=request_id, batch_id=str(request.batch_id or "")):
        _process_chat_job_inner(request_id, request, user_id)


def _process_chat_job_inner(request_id: str, request: ChatRequest, user_id: str | None = None) -> None:
    started = time.perf_counter()
    try:
        if not get_repository().update_chat_job(
            request_id, status="running", **({"user_id": user_id} if user_id else {}),
            stage="Identifying the selected dataset and restoring conversation context…",
        ):
            logger.error("analyst_chat_job_missing_before_processing request_id=%s", request_id)
            return
        if user_id:
            result = _execute_chat(request, user_id=user_id, _job_progress=lambda stage: _job_progress(request_id, stage))
        else:
            result = _execute_chat(request, _job_progress=lambda stage: _job_progress(request_id, stage))
        if not get_repository().update_chat_job(
            request_id, status="completed", stage="Preparing your results and chart…", **({"user_id": user_id} if user_id else {}),
            result=result.model_dump(mode="json"),
        ):
            logger.error("analyst_chat_job_missing_after_processing request_id=%s", request_id)
    except HTTPException as exc:
        try:
            get_repository().update_chat_job(
                request_id, status="failed", stage="The request failed.", error=exc.detail, **({"user_id": user_id} if user_id else {}),
            )
        except Exception as exc:
            logger.error(
                "analyst_chat_job_failure_state_unavailable request_id=%s error_type=%s",
                request_id, type(exc).__name__,
            )
    except Exception as exc:
        logger.error("analyst_chat_job_failed request_id=%s error_type=%s", request_id, type(exc).__name__)
        try:
            get_repository().update_chat_job(
                request_id, status="failed", stage="The request failed.", **({"user_id": user_id} if user_id else {}),
                error="The analyst job failed unexpectedly. Check backend logs.",
            )
        except Exception as exc:
            logger.error(
                "analyst_chat_job_failure_state_unavailable request_id=%s error_type=%s",
                request_id, type(exc).__name__,
            )
    finally:
        logger.info("analyst_chat_job_complete request_id=%s duration_ms=%d",
                    request_id, round((time.perf_counter() - started) * 1000))


def _http_error(exc: AnalystDataError) -> HTTPException:
    if isinstance(exc, NoDatasetSelected):
        code = status.HTTP_400_BAD_REQUEST
    elif isinstance(exc, DatasetNotFound):
        code = status.HTTP_404_NOT_FOUND
    elif isinstance(exc, PipelineNotComplete):
        code = status.HTTP_409_CONFLICT
    else:
        code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HTTPException(status_code=code, detail={"code": exc.code, "message": str(exc)})


def _execute_chat(request: ChatRequest, user_id: str | None = None, _job_progress=None):
    """Answer a question using only the selected, completed upload batch."""
    started = time.perf_counter()
    stage = "conversation_load"
    conversation_started = time.perf_counter()
    try:
        if _job_progress:
            _job_progress("Restoring conversation and checking the selected batch…")
        try:
            repo=get_repository()
            if request.conversation_id:
                saved = repo.get_conversation(request.conversation_id, user_id) if user_id else repo.get_conversation(request.conversation_id)
            else:
                saved = None
        except Exception as exc:
            logger.error(
                "analyst_persistence_failed stage=conversation_load error_type=%s",
                type(exc).__name__,
            )
            raise HTTPException(status_code=503, detail={
                "code": "CHAT_PERSISTENCE_UNAVAILABLE",
                "message": "PostgreSQL chat history storage is unavailable.",
            }) from exc
        if request.conversation_id and not saved:
            raise HTTPException(404, detail={"code":"CONVERSATION_NOT_FOUND","message":"Saved conversation not found."})
        batch = str(request.batch_id) if request.batch_id else (saved["batch_id"] if saved else None)
        if saved and request.batch_id and saved["batch_id"] != batch:
            raise HTTPException(409, detail={"code":"CONVERSATION_BATCH_MISMATCH","message":"Conversation is bound to another dataset."})
        if batch and user_id and not repo.owns_batch(batch, user_id):
            raise HTTPException(404, detail={"code":"DATASET_NOT_FOUND","message":"The selected upload batch is not available to this account."})
        logger.info("analyst_api_stage request_id=%s stage=conversation_load duration_ms=%d batch_id=%s",
                    current_diagnostic_context().get("request_id", ""),
                    round((time.perf_counter() - conversation_started) * 1000), batch or "")
        stage = "agent_workflow"
        agent_started = time.perf_counter()
        if _job_progress:
            _job_progress("Understanding your question and querying Snowflake…")
        try:
            result = get_agent().ask(
                batch,
                request.question,
                request.conversation_id,
                saved.get('messages',[]) if saved else [],
            )
        except AnalystDataError as exc:
            raise _http_error(exc) from exc
        except Exception as exc:
            logger.error(
                "analyst_processing_failed batch_id=%s error_type=%s",
                batch or "", type(exc).__name__,
            )
            raise HTTPException(status_code=503, detail={
                "code": "ANALYST_PROCESSING_FAILED",
                "message": "The analyst could not complete this request. Snowflake or the analysis model may be unavailable.",
            }) from exc
        logger.info("analyst_api_stage request_id=%s stage=agent_workflow duration_ms=%d batch_id=%s analysis_type=%s",
                    current_diagnostic_context().get("request_id", ""),
                    round((time.perf_counter() - agent_started) * 1000), batch or "",
                    result.get("analysis_type", ""))
        if result.get("conversation_id"):
            stage = "conversation_save"
            if _job_progress:
                _job_progress("Saving your answer and supporting data…")
            save_started = time.perf_counter()
            try:
                evidence={"status":"failed" if result.get("error_code") else "incomplete" if result.get("execution_status") == "INCOMPLETE" else "completed","supporting_data":result.get("supporting_data"),"error_code":result.get("error_code")}
                if user_id:
                    repo.save_turn(result["conversation_id"],result["batch_id"],request.question,result["answer"],evidence,user_id)
                else:
                    repo.save_turn(result["conversation_id"],result["batch_id"],request.question,result["answer"],evidence)
            except Exception as exc:
                logger.error(
                    "analyst_persistence_failed stage=conversation_save batch_id=%s error_type=%s",
                    result.get("batch_id", ""), type(exc).__name__,
                )
                raise HTTPException(status_code=503, detail={
                    "code": "CHAT_PERSISTENCE_UNAVAILABLE",
                    "message": "The answer was not saved to PostgreSQL chat history. Retry after storage is available.",
                }) from exc
            logger.info("analyst_api_stage request_id=%s stage=conversation_save duration_ms=%d batch_id=%s",
                        current_diagnostic_context().get("request_id", ""),
                        round((time.perf_counter() - save_started) * 1000), result.get("batch_id", ""))
        return ChatResponse(**result)
    except AnalystDataError as exc:
        raise _http_error(exc) from exc
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("analyst_api_failed stage=%s error_type=%s", stage, type(exc).__name__)
        raise HTTPException(status_code=503, detail={"code":"CHAT_PERSISTENCE_UNAVAILABLE","message":"PostgreSQL chat history storage is unavailable."}) from exc
    finally:
        logger.info("analyst_api_request_complete request_id=%s batch_id=%s stage=%s duration_ms=%d",
                    current_diagnostic_context().get("request_id", ""),
                    current_diagnostic_context().get("batch_id", ""),
                    stage, round((time.perf_counter() - started) * 1000))


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, http_request: Request = None):
    """Synchronous compatibility route using the same application workflow."""
    with diagnostic_context(request_id=str(request.request_id), batch_id=str(request.batch_id or "")):
        return _execute_chat(request, _user_id(http_request))


@router.post("/chat/jobs", status_code=status.HTTP_202_ACCEPTED, response_model=ChatJobStatus)
def submit_chat_job(request: ChatRequest, http_request: Request = None):
    """Queue one analyst request with PostgreSQL-shared polling state."""
    request_id = str(request.request_id)
    user_id = _user_id(http_request)
    if request.batch_id and user_id and not persistence.owns_batch(str(request.batch_id), user_id):
        raise HTTPException(404, detail="The selected upload batch is not available to this account.")
    fingerprint = sha256(json.dumps({
        "batch_id": str(request.batch_id) if request.batch_id else None,
        "conversation_id": request.conversation_id,
        "question": request.question.strip(),
    }, sort_keys=True).encode("utf-8")).hexdigest()
    repository = get_repository()
    try:
        existing = repository.get_chat_job(request_id, user_id) if user_id else repository.get_chat_job(request_id)
        if existing:
            if existing["fingerprint"] != fingerprint:
                raise HTTPException(409, detail="request_id was already used for a different analyst question.")
            return _job_snapshot(existing)
        active_jobs=repository.count_active_chat_jobs(user_id) if user_id else repository.count_active_chat_jobs()
        if active_jobs >= 32:
            raise HTTPException(503, detail="The analyst is busy. Wait for a running request to finish, then retry.")
        if user_id:
            job, created = repository.create_chat_job(request_id, fingerprint, str(request.batch_id) if request.batch_id else None,
                                                       request.conversation_id, user_id)
        else:
            job, created = repository.create_chat_job(request_id, fingerprint, str(request.batch_id) if request.batch_id else None,
                                                       request.conversation_id)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(
            "analyst_job_persistence_failed stage=submit request_id=%s error_type=%s",
            request_id, type(exc).__name__,
        )
        raise HTTPException(status_code=503, detail={
            "code": "CHAT_PERSISTENCE_UNAVAILABLE",
            "message": "PostgreSQL could not store the analyst request. Retry when chat storage is available.",
        }) from exc
    if created:
        try:
            if user_id:
                _job_executor.submit(_process_chat_job, request_id, request.model_copy(), user_id)
            else:
                _job_executor.submit(_process_chat_job, request_id, request.model_copy())
        except Exception as exc:
            try:
                repository.update_chat_job(
                    request_id, status="failed", stage="The request could not be started.",
                    **({"user_id": user_id} if user_id else {}),
                    error="The analyst could not start this request.",
                )
            except Exception as persistence_exc:
                logger.error(
                    "analyst_job_persistence_failed stage=dispatch request_id=%s error_type=%s",
                    request_id, type(persistence_exc).__name__,
                )
            raise HTTPException(503, detail="The analyst could not start this request.") from exc
    logger.info("analyst_chat_job_submitted request_id=%s batch_id=%s", request_id, request.batch_id or "")
    return _job_snapshot(job)


@router.get("/chat/jobs/{request_id}", response_model=ChatJobStatus)
def get_chat_job(request_id: UUID, request: Request = None):
    key = str(request_id)
    try:
        user_id=_user_id(request)
        job = get_repository().get_chat_job(key, user_id) if user_id else get_repository().get_chat_job(key)
    except Exception as exc:
        logger.error(
            "analyst_job_persistence_failed stage=poll request_id=%s error_type=%s",
            key, type(exc).__name__,
        )
        raise HTTPException(status_code=503, detail={
            "code": "CHAT_PERSISTENCE_UNAVAILABLE",
            "message": "PostgreSQL could not retrieve analyst request status.",
        }) from exc
    if not job:
        raise HTTPException(404, detail="Analyst request was not found or has expired.")
    return _job_snapshot(job)


@router.get("/dataset-context/{batch_id}")
def dataset_context(batch_id: UUID, request: Request = None):
    try:
        user_id=_user_id(request)
        if user_id and not persistence.owns_batch(str(batch_id), user_id):
            raise HTTPException(404, "Upload batch not found.")
        return get_agent().dataset_context(str(batch_id))
    except HTTPException:
        raise
    except AnalystDataError as exc:
        raise _http_error(exc) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail={"code": "SNOWFLAKE_UNAVAILABLE", "message": "The selected upload context is unavailable."}) from exc


@router.get("/suggested-questions/{batch_id}")
def suggested_questions(batch_id: UUID, request: Request = None):
    started = time.perf_counter()
    try:
        user_id=_user_id(request)
        if user_id and not persistence.owns_batch(str(batch_id), user_id):
            raise HTTPException(404, "Upload batch not found.")
        result = get_agent().suggested_questions(str(batch_id))
        logger.info(
            "analyst_suggested_questions_complete batch_id=%s duration_ms=%d count=%d",
            batch_id,
            round((time.perf_counter() - started) * 1000),
            len(result.get("suggested_questions", [])),
        )
        return result
    except HTTPException:
        raise
    except AnalystDataError as exc:
        logger.warning(
            "analyst_suggested_questions_data_error batch_id=%s code=%s duration_ms=%d",
            batch_id, exc.code, round((time.perf_counter() - started) * 1000),
        )
        raise _http_error(exc) from exc
    except Exception as exc:
        logger.error(
            "analyst_suggested_questions_failed batch_id=%s duration_ms=%d error_type=%s",
            batch_id, round((time.perf_counter() - started) * 1000), type(exc).__name__,
        )
        raise HTTPException(status_code=503, detail={"code": "SNOWFLAKE_UNAVAILABLE", "message": "Suggested questions are unavailable until the upload can be read."}) from exc


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def clear_conversation(conversation_id: str, request: Request = None):
    try:
        user_id=_user_id(request)
        removed=get_repository().delete_conversation(conversation_id, user_id) if user_id else get_repository().delete_conversation(conversation_id)
    except Exception as exc: raise HTTPException(503,"Chat history storage is unavailable.") from exc
    get_agent().clear_conversation(conversation_id)
    if not removed:
        raise HTTPException(status_code=404, detail={"code": "CONVERSATION_NOT_FOUND", "message": "The conversation has expired or does not exist."})
    return Response(status_code=status.HTTP_204_NO_CONTENT)

@router.delete("/conversations", status_code=status.HTTP_204_NO_CONTENT)
def clear_all(request: Request = None, confirmation: bool = False):
    if not confirmation: raise HTTPException(400,"confirmation=true is required")
    try:
        user_id=_user_id(request)
        get_repository().clear_all_conversations(user_id) if user_id else get_repository().clear_all_conversations()
    except Exception as exc: raise HTTPException(503,"Chat history storage is unavailable.") from exc
    return Response(status_code=204)
