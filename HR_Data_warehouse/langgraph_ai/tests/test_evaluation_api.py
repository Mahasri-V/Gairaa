from uuid import uuid4

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from langgraph_ai import api
from langgraph_ai.api import EvaluationCaseInput, EvaluationRequest


def authenticated_request(user_id="user-a"):
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": "/api/ai/evaluations",
             "raw_path": b"/api/ai/evaluations", "query_string": b"", "headers": [],
             "client": ("127.0.0.1", 1234), "server": ("127.0.0.1", 8000),
             "state": {"user": {"user_id": user_id, "email": "test@example.org"}}}
    return Request(scope)


def test_create_evaluation_requires_owned_batch_and_returns_persisted_session(monkeypatch):
    class Repository:
        def owns_batch(self, batch_id, user_id): return user_id == "user-a"
        def create_evaluation_session(self, user_id, batch_id, cases):
            assert user_id == "user-a" and cases[0]["question"] == "How many employees?"
            return "session-1"

    class Executor:
        def __init__(self): self.submitted = []
        def submit(self, *args): self.submitted.append(args)

    executor = Executor()
    monkeypatch.setattr(api, "get_repository", lambda: Repository())
    monkeypatch.setattr(api, "_job_executor", executor)
    request = EvaluationRequest(batch_id=uuid4(), cases=[EvaluationCaseInput(
        category="basic_employee_analytics", question="How many employees?",
        expected_answer=5, expected_source="source_verified")])
    response = api.create_evaluation(request, authenticated_request())
    assert response["session_id"] == "session-1"
    assert response["session_status"] == "RUNNING"
    assert len(executor.submitted) == 1


def test_create_evaluation_rejects_personal_questions_and_unowned_batches(monkeypatch):
    class Repository:
        def owns_batch(self, _batch, _user): return True
    monkeypatch.setattr(api, "get_repository", lambda: Repository())
    personal = EvaluationRequest(batch_id=uuid4(), cases=[EvaluationCaseInput(
        category="basic_employee_analytics", question="Show employee details for employee ID 2014")])
    with pytest.raises(HTTPException) as rejected:
        api.create_evaluation(personal, authenticated_request())
    assert rejected.value.status_code == 422

    class OtherOwner:
        def owns_batch(self, _batch, _user): return False
    monkeypatch.setattr(api, "get_repository", lambda: OtherOwner())
    aggregate = EvaluationRequest(batch_id=uuid4(), cases=[EvaluationCaseInput(
        category="basic_employee_analytics", question="How many rows?")])
    with pytest.raises(HTTPException) as rejected:
        api.create_evaluation(aggregate, authenticated_request())
    assert rejected.value.status_code == 404


def test_worker_scores_aggregate_case_and_persists_status(monkeypatch):
    class Repository:
        def __init__(self): self.updated = []; self.finished = []
        def list_pending_evaluation_results(self, _session, _user):
            return [{"test_id": "test-1", "category": "basic_employee_analytics",
                     "question": "How many employees?", "expected_answer": 10,
                     "expected_source": "source_verified"}]
        def update_evaluation_result(self, *args, **kwargs): self.updated.append((args, kwargs)); return True
        def finish_evaluation_session(self, *args): self.finished.append(args); return True

    class Agent:
        def ask(self, batch, question):
            assert batch == "batch-a" and question == "How many employees?"
            return {"answer": "There are 10 employees.", "supporting_data": {"count": 10},
                    "analysis_type": "row_count", "error_code": None, "trace_id": "trace-1"}

    repo = Repository()
    monkeypatch.setattr(api, "get_repository", lambda: repo)
    monkeypatch.setattr(api, "get_agent", lambda: Agent())
    api._run_evaluation_session("session-a", "batch-a", "user-a")
    _args, result = repo.updated[0]
    assert result["accuracy_status"] == "PASS"
    assert result["score"] == 10
    assert result["execution_status"] == "SUCCESS"
    assert result["trace_id"] == "trace-1"
    assert "not independently verified" in result["evaluation_reason"]
    assert repo.finished == [("session-a", "user-a", "SUCCESS")]
