from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pytest

from langgraph_ai import persistence


class FakeCursor:
    def __init__(self, one=None, many=None):
        self.one = one
        self.many = many or []
        self.rowcount = 1
        self.calls = []

    def __enter__(self): return self
    def __exit__(self, *_args): return False
    def execute(self, sql, params=()): self.calls.append((sql, params))
    def executemany(self, sql, seq): self.calls.append((sql, list(seq)))
    def fetchone(self): return self.one
    def fetchall(self): return self.many


class FakeConnection:
    def __init__(self, cursor): self._cursor = cursor; self.commits = 0; self.closed = False
    def cursor(self): return self._cursor
    def commit(self): self.commits += 1
    def close(self): self.closed = True


def install_connection(monkeypatch, cursor):
    connection = FakeConnection(cursor)
    @contextmanager
    def opened():
        yield connection
        connection.close()
    monkeypatch.setattr(persistence, "connection", opened)
    return connection


def test_create_evaluation_session_inserts_user_owned_session_and_pending_results(monkeypatch):
    cursor = FakeCursor(one=(1,))
    connection = install_connection(monkeypatch, cursor)
    session_id = persistence.create_evaluation_session("user-1", "batch-1", [
        {"category": "salary_analysis", "question": "Average salary?", "expected_answer": 42,
         "expected_source": "source_verified"},
    ])
    assert session_id
    assert connection.commits == 1
    assert "ai_user_batches" in cursor.calls[0][0]
    assert "ai_test_sessions" in cursor.calls[1][0]
    assert "ai_test_results" in cursor.calls[2][0]
    assert cursor.calls[2][1][0][4] == "42"
    assert cursor.calls[2][1][0][5] == "source_verified"


def test_create_evaluation_session_rejects_other_users_batch_without_commit(monkeypatch):
    cursor = FakeCursor(one=None)
    connection = install_connection(monkeypatch, cursor)
    with pytest.raises(PermissionError):
        persistence.create_evaluation_session("user-a", "batch-b", [{"category": "x", "question": "q"}])
    assert connection.commits == 0
    assert len(cursor.calls) == 1


def test_pending_results_and_session_retrieval_are_user_scoped(monkeypatch):
    pending = FakeCursor(many=[("test-1", "data_quality", "Missing values?", None, "not_provided")])
    install_connection(monkeypatch, pending)
    assert persistence.list_pending_evaluation_results("session-a", "user-a")[0]["test_id"] == "test-1"
    assert "S.user_id=%s" in pending.calls[0][0]
    assert pending.calls[0][1] == ("session-a", "user-a")

    started = datetime.now(timezone.utc)
    session_row = ("session-a", "batch-a", started, None, 1, 0, 0, 0, 0, 0, None, None, "RUNNING", started)
    result_row = ("test-1", "session-a", "data_quality", "Missing values?", None, "not_provided",
                  {"answer": "Not evaluated"}, started, None, 10, "SUCCESS", "NOT_EVALUATED", 0, 10,
                  "No baseline", None, "trace-id", started)
    get_cursor = FakeCursor(one=session_row, many=[result_row])
    install_connection(monkeypatch, get_cursor)
    loaded = persistence.get_evaluation_session("session-a", "user-a")
    assert loaded["batch_id"] == "batch-a"
    assert loaded["results"][0]["test_id"] == "test-1"
    assert loaded["results"][0]["trace_id"] == "trace-id"
    assert "user_id=%s" in get_cursor.calls[0][0]


def test_result_update_and_session_finish_are_transactional(monkeypatch):
    cursor = FakeCursor()
    connection = install_connection(monkeypatch, cursor)
    now = datetime.now(timezone.utc)
    assert persistence.update_evaluation_result(
        "session-a", "test-a", "user-a", actual_answer={"count": 7}, started_at=now,
        completed_at=now, response_time_ms=321, execution_status="SUCCESS",
        accuracy_status="PASS", score=10, evaluation_reason="Matched", trace_id="trace-a",
    )
    assert "S.user_id=%s" in cursor.calls[0][0]
    assert cursor.calls[0][1][0] == '{"count": 7}'
    assert cursor.calls[0][1][-1] == "user-a"
    assert persistence.finish_evaluation_session("session-a", "user-a", "SUCCESS")
    assert "accuracy_percentage" in cursor.calls[1][0]
    assert connection.commits == 2


def test_evaluation_migration_is_additive_and_idempotent():
    migration = Path(__file__).resolve().parents[2] / "snowflake_hr_app" / "sql" / "postgres" / "003_ai_evaluation_history.sql"
    sql = migration.read_text(encoding="utf-8").upper()
    assert "CREATE TABLE IF NOT EXISTS PUBLIC.AI_TEST_SESSIONS" in sql
    assert "CREATE TABLE IF NOT EXISTS PUBLIC.AI_TEST_RESULTS" in sql
    assert "ON DELETE CASCADE" in sql
    assert "DROP TABLE" not in sql
    assert "TRUNCATE" not in sql
