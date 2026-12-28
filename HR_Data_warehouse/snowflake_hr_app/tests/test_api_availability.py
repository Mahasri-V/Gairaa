from pathlib import Path
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import main as api  # noqa: E402


def test_liveness_does_not_depend_on_snowflake(monkeypatch):
    def unavailable():
        raise RuntimeError("warehouse unavailable")

    monkeypatch.setattr(api, "connect", unavailable)
    response = TestClient(api.app).get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "snowflake-hr-data-warehouse-api",
    }


def test_lifespan_initializes_ai_schema_once(monkeypatch):
    initialized = []
    monkeypatch.setattr(api.ai_persistence, "initialize_schema", lambda: initialized.append(True))

    with TestClient(api.app):
        assert initialized == [True]

    assert initialized == [True]


def test_snowflake_health_reports_warehouse_failure_separately(monkeypatch):
    def unavailable():
        raise RuntimeError("warehouse unavailable")

    monkeypatch.setattr(api, "connect", unavailable)
    monkeypatch.setattr(api.ai_auth, "resolve_session", lambda _token: {"user_id": "test-user", "email": "test@example.org"})
    response = TestClient(api.app).get("/api/health")

    assert response.status_code == 503
    assert "Snowflake unavailable" in response.json()["detail"]


def test_private_api_rejects_unauthenticated_requests():
    response = TestClient(api.app).get("/api/batches")
    assert response.status_code == 401


def test_liveness_and_existing_api_routes_are_registered():
    paths = api.app.openapi()["paths"]

    assert "/health" in paths
    assert "/api/health" in paths
    assert "/api/ai/chat/jobs" in paths
    assert "/api/batches" in paths


def test_cors_allows_frontend_origins_and_history_methods():
    client = TestClient(api.app)
    for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
        response = client.options(
            "/api/ai/conversations/test-id",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "PATCH",
                "Access-Control-Request-Headers": "content-type",
            },
        )

        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == origin
        assert "PATCH" in response.headers["access-control-allow-methods"]
        assert "DELETE" in response.headers["access-control-allow-methods"]


def test_cors_does_not_allow_an_unconfigured_origin():
    response = TestClient(api.app).options(
        "/api/ai/conversations/test-id",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "PATCH",
        },
    )

    assert "access-control-allow-origin" not in response.headers
