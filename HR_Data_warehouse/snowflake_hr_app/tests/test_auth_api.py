from pathlib import Path
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import main as api  # noqa: E402


def test_auth_routes_set_http_only_cookie_and_logout_revokes_session(monkeypatch):
    active = {"token-1": {"user_id": "user-a", "email": "a@example.org"}}
    monkeypatch.setattr(api.ai_auth, "register", lambda email, password, confirm: {
        "user_id": "user-a", "email": email.strip().lower(),
    })
    monkeypatch.setattr(api.ai_auth, "create_session", lambda user_id: ("token-1", None))
    monkeypatch.setattr(api.ai_auth, "resolve_session", lambda token: active.get(token))
    monkeypatch.setattr(api.ai_auth, "revoke_session", lambda token: active.pop(token, None))
    monkeypatch.setattr(api.ai_persistence, "list_user_batch_ids", lambda user_id: [])
    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *args): return False
    class Connection:
        def cursor(self): return Cursor()
        def close(self): pass
    monkeypatch.setattr(api, "connect", lambda: Connection())
    client = TestClient(api.app)
    origin = {"Origin": "http://127.0.0.1:5173"}

    registered = client.post("/api/auth/register", headers=origin, json={
        "email": " A@Example.Org ", "password": "correct horse battery 21",
        "confirm_password": "correct horse battery 21",
    })
    assert registered.status_code == 201
    assert registered.json() == {"user_id": "user-a", "email": "a@example.org"}
    assert "httponly" in registered.headers["set-cookie"].lower()
    assert client.get("/api/batches").json() == {"batches": []}

    logged_out = client.post("/api/auth/logout", headers=origin)
    assert logged_out.status_code == 204
    assert client.get("/api/ai/conversations").status_code == 401


def test_cookie_secure_flag_can_be_enabled_for_production(monkeypatch):
    monkeypatch.setenv("HR_COOKIE_SECURE", "true")
    assert api.ai_auth.is_secure_cookie() is True
