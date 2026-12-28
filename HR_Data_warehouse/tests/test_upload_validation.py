from pathlib import Path

from fastapi.testclient import TestClient

from backend import main as api


def _authenticated_client(monkeypatch, upload_root: Path):
    monkeypatch.setattr(api, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(api, "register_batch", lambda *_args: None)
    monkeypatch.setattr(api.ai_persistence, "assign_batch_owner", lambda *_args: None)
    monkeypatch.setattr(
        api.ai_auth,
        "resolve_session",
        lambda token: (
            {"user_id": "synthetic-user", "email": "synthetic@example.test"}
            if token == "synthetic-session"
            else None
        ),
    )
    client = TestClient(api.app)
    client.cookies.set(api.ai_auth.SESSION_COOKIE, "synthetic-session")
    return client


def test_upload_requires_authentication():
    response = TestClient(api.app).post(
        "/api/uploads",
        headers={"Origin": "http://127.0.0.1:5173"},
        files=[("files", ("synthetic.csv", "employee_number\nSYN-001\n", "text/csv"))],
    )

    assert response.status_code == 401


def test_authenticated_csv_upload_is_validated_and_staged(monkeypatch, tmp_path):
    client = _authenticated_client(monkeypatch, tmp_path)

    response = client.post(
        "/api/uploads",
        headers={"Origin": "http://127.0.0.1:5173"},
        files=[(
            "files",
            ("synthetic.csv", "employee_number,department\nSYN-001,Finance\n", "text/csv"),
        )],
    )

    assert response.status_code == 200
    upload = response.json()["uploads"][0]
    assert upload["status"] == "VALIDATED"
    assert upload["total_records"] == 1
    staged = tmp_path / f"{upload['batch_id']}.csv"
    assert staged.is_file()
    assert staged.read_text(encoding="utf-8").endswith("SYN-001,Finance\n")


def test_upload_rejects_unsupported_format_without_staging(monkeypatch, tmp_path):
    client = _authenticated_client(monkeypatch, tmp_path)

    response = client.post(
        "/api/uploads",
        headers={"Origin": "http://127.0.0.1:5173"},
        files=[("files", ("synthetic.exe", "not executable", "application/octet-stream"))],
    )

    assert response.status_code == 415
    assert list(tmp_path.iterdir()) == []
