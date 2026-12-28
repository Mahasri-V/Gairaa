import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import main as api  # noqa: E402


def test_required_airflow_without_url_does_not_fall_back(monkeypatch, tmp_path):
    batch_id = "123e4567-e89b-12d3-a456-426614174000"
    (tmp_path / f"{batch_id}.csv").write_text("employee_id\nsynthetic-1\n", encoding="utf-8")
    enqueued = []

    monkeypatch.setattr(api, "UPLOAD_ROOT", tmp_path)
    monkeypatch.setattr(api, "_assert_batch_owner", lambda *_args: None)
    monkeypatch.setattr(
        api,
        "_get_batch",
        lambda _batch_id: {
            "status": "VALIDATED",
            "file_format": "csv",
            "source_file": "synthetic.csv",
        },
    )
    monkeypatch.setattr(api.ai_auth, "resolve_session", lambda _token: {
        "user_id": "synthetic-user",
        "email": "synthetic@example.test",
    })
    monkeypatch.setattr(api, "process_batch", lambda *args: enqueued.append(args))
    monkeypatch.delenv("HR_SNOWFLAKE_AIRFLOW_REQUIRED", raising=False)
    monkeypatch.delenv("HR_SNOWFLAKE_AIRFLOW_API_URL", raising=False)

    response = TestClient(api.app).post(
        f"/api/batches/{batch_id}/run",
        headers={"Origin": "http://127.0.0.1:5173"},
    )

    assert response.status_code == 503
    assert "required" in response.json()["detail"].lower()
    assert not enqueued


def test_legacy_background_processing_requires_explicit_opt_out(monkeypatch, tmp_path):
    batch_id = "123e4567-e89b-12d3-a456-426614174000"
    (tmp_path / f"{batch_id}.csv").write_text("employee_id\nsynthetic-1\n", encoding="utf-8")
    enqueued = []

    monkeypatch.setattr(api, "UPLOAD_ROOT", tmp_path)
    monkeypatch.setattr(api, "_assert_batch_owner", lambda *_args: None)
    monkeypatch.setattr(
        api,
        "_get_batch",
        lambda _batch_id: {
            "status": "VALIDATED",
            "file_format": "csv",
            "source_file": "synthetic.csv",
        },
    )
    monkeypatch.setattr(api.ai_auth, "resolve_session", lambda _token: {
        "user_id": "synthetic-user",
        "email": "synthetic@example.test",
    })
    monkeypatch.setattr(api, "process_batch", lambda *args: enqueued.append(args))
    monkeypatch.setenv("HR_SNOWFLAKE_AIRFLOW_REQUIRED", "false")
    monkeypatch.delenv("HR_SNOWFLAKE_AIRFLOW_API_URL", raising=False)

    response = TestClient(api.app).post(
        f"/api/batches/{batch_id}/run",
        headers={"Origin": "http://127.0.0.1:5173"},
    )

    assert response.status_code == 202
    assert response.json()["orchestrator"] == "fastapi-background-task"
    assert len(enqueued) == 1


def test_queued_batch_cannot_be_submitted_to_airflow_twice(monkeypatch, tmp_path):
    batch_id = "123e4567-e89b-12d3-a456-426614174000"
    (tmp_path / f"{batch_id}.csv").write_text("employee_id\nsynthetic-1\n", encoding="utf-8")
    side_effects = []

    monkeypatch.setattr(api, "UPLOAD_ROOT", tmp_path)
    monkeypatch.setattr(api, "_assert_batch_owner", lambda *_args: None)
    monkeypatch.setattr(
        api,
        "_get_batch",
        lambda _batch_id: {
            "status": "QUEUED",
            "file_format": "csv",
            "source_file": "synthetic.csv",
        },
    )
    monkeypatch.setattr(api.ai_auth, "resolve_session", lambda _token: {
        "user_id": "synthetic-user",
        "email": "synthetic@example.test",
    })
    monkeypatch.setattr(api, "connect", lambda: side_effects.append("database"))
    monkeypatch.setattr(api, "trigger_dag_run", lambda **_kwargs: side_effects.append("airflow"))
    monkeypatch.setenv("HR_SNOWFLAKE_AIRFLOW_REQUIRED", "true")
    monkeypatch.setenv("HR_SNOWFLAKE_AIRFLOW_API_URL", "http://127.0.0.1:8083")

    response = TestClient(api.app).post(
        f"/api/batches/{batch_id}/run",
        headers={"Origin": "http://127.0.0.1:5173"},
    )

    assert response.status_code == 409
    assert "already queued" in response.json()["detail"].lower()
    assert side_effects == []


def test_process_batch_rejects_already_succeeded_batch_without_mutation(monkeypatch, tmp_path):
    import pytest
    from snowflake_hr_app.processing import pipeline

    batch_id = "223e4567-e89b-12d3-a456-426614174000"
    csv_path = tmp_path / f"{batch_id}.csv"
    csv_path.write_text("employee_id,department\nE1,Sales\n", encoding="utf-8")

    executed_sql = []

    class FakeCursor:
        def __init__(self):
            self._result = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            executed_sql.append((sql.strip(), params))
            if "SELECT STATUS FROM WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH" in sql:
                self._result = ("SUCCEEDED",)

        def fetchone(self):
            return self._result

    class FakeConnection:
        def __init__(self):
            self.closed = False
            self.commits = 0

        def cursor(self):
            return FakeCursor()

        def commit(self):
            self.commits += 1

        def close(self):
            self.closed = True

    fake_conn = FakeConnection()
    monkeypatch.setattr(pipeline, "UPLOAD_ROOT", tmp_path.resolve())
    monkeypatch.setattr(pipeline, "ensure_objects", lambda _conn: None)
    monkeypatch.setattr(pipeline, "connect", lambda: fake_conn)

    with pytest.raises(pipeline.BatchAlreadySucceededError, match="new batch ID is required"):
        pipeline.process_batch(batch_id, str(csv_path), "hr.csv", "csv")

    assert fake_conn.closed is True
    assert fake_conn.commits == 0
    assert len(executed_sql) == 1
    assert "SELECT STATUS FROM WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH" in executed_sql[0][0]


def _load_dag_module(monkeypatch):
    import importlib
    import types

    if "airflow" not in sys.modules:
        class FakeDAG:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        fake_airflow = types.ModuleType("airflow")
        fake_airflow.DAG = FakeDAG
        fake_providers = types.ModuleType("airflow.providers")
        fake_standard = types.ModuleType("airflow.providers.standard")
        fake_operators = types.ModuleType("airflow.providers.standard.operators")
        fake_python = types.ModuleType("airflow.providers.standard.operators.python")
        fake_python.PythonOperator = lambda *args, **kwargs: None
        monkeypatch.setitem(sys.modules, "airflow", fake_airflow)
        monkeypatch.setitem(sys.modules, "airflow.providers", fake_providers)
        monkeypatch.setitem(sys.modules, "airflow.providers.standard", fake_standard)
        monkeypatch.setitem(sys.modules, "airflow.providers.standard.operators", fake_operators)
        monkeypatch.setitem(sys.modules, "airflow.providers.standard.operators.python", fake_python)

    return importlib.import_module("dags.workforce_hr_snowflake_upload_dag")


def test_dag_validates_fields_format_and_upload_root(monkeypatch, tmp_path):
    import types
    import pytest

    dag_mod = _load_dag_module(monkeypatch)
    from processing import pipeline as dag_pipeline
    monkeypatch.setattr(dag_pipeline, "UPLOAD_ROOT", tmp_path.resolve())

    with pytest.raises(ValueError, match="missing required fields"):
        dag_mod.run_snowflake_upload(types.SimpleNamespace(conf={"batch_id": "b1"}))

    with pytest.raises(ValueError, match="Unsupported file_format"):
        dag_mod.run_snowflake_upload(types.SimpleNamespace(conf={
            "batch_id": "b1",
            "file_path": str(tmp_path / "b1.txt"),
            "source_file": "b1.txt",
            "file_format": "txt",
        }))

    with pytest.raises(ValueError, match="outside the configured upload root"):
        dag_mod.run_snowflake_upload(types.SimpleNamespace(conf={
            "batch_id": "b1",
            "file_path": "/opt/airflow/data/hr_dataset.csv",
            "source_file": "hr_dataset.csv",
            "file_format": "csv",
        }))

    valid_file = tmp_path / "b1.csv"
    valid_file.write_text("employee_id\nE1\n", encoding="utf-8")
    called = []
    monkeypatch.setattr(dag_pipeline, "process_batch", lambda *args: called.append(args) or {"status": "SUCCEEDED"})
    res = dag_mod.run_snowflake_upload(types.SimpleNamespace(conf={
        "batch_id": "b1",
        "file_path": str(valid_file),
        "source_file": "b1.csv",
        "file_format": "CSV",
    }))
    assert res == {"status": "SUCCEEDED"}
    assert called == [("b1", str(valid_file.resolve()), "b1.csv", "csv")]


def test_connection_resolves_repo_config_without_repo_cwd(monkeypatch, tmp_path):
    import importlib
    from snowflake_hr_app.processing import connection

    repo_root = str(Path(__file__).resolve().parents[2])
    filtered_path = [p for p in sys.path if p not in {"", ".", repo_root}]
    monkeypatch.setattr(sys, "path", filtered_path)
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("config", None)
    sys.modules.pop("config.snowflake_config", None)

    reloaded = importlib.reload(connection)
    assert repo_root in sys.path
    assert reloaded.database_name() == "WORKFORCE_HR_DW"


def test_airflow_runtime_requires_snowflake_app_token_without_browser_oauth(monkeypatch):
    import pytest
    from snowflake_hr_app.processing import connection
    import config.snowflake_config as sf_cfg

    monkeypatch.delenv("SNOWFLAKE_APP_TOKEN", raising=False)
    monkeypatch.setenv("AIRFLOW_CTX_DAG_ID", "workforce_hr_snowflake_upload_dag")
    monkeypatch.setattr(
        sf_cfg,
        "get_snowflake_connection",
        lambda: pytest.fail("browser OAuth must not be called in headless Airflow runtime"),
    )

    with pytest.raises(ValueError, match="SNOWFLAKE_APP_TOKEN"):
        connection.connect()


def test_headless_snowflake_app_token_uses_programmatic_access_token(monkeypatch):
    from snowflake_hr_app.processing import connection
    import config.snowflake_config as sf_cfg

    captured = {}
    monkeypatch.setenv("SNOWFLAKE_APP_TOKEN", "synthetic-pat-value")
    monkeypatch.delenv("SNOWFLAKE_APP_AUTHENTICATOR", raising=False)
    monkeypatch.setattr(sf_cfg, "validate_snowflake_config", lambda: None)
    monkeypatch.setattr(
        connection.snowflake.connector,
        "connect",
        lambda **kwargs: captured.update(kwargs) or "connected",
    )

    result = connection.connect()
    assert result == "connected"
    assert captured["authenticator"] == "PROGRAMMATIC_ACCESS_TOKEN"
    assert captured["token"] == "synthetic-pat-value"


def test_host_runtime_without_token_preserves_oauth_connection(monkeypatch):
    from snowflake_hr_app.processing import connection
    import config.snowflake_config as sf_cfg

    monkeypatch.delenv("SNOWFLAKE_APP_TOKEN", raising=False)
    monkeypatch.delenv("AIRFLOW_CTX_DAG_ID", raising=False)
    monkeypatch.delenv("AIRFLOW__CORE__EXECUTOR", raising=False)
    monkeypatch.setattr(sf_cfg, "get_snowflake_connection", lambda: "oauth-conn")

    assert connection.connect() == "oauth-conn"
