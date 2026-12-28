import json
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import airflow_client


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _size=-1):
        return self.payload


def response(payload):
    return FakeResponse(json.dumps(payload).encode("utf-8"))


def http_error(request, status_code):
    return HTTPError(request.full_url, status_code, "unused", None, None)


def test_trigger_dag_run_gets_jwt_and_uses_airflow_v2(monkeypatch):
    calls = []
    responses = [
        response({"access_token": "private-token"}),
        response({
            "dag_id": "workforce_hr_snowflake_upload_dag",
            "dag_run_id": "upload__batch-1",
        }),
    ]

    def fake_urlopen(request, timeout):
        calls.append((request, timeout))
        return responses.pop(0)

    monkeypatch.setattr(airflow_client, "urlopen", fake_urlopen)
    result = airflow_client.trigger_dag_run(
        "http://127.0.0.1:8083/",
        "airflow-user",
        "private-password",
        "workforce_hr_snowflake_upload_dag",
        "upload__batch-1",
        {"batch_id": "batch-1"},
    )

    assert result == {
        "dag_id": "workforce_hr_snowflake_upload_dag",
        "dag_run_id": "upload__batch-1",
    }
    token_request, timeout = calls[0]
    assert token_request.full_url == "http://127.0.0.1:8083/auth/token"
    assert token_request.get_header("Content-type") == "application/json"
    assert json.loads(token_request.data) == {
        "username": "airflow-user",
        "password": "private-password",
    }
    dag_request, _ = calls[1]
    assert dag_request.full_url.endswith(
        "/api/v2/dags/workforce_hr_snowflake_upload_dag/dagRuns"
    )
    assert dag_request.get_header("Authorization") == "Bearer private-token"
    assert timeout == 15


def test_trigger_dag_run_refreshes_once_after_expired_jwt(monkeypatch):
    calls = []
    responses = [
        response({"access_token": "old-token"}),
        None,
        response({"access_token": "fresh-token"}),
        response({"dag_run_id": "run-2"}),
    ]

    def fake_urlopen(request, timeout):
        calls.append(request)
        result = responses.pop(0)
        if result is None:
            raise http_error(request, 401)
        return result

    monkeypatch.setattr(airflow_client, "urlopen", fake_urlopen)
    airflow_client.trigger_dag_run(
        "http://airflow:8080",
        "airflow-user",
        "private-password",
        "upload",
        "run-2",
        {},
    )

    dag_requests = [request for request in calls if "/api/v2/" in request.full_url]
    assert [request.get_header("Authorization") for request in dag_requests] == [
        "Bearer old-token",
        "Bearer fresh-token",
    ]


def test_missing_credentials_fail_without_request(monkeypatch):
    monkeypatch.setattr(
        airflow_client,
        "urlopen",
        lambda *_args, **_kwargs: pytest.fail("unexpected HTTP request"),
    )

    with pytest.raises(airflow_client.AirflowClientError, match="username and password"):
        airflow_client.trigger_dag_run(
            "http://airflow:8080",
            "",
            "",
            "upload",
            "run-1",
            {},
        )


def test_http_error_body_is_not_exposed(monkeypatch):
    def reject(request, timeout):
        raise http_error(request, 401)

    monkeypatch.setattr(airflow_client, "urlopen", reject)
    with pytest.raises(airflow_client.AirflowClientError) as error:
        airflow_client.trigger_dag_run(
            "http://airflow:8080",
            "airflow-user",
            "private-password",
            "upload",
            "run-1",
            {},
        )

    assert error.value.detail == "Airflow authentication or authorization failed."
    assert "private-password" not in str(error.value)


def test_server_error_status_is_reported_without_response_body(monkeypatch):
    def reject(request, timeout):
        raise http_error(request, 503)

    monkeypatch.setattr(airflow_client, "urlopen", reject)
    with pytest.raises(airflow_client.AirflowClientError) as error:
        airflow_client.trigger_dag_run(
            "http://airflow:8080",
            "airflow-user",
            "private-password",
            "upload",
            "run-1",
            {},
        )

    assert error.value.detail == "Airflow API returned HTTP 503."


@pytest.mark.parametrize(
    "body",
    [b"not-json", b"[]", b'{"missing":"token"}'],
)
def test_malformed_token_response_fails_without_dag_submission(monkeypatch, body):
    calls = []

    def fake_urlopen(request, timeout):
        calls.append(request)
        return FakeResponse(body)

    monkeypatch.setattr(airflow_client, "urlopen", fake_urlopen)
    with pytest.raises(airflow_client.AirflowClientError):
        airflow_client.trigger_dag_run(
            "http://airflow:8080",
            "airflow-user",
            "private-password",
            "upload",
            "run-1",
            {},
        )
    assert len(calls) == 1


def test_network_and_timeout_errors_are_reported_safely(monkeypatch):
    for failure in (
        URLError("internal detail that must not be surfaced"),
        TimeoutError("private timeout detail"),
    ):
        def raise_failure(_request, timeout, error=failure):
            raise error

        monkeypatch.setattr(airflow_client, "urlopen", raise_failure)
        with pytest.raises(airflow_client.AirflowClientError) as error:
            airflow_client.trigger_dag_run(
                "http://airflow:8080",
                "airflow-user",
                "private-password",
                "upload",
                "run-1",
                {},
            )

        assert error.value.detail == "Airflow API is unavailable."
        assert "internal detail" not in str(error.value)
        assert "private timeout detail" not in str(error.value)
