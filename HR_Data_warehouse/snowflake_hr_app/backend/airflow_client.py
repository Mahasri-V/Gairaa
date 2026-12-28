"""Small Airflow 3 REST client for upload DAG submissions."""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

_MAX_RESPONSE_BYTES = 64 * 1024


class AirflowClientError(RuntimeError):
    def __init__(self, code, detail, status_code=None):
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.status_code = status_code


class _AirflowHTTPStatusError(Exception):
    def __init__(self, status_code):
        self.status_code = status_code


def _validate_base_url(base_url):
    try:
        parsed = urlsplit(base_url.strip())
        parsed.port
    except ValueError:
        raise AirflowClientError("configuration", "Airflow API URL is invalid.") from None
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise AirflowClientError("configuration", "Airflow API URL is invalid.")
    return base_url.strip().rstrip("/")


def _get_timeout(timeout):
    if timeout is None:
        timeout = os.getenv("HR_SNOWFLAKE_AIRFLOW_TIMEOUT_SECONDS", "15")
    try:
        timeout = float(timeout)
    except (TypeError, ValueError):
        raise AirflowClientError("configuration", "Airflow request timeout is invalid.") from None
    if timeout <= 0:
        raise AirflowClientError("configuration", "Airflow request timeout is invalid.")
    return timeout


def _request_json(request, timeout):
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read(_MAX_RESPONSE_BYTES + 1)
    except HTTPError as exc:
        raise _AirflowHTTPStatusError(exc.code) from None
    except (URLError, TimeoutError, OSError):
        raise AirflowClientError("unavailable", "Airflow API is unavailable.") from None

    if len(body) > _MAX_RESPONSE_BYTES:
        raise AirflowClientError("protocol", "Airflow returned an invalid response.")
    try:
        value = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise AirflowClientError("protocol", "Airflow returned an invalid response.") from None
    if not isinstance(value, dict):
        raise AirflowClientError("protocol", "Airflow returned an invalid response.")
    return value


def _translate_http_error(exc):
    if exc.status_code in {401, 403}:
        raise AirflowClientError(
            "authentication",
            "Airflow authentication or authorization failed.",
            status_code=exc.status_code,
        ) from None
    raise AirflowClientError(
        "http",
        f"Airflow API returned HTTP {exc.status_code}.",
        status_code=exc.status_code,
    ) from None


def _get_access_token(base_url, username, password, timeout):
    if not username or not password:
        raise AirflowClientError(
            "configuration",
            "Airflow API username and password are required.",
        )
    request = Request(
        f"{base_url}/auth/token",
        data=json.dumps({"username": username, "password": password}).encode("utf-8"),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        response = _request_json(request, timeout)
    except _AirflowHTTPStatusError as exc:
        _translate_http_error(exc)

    token = response.get("access_token")
    if not isinstance(token, str) or not token.strip():
        raise AirflowClientError("protocol", "Airflow returned an invalid authentication response.")
    return token


def trigger_dag_run(
    base_url,
    username,
    password,
    dag_id,
    dag_run_id,
    conf,
    timeout=None,
):
    """Obtain a fresh JWT and submit one Airflow 3 DAG run."""
    base_url = _validate_base_url(base_url)
    timeout = _get_timeout(timeout)
    if not isinstance(conf, dict):
        raise AirflowClientError("configuration", "Airflow DAG run configuration is invalid.")

    endpoint = (
        f"{base_url}/api/v2/dags/{quote(dag_id, safe='')}/dagRuns"
    )
    request_body = json.dumps(
    {
        "dag_run_id": dag_run_id,
        "logical_date": None,
        "conf": conf,
    },
    separators=(",", ":"),
).encode("utf-8")

    for attempt in range(2):
        token = _get_access_token(base_url, username, password, timeout)
        request = Request(
            endpoint,
            data=request_body,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            response = _request_json(request, timeout)
        except _AirflowHTTPStatusError as exc:
            if exc.status_code == 401 and attempt == 0:
                continue
            _translate_http_error(exc)

        response_run_id = response.get("dag_run_id")
        response_dag_id = response.get("dag_id")
        if (
            response_run_id != dag_run_id
            or (response_dag_id is not None and response_dag_id != dag_id)
        ):
            raise AirflowClientError("protocol", "Airflow returned an invalid DAG run response.")
        return {"dag_id": dag_id, "dag_run_id": dag_run_id}

    raise AirflowClientError("authentication", "Airflow authentication failed.")
