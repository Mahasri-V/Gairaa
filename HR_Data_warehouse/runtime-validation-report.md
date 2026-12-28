# Runtime Validation Report

**Generated:** 2026-12-24T10:05:38+05:30

**Target:** `Repository root`

## Summary

| Validation | Status | Exit code | Evidence |
|---|---|---:|---|
| Python tests | PASS | 0 | `python -m pytest -q`: 495 passed, 0 failed, no warnings |
| Python compilation | PASS | 0 | `python -m compileall -q langgraph_ai snowflake_hr_app/backend snowflake_hr_app/processing dags tests` |
| Frontend lint | PASS | 0 | `npm run lint` |
| Frontend production build | PASS | 0 | `npm run build`; Vite reports a 660.48 kB JavaScript chunk (gzip 183.68 kB), above its 500 kB advisory threshold |
| Browser workflows | PASS | 0 | 4 Playwright tests passed: login failure, login success, chat, and synthetic upload |
| CI workflow syntax | PASS | 0 | `.github/workflows/ci.yml` parsed as YAML |
| Application PostgreSQL | PASS | 0 | Read-only `SELECT 1` using local application configuration |
| Airflow metadata PostgreSQL | PASS | 0 | Read-only `SELECT 1` through the active Airflow connection |
| Airflow API health and DAG discovery | PASS | 0 | Health HTTP 200; local token HTTP 201; authenticated DAG list HTTP 200; upload DAG present |
| Shared uploads mount | PASS | 0 | Synthetic 107-byte CSV read by the Airflow scheduler; temporary file removed |

The browser tests run the Vite frontend on a dedicated strict port and intercept every API request with synthetic responses. They also fail on unexpected browser console or uncaught JavaScript errors. No real account or warehouse data was used.

## Runtime Boundaries

- The frontend test server started successfully under Playwright.
- The existing FastAPI health endpoint returned HTTP 200. The validation did not start or restart the backend service.
- The active Airflow project is `hr_data_warehouse`, configured by the repository-root `docker-compose.yml`; its API server, scheduler, DAG processor, and metadata PostgreSQL report healthy.
- Airflow uses `SimpleAuthManager`. A local authenticated DAG-list request confirmed `workforce_hr_snowflake_upload_dag` is registered. This used Airflow's local auth store, not credentials configured for the FastAPI backend.
- The local backend environment contains Airflow integration configuration. Backend authentication and service-account readiness have not been verified through a live submission. Required mode prevents silent fallback when Airflow integration is unavailable.
- The host upload directory is mounted at `/opt/airflow/snowflake_hr_app/storage/uploads` in the Airflow scheduler. A synthetic probe was read successfully and then removed; no DAG was triggered.
- Python tests use mocks/in-process test clients for service behaviors. Live Gemini generation, backend-to-Airflow submission, DAG task execution, Snowflake writes/reconciliation, and AI-to-Snowflake answer verification were not performed.
- The configured Snowflake database is the main warehouse; no isolated test database/schema was configured. No external Google or Snowflake credential was sent by this validation.

## Resolved Findings

- Gemini planner payload tests now enforce omission of batch identifiers and previous conversation context.
- Explicit Gemini configuration without `GEMINI_API_KEY` now has a regression test for fail-fast behavior.
- The Gemini client test verifies timeout and retry options on the lazily created SDK client.
- Frontend browser coverage now exercises authentication, chat, and upload/pipeline submission without contacting live services.
- Airflow orchestration tests now cover duplicate submission rejection for a batch already queued.
- The FastAPI startup initializer now uses a lifespan handler; the full Python suite passes without lifecycle deprecation warnings.

## Remaining Verification and Risks

1. **BLOCKED — Backend-to-Airflow DAG submission.** Configure a dedicated Airflow service account in the local backend environment; do not use the generated admin password as an application credential. Then perform a non-production submission test.
2. **BLOCKED — Full upload-to-Snowflake ETL and reconciliation.** Provision/authorize an isolated Snowflake database/schema and role, then run one synthetic batch there. The current warehouse target is not an isolated test destination.
3. **BLOCKED — Live Gemini generation and question/SQL/result accuracy.** No external Google request was sent during validation. Provider availability, API-key validity, and billing remain unverified.
4. **PASS — PostgreSQL connectivity.** Read-only checks succeeded against both the application database and Airflow metadata database.
5. **Low — Frontend bundle size advisory.** The production build succeeds, but the main JavaScript chunk exceeds Vite's 500 kB advisory threshold.

The local `.env` files are ignored and no `.env` paths are tracked by Git. Recent Airflow container logs were scanned without printing contents: no exact configured secret, bearer token, SSN-like value, or employee-identifier marker was found. LangSmith tracing is enabled in the local app configuration, with input, output, and metadata hiding enabled; no LangSmith request was made during this validation.

## Verdict

```yaml
environment:
  docker: AVAILABLE
  node: AVAILABLE
  playwright: AVAILABLE
  infra-tier: NOT RUN — live infrastructure testing was not safe without an isolated destination
  browser-tier: PRIMARY(Playwright)
startup: PASS — Vite test server passed; existing FastAPI `/health` returned 200; no server restarted
integration: BLOCKED — live PostgreSQL and Airflow read-only checks passed; no backend DAG submission or Snowflake ETL without backend credentials and an isolated destination
e2e: PASS — exit_code: 0, passed: 4, failed: 0, flows: auth/chat/upload, boundary: mocked API
overall: BLOCKED — live Gemini and full Airflow-to-Snowflake workflow remain unverified
```