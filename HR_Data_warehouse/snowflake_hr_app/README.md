# Snowflake HR Data Warehouse application

This is an additive application for multi-format uploads and HR analytics. Its upload workflow uses Snowflake only. The original PostgreSQL ETL, configuration, data, and Airflow DAG remain unchanged.

## Verified Snowflake environment

Read-only inventory confirmed database `WORKFORCE_HR_DW` and schemas `BRONZE`, `SILVER`, `GOLD`, and `CONTROL`. Existing employee and attendance objects are documented in [the inventory report](docs/snowflake-inventory.md). The new workflow does not write to or alter those tables. It creates and uses new `APP_` tables in the existing schemas.

## Architecture

```text
React + Vite → FastAPI → Snowflake CONTROL / BRONZE
                          ↓
                    Snowflake SILVER → Snowflake GOLD
                          ↑                  ↓
              separate Airflow DAG      FastAPI analytics APIs → dashboard
```

The browser only calls FastAPI. FastAPI stores bounded upload files in `storage/uploads`, returns a preview, and registers a batch in Snowflake. On confirmation it either triggers `workforce_hr_snowflake_upload_dag` when `HR_SNOWFLAKE_AIRFLOW_API_URL` is configured, or runs a FastAPI background task for local development. Batch status and counts are stored in `CONTROL.APP_UPLOAD_BATCH`.

Bronze stores source values in a `VARIANT` column with batch, filename, format, row number, hash, and ingestion time. Silver standardizes field names and whitespace, infers simple scalar values, detects duplicate rows, validates recognized employee/attendance fields, and records rejected rows and column quality metrics. Gold stores additive employee, department, job, date dimensions and an HR fact table. Analytics are aggregated by Snowflake SQL over the Gold fact table; the frontend does not calculate final business metrics from uploads.

Unknown datasets retain raw values and get generic record counts. Employee, salary, department, job, gender, attrition, and attendance measures appear only where matching source fields exist.

## Limits and processing notes

- Default maximum file size is 200 MB per file (`HR_UPLOAD_MAX_MB`); up to 10 files can be validated in one request.
- CSV, Parquet, and JSON Lines/array parsing use batches of 1,000 records. JSON arrays use `ijson`. Excel is capped by the same upload limit but the workbook parser loads one workbook at a time in memory.
- Same-batch retries are idempotent by `(BATCH_ID, SOURCE_ROW_NUMBER)`. A deliberate re-upload receives a new batch ID and is retained as a separate upload.
- Gold facts preserve source rows; large result sets are queried with server-side aggregation and pagination.
- Schema-specific business validation is intentionally limited to detected employee/attendance datasets. Unknown columns are retained and normalized without domain-specific rules.

## Local setup

Use Python 3.12 and Node.js 20 or newer. The existing `workforce-hr-warehouse/config/snowflake_config.py` and its configured OAuth flow are reused without edits for local development. Start FastAPI from the repository root so the existing config can be found:

```powershell
python -m pip install -r snowflake_hr_app/requirements.txt
python -m uvicorn backend.main:app --app-dir snowflake_hr_app --host 127.0.0.1 --port 8000
```

The first Snowflake request may open a browser sign-in. Keep FastAPI running while the OAuth redirect completes. Check the API at `http://127.0.0.1:8000/api/health` and its OpenAPI page at `http://127.0.0.1:8000/docs`.

In a second terminal:

```powershell
Set-Location snowflake_hr_app/frontend
npm install
$env:VITE_API_URL = 'http://127.0.0.1:8000'
npm run dev
```

Open the Vite URL printed by npm. Select **File Upload**, add one or more supported files, review columns and preview rows, then start the pipeline.

## Snowflake permissions and service authentication

The local OAuth config currently selects the role in `SNOWFLAKE_ROLE` from the existing environment. The user/role needs usage on the warehouse and database, usage on the four existing schemas, and create-table/insert/select/update privileges for the new `APP_` tables. A least-privilege role is recommended; this application does not alter the existing role or configuration.

For headless FastAPI/Airflow workers, local browser OAuth is not appropriate. Provision a Snowflake programmatic access token for a restricted service user, then set `SNOWFLAKE_APP_TOKEN` and `SNOWFLAKE_APP_AUTHENTICATOR=PROGRAMMATIC_ACCESS_TOKEN` in the **process environment** or a new `snowflake_hr_app/.env` file (copy `.env.example`). The token stays on the server and is never returned by the API. Do not commit populated `.env` files.

## Airflow deployment

The new DAG is `../dags/workforce_hr_snowflake_upload_dag.py`. The Airflow scheduler and workers must both see that DAG and the same upload volume. Install `requirements-airflow.txt` into the existing worker image/environment; do not reinstall or replace Airflow. Set the Snowflake service token variables in the scheduler/worker environment. Set the API's `HR_SNOWFLAKE_AIRFLOW_API_URL` and, if needed, the Airflow API username/password in the new app environment. If the worker sees the shared upload directory at a different absolute path, set `HR_SNOWFLAKE_AIRFLOW_UPLOAD_ROOT` in the API environment to that worker path and `HR_SNOWFLAKE_UPLOAD_ROOT` in the worker environment to the same path. The API then triggers the separate DAG through Airflow REST API.

The repository's existing deployment does not include an Airflow service definition in the supplied compose file. If Airflow does not already mount the repository root/DAG folder and upload folder, those deployment mounts must be configured by the operator; no existing Docker file was changed.

## API

- `GET /api/health` — live Snowflake context
- `POST /api/uploads` — validate and preview 1–10 files
- `POST /api/batches/{batch_id}/run` — confirm and trigger processing
- `GET /api/batches` and `GET /api/batches/{batch_id}` — history and status
- `GET /api/quality` — Silver quality counts
- `GET /api/layers/{bronze|silver|gold}?limit=100&offset=0` — paginated layer preview
- `GET /api/analytics?department=...&employee=...&date_from=...&date_to=...` — server-side Gold metrics

## Verification

Run local parser/API-independent tests from the repository root:

```powershell
python -m pytest -q snowflake_hr_app/tests
python -m compileall -q snowflake_hr_app dags/workforce_hr_snowflake_upload_dag.py
Set-Location snowflake_hr_app/frontend
npm run lint
npm run build
```

Database-backed checks must run with a valid Snowflake session. The non-destructive health and inventory commands are in [the verification guide](docs/verification.md). For an end-to-end smoke run, upload the clearly synthetic `tests/fixtures/employee_smoke.csv` from the UI, start the pipeline, then verify its batch rows in `BRONZE.APP_UPLOAD_RECORD`, `SILVER.APP_CLEAN_RECORD`, and `GOLD.APP_FACT_HR_RECORD` before inspecting dashboard metrics. This fixture is test input only; it is not Snowflake output.
