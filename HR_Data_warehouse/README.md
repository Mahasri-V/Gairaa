# HR Data Warehouse

An existing workforce data application for authenticated uploads, schema-aware HR analysis, and Snowflake Bronze/Silver/Gold processing.

## Architecture

```text
React + Vite
    -> FastAPI (authentication, upload validation, batch status, AI API)
        -> PostgreSQL (application accounts, sessions, conversations, batch ownership)
        -> LangGraph analyst -> Gemini for planning and wording
        -> Airflow 3 REST API for upload orchestration
            -> shared upload file -> Snowflake Bronze -> Silver -> Gold
```

The analyst discovers schema from the selected completed batch and runs read-only, batch-scoped Snowflake queries. Airflow owns the upload ETL execution. PostgreSQL stores application and conversation state; it is not the analytics warehouse.

## Active project layout

- `snowflake_hr_app/frontend`: React/Vite user interface.
- `snowflake_hr_app/backend`: FastAPI application and Airflow client.
- `snowflake_hr_app/processing`: multi-format ingestion, cleaning, and Snowflake pipeline.
- `snowflake_hr_app/sql`: application-owned Bronze, Silver, Gold, and control-table DDL.
- `langgraph_ai`: LangGraph analyst, Gemini configuration, query validation, and chat APIs.
- `dags`: Airflow upload and warehouse DAGs.
- `docker-compose.yml`: Airflow 3 services and the separate Airflow metadata PostgreSQL service.

## Configuration

1. Copy `snowflake_hr_app/.env.example` to `snowflake_hr_app/.env`.
2. Set `AI_PROVIDER` to `gemini` only when `GEMINI_API_KEY` and a supported `GEMINI_MODEL` are configured. The backend fails clearly if Gemini is selected without its key.
3. Configure `HR_SNOWFLAKE_AIRFLOW_API_URL` for the host backend (`http://127.0.0.1:8083` in the supplied deployment), plus the SimpleAuthManager username/password and the container-side shared upload root. Never put credentials in the frontend.
4. Configure Snowflake connection variables and Airflow's PostgreSQL settings in the existing local environment files used by `config/snowflake_config.py` and Compose. Do not commit populated `.env` files.
5. Keep the application PostgreSQL service/volume separate from Airflow metadata PostgreSQL. Do not run destructive Compose volume commands.

The example file contains variable names and safe placeholders only. `HR_SNOWFLAKE_AIRFLOW_UPLOAD_ROOT` must match the shared container mount used by the scheduler and DAG.

## Run locally

Start the existing Docker Compose services that are appropriate for the environment. The backend listens on port 8000 and the Airflow API is published on port 8083. Do not start a second backend instance if one is already running.

From `snowflake_hr_app/frontend`, install dependencies with `npm ci`, then run `npm run dev`. The frontend defaults to the FastAPI URL on port 8000; set `VITE_API_URL` when it is different.

The upload flow validates and stages CSV, XLSX, JSON, and Parquet files before requesting an Airflow DAG run. ETL writes are to the configured Snowflake application database; use a separately approved test destination for synthetic end-to-end runs.

## Validation

From the repository root:

```powershell
python -m pytest -q
python -m compileall -q langgraph_ai snowflake_hr_app/backend snowflake_hr_app/processing dags tests
```

From `snowflake_hr_app/frontend`:

```powershell
npx playwright install chromium
npm test
npm run lint
npm run build
```

The browser suite uses synthetic fixtures and mocks FastAPI responses; it does not contact the backend or write to a warehouse. The Python suite also uses mocked external services where a live warehouse is unsafe. Full Airflow-to-Snowflake writes require an isolated test database/schema and explicit authorization.
