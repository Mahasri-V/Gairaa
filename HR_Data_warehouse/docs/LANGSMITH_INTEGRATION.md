# LangSmith tracing and AI Analyst evaluation

## What it does

LangSmith is an optional hosted observability destination for the existing LangGraph Analyst. It is separate from PostgreSQL chat history and the application's PostgreSQL evaluation history. Ollama/Qwen, FastAPI, Snowflake, and the existing graph remain the analysis stack.

```mermaid
flowchart LR
  UI[React Analyst] --> API[Authenticated FastAPI chat job]
  API --> PG[(PostgreSQL: conversations and evaluation history)]
  API --> AG[AnalystAgent]
  AG --> LG[Existing LangGraph]
  LG --> Q[Local Ollama Qwen]
  LG --> SF[(Selected batch in Snowflake)]
  AG -->|allowlisted stage names, status and timings only| LS[LangSmith APAC]
  API --> EV[Evaluation API]
  EV --> AG
  EV --> PG
  EV -->|synthetic fixtures only, explicit action| LS
```

## Trace privacy design

The graph contains user questions, schema profiles, query plans, SQL evidence, and potentially personal HR data. Therefore this integration does not use automatic LangChain/LangGraph callback tracing for the actual graph invocation. `AnalystAgent` enters a tracing-disabled context and, when configured, manually emits a root record plus one child record for each completed graph node. The records are built from a strict allowlist; graph state and node return values are never passed to the LangSmith client.

Fields sent to LangSmith:

- Root inputs: constant application and workflow labels only.
- Child inputs: constant workflow label and allowlisted node name.
- Outputs: execution status and elapsed milliseconds.
- Metadata: application/workflow names, application version, Qwen model name, allowlisted question category, execution status, and a truncated SHA-256 request correlation ID.
- Root trace ID, UTC start/completion timestamps, response duration, and a safe error category are also retained in the local response/evaluation metadata.

Fields deliberately excluded: question text, conversation IDs, batch IDs, message history, graph state, schema/value profiles, SQL and parameters, Snowflake results, employee data, response text, raw exception text, credentials, cookies, and passwords. Raw exception details remain local under the existing backend logging policy. LangSmith client failures are reduced to an exception class in local logs and do not fail an AI request.

The app enables this manual tracing only when all of the following are configured: `LANGSMITH_TRACING=true`, an API key, an HTTPS endpoint, and all three `LANGSMITH_HIDE_*` privacy flags set to `true`. These flags are an additional fail-closed gate; trace payloads remain allowlisted even when they are enabled. Tracing remains off when configuration is missing or invalid. For an agent-based workspace, runs use the SDK's `agent_address` with `LANGSMITH_AGENT_ID` and `LANGSMITH_AGENT_ENVIRONMENT`; a project name is not sent alongside an agent address.

This design was tested with mocked LangSmith clients to assert that synthetic employee names, email addresses, questions, batch/conversation IDs, salary-like values, and raw answers do not occur in trace payloads. A live hosted trace has not been verified until one is visible in the account.

## Install and configure

Install the LangGraph dependencies in the backend Python environment:

```powershell
Set-Location 'C:\Users\HP\OneDrive\Desktop\Gairaa\HR_Data_warehouse'
python -m pip install -r langgraph_ai\requirements.txt
```

The installed Python environment includes LangSmith 0.16.12. Agent addressing requires LangSmith Python SDK 0.14.9 or later; `langgraph_ai/requirements.txt` declares `langsmith>=0.14.9,<1`.

The safe placeholders are in `snowflake_hr_app/.env.example`. Add the values to the existing ignored backend environment file without replacing its Snowflake or PostgreSQL settings:

```dotenv
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_ENDPOINT=https://apac.api.smith.langchain.com
LANGSMITH_AGENT_ID=gairaa-hr-ai-agent
LANGSMITH_AGENT_ENVIRONMENT=local
LANGSMITH_HIDE_INPUTS=true
LANGSMITH_HIDE_OUTPUTS=true
LANGSMITH_HIDE_METADATA=true
```

This workspace is agent-based. Do not set `LANGSMITH_PROJECT`, `LANGCHAIN_PROJECT`, or `LANGCHAIN_SESSION` in the same runtime; those destinations conflict with agent addressing. The display name is **HR AI Analyst** and the stable agent ID is `gairaa-hr-ai-agent`.

Obtain an API key in the APAC LangSmith workspace settings. Store it only in the ignored backend environment or a secret manager. Never put it in React/Vite variables or source control. The documented APAC LangSmith API endpoint is `https://apac.api.smith.langchain.com`; the corresponding UI is `https://apac.smith.langchain.com`. Confirm the region in the account URL before enabling it.

`LANGSMITH_TRACING` defaults to disabled. To enable the manually filtered traces, set it to `true` after adding the regional key and keeping all privacy flags enabled. To disable tracing, set it to `false` and restart FastAPI. No Snowflake, PostgreSQL, Ollama, or AI provider credentials are changed by this integration.

## Start the app and generate a trace

Use the project's existing service startup commands. For the backend, from the project root:

```powershell
python -m uvicorn backend.main:app --app-dir snowflake_hr_app --host 127.0.0.1 --port 8000
```

Run the existing Vite script from `snowflake_hr_app/frontend`. Log in, open a batch you own, then submit an aggregate question in AI Data Analyst. A trace should appear under **HR AI Analyst → local** in the APAC LangSmith UI. Verify the run and each named graph stage. Inputs and outputs should contain only the fixed labels/timing fields described above. If the APAC key is absent or unauthorized for the workspace, tracing remains disabled while local analysis continues.

The response's `trace_id` is populated only when the root trace was accepted by the local LangSmith client queue. Hosted ingestion/network delivery still needs to be confirmed in the LangSmith dashboard.

## Evaluation data and scoring

The app offers two separate evaluation paths:

1. **LangSmith synthetic dataset:** the “Create/reuse synthetic LangSmith dataset” action creates a single versioned dataset with nine aggregate examples generated from an explicitly synthetic in-code fixture. It contains synthetic worker keys only and no uploaded records. Repeated actions reuse the named dataset rather than adding duplicates. The examples exercise counts, averages, groupings, attendance, satisfaction, missing values, trends, active status, and synthetic ranking. This dataset creation is an external LangSmith operation and requires tracing configuration to be enabled.
2. **PostgreSQL evaluation sessions:** the AI Evaluation page submits aggregate questions against the selected owned batch. Expected answers are optional. Without one, a successful run is `NOT_EVALUATED`; execution success is not counted as answer correctness. Expected values can be JSON or text and should be independently checked using read-only Snowflake SQL. `source_verified` is recorded as the caller's provenance assertion; this API does not independently validate that reference query. Numeric values use 1% relative tolerance; exact structured/text values use deterministic canonical comparison; partial object matches receive 5/10, exact passes receive 10/10, and failures receive 0/10. Each case has a 10-point maximum.

The PostgreSQL migration `003_ai_evaluation_history.sql` adds `ai_test_sessions` and `ai_test_results` with user ownership, foreign keys, status checks, and indexes. It is additive and uses `CREATE TABLE IF NOT EXISTS`; the normal persistence initializer applies SQL migrations. Existing tables and rows are not dropped or reset. Live migration/application status depends on the configured PostgreSQL service and was not confirmed during the code-only test run.

Evaluation APIs require authentication and scope every read/write to the current user. A session records its batch. Person-level questions are rejected by evaluation history; if a response unexpectedly contains person identity fields, its response payload is omitted from the stored evaluation result. The standard Analyst UI remains available for authorized employee-level questions.

## Tests and verification

Automated tests mock LangSmith and PostgreSQL. They cover fail-closed config, trace payload allowlisting, disabled tracing behavior, LangGraph stage names, deterministic scoring, synthetic dataset idempotence, personal-data rejection, evaluation ownership, repository SQL scoping, migration idempotence, and API worker result storage.

Automated tests do not prove that a live LangSmith trace is visible or that migration 003 has run against the real database. Those require the user's local service, an APAC key, and dashboard inspection.

## Troubleshooting

- **No trace appears:** check `LANGSMITH_TRACING=true`, that the backend process loaded the APAC key/endpoint, that all `LANGSMITH_HIDE_*` flags are `true`, and that outbound HTTPS to the APAC API endpoint is allowed. Do not print the key while checking environment configuration.
- **Tracing is disabled by configuration:** the app fails closed if the key, HTTPS endpoint, or privacy flags are missing. This does not disable the Analyst.
- **Evaluation history unavailable:** check the existing PostgreSQL connection and confirm migration 003 was applied by startup migration initialization. Do not reset the database.
- **Synthetic dataset button fails:** verify the regional LangSmith key, endpoint, workspace permissions, and local network. The API returns a generic error; inspect local logs without exposing credentials.
- **Accuracy says `NOT_EVALUATED`:** no expected answer was supplied, or the response contained person-level identity fields that the evaluation history intentionally omits.

## Implementation status

Implemented: opt-in safe metric tracing, LangSmith SDK dependency, APAC example configuration, synthetic-only LangSmith dataset creation, deterministic evaluation scoring, authenticated PostgreSQL evaluation history APIs/migration, and the AI Evaluation UI.

Automated tests can verify the above code paths with fakes. Manual setup still requires an APAC API key in the ignored backend environment, enabling the flags, restarting FastAPI, and confirming an actual trace in the account. Live LangSmith, PostgreSQL migration, Snowflake evaluation, and browser verification must be reported only after those checks run against the user's services.
