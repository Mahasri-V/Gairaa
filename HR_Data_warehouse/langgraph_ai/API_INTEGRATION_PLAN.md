# API and UI integration plan

## Current implementation boundary

The LangGraph package and a standalone FastAPI router are complete inside this new folder, but the router is not included by the existing FastAPI application and the chatbot is not wired into React navigation. The task explicitly says not to modify existing files and to wait for permission if integration requires it. No existing project file has been changed.

## Proposed changes that require your permission

1. **`snowflake_hr_app/backend/main.py`**
   - Import and initialize one `AnalystAgent` instance.
   - Include the router from `langgraph_ai.api` in the existing FastAPI app.
   - The isolated router defines `POST /api/ai/chat`, `GET /api/ai/dataset-context/{batch_id}`, `GET /api/ai/suggested-questions/{batch_id}`, and `DELETE /api/ai/conversations/{conversation_id}` with Pydantic request/response schemas.
   - Keep passing the selected batch ID from the request; the router returns answer, analysis type, evidence, conversation ID, and structured error codes.
   - The router maps missing batch, pending/failed batch, invalid columns, and Snowflake availability errors to appropriate HTTP responses without returning credentials or connector internals.
   - Confirm the endpoint is protected by the same trusted access boundary as the upload endpoints. The existing API code inspected does not implement user authentication.

2. **`snowflake_hr_app/frontend/src/App.jsx`**
   - Add an “AI Data Analyst” navigation item and chat view without replacing current dashboard sections.
   - Pass the currently selected `selectedBatchId` to the chat API on every request.
   - Reset or replace the conversation ID when the selected batch changes; preserve the returned ID only for follow-up questions on that same batch.
   - Render the active file name and batch ID, welcome text, history, pending state, errors, suggested questions, clear-chat action, and small evidence tables from `supporting_data`.

3. **`snowflake_hr_app/frontend/src/styles.css`**
   - Add responsive chat panel, message, loading, suggestion, and evidence-table styling that follows the current dashboard palette and spacing.

## Dependency and setup steps after approval

No existing requirements file must be edited if the deployment installs `langgraph_ai/requirements.txt` alongside the existing backend dependencies. Set `AI_PROVIDER`, `AI_MODEL`, and `OPENAI_API_KEY` only in the backend environment if model-generated wording is wanted. The OpenAI key is optional for deterministic evidence-backed answers and must never be added to Vite variables.

## Batch context behavior

The backend should derive file name, format, state, schema, and counts from Snowflake using the selected batch ID. It must not trust a file name, column list, dataset type, or SQL supplied by the browser or LLM. A non-successful batch should return a clear “pipeline not complete” message. A missing batch should ask the user to upload or select a batch.

The graph's conversation registry issues opaque, process-local conversation IDs and creates a new thread on batch switches. Once user authentication exists, bind the conversation ID to the authenticated principal as well. Do not use a client-provided ID directly as a LangGraph `thread_id`.

## Permission checkpoint

The three existing files listed above need edits for the chatbot to appear in the dashboard and be reachable over HTTP. They remain untouched until you explicitly authorize those changes.
