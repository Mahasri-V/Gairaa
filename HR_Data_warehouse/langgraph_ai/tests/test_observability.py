from langgraph_ai.observability import SafeGraphTrace, TraceSettings
from types import SimpleNamespace
from uuid import uuid4

from langgraph_ai import agent as agent_module


class FakeLangSmithClient:
    def __init__(self):
        self.created = []
        self.updated = []

    def create_run(self, **kwargs):
        self.created.append(kwargs)

    def update_run(self, run_id, **kwargs):
        self.updated.append((run_id, kwargs))


def enabled_env(**updates):
    values = {
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": "test-key-only",
        "LANGSMITH_ENDPOINT": "https://apac.api.smith.langchain.com",
        "LANGSMITH_AGENT_ID": "gairaa-hr-ai-agent",
        "LANGSMITH_AGENT_ENVIRONMENT": "local",
        "LANGSMITH_HIDE_INPUTS": "true",
        "LANGSMITH_HIDE_OUTPUTS": "true",
        "LANGSMITH_HIDE_METADATA": "true",
        "AI_PROVIDER": "groq",
        "GROQ_API_KEY": "test-groq-key",
        "GROQ_MODEL": "openai/gpt-oss-20b",
    }
    return {**values, **updates}


def test_tracing_fails_closed_without_key_endpoint_or_privacy_gate():
    assert not TraceSettings.from_env({"LANGSMITH_TRACING": "true"}).enabled
    assert not TraceSettings.from_env(enabled_env(LANGSMITH_ENDPOINT="")).enabled
    assert not TraceSettings.from_env(enabled_env(LANGSMITH_HIDE_OUTPUTS="false")).enabled
    assert not TraceSettings.from_env(enabled_env(LANGSMITH_HIDE_METADATA="false")).enabled
    assert not TraceSettings.from_env(enabled_env(LANGSMITH_ENDPOINT="http://untrusted.invalid")).enabled


def test_agent_address_is_supported_and_conflicting_destinations_fail_closed():
    settings = TraceSettings.from_env(enabled_env())
    assert settings.enabled
    assert settings.agent_id == "gairaa-hr-ai-agent"
    assert settings.agent_environment == "local"
    assert settings.project == ""
    assert not TraceSettings.from_env(enabled_env(LANGSMITH_AGENT_ENVIRONMENT="")).enabled
    assert not TraceSettings.from_env(enabled_env(LANGSMITH_PROJECT="legacy-project")).enabled
    assert not TraceSettings.from_env(enabled_env(LANGCHAIN_PROJECT="legacy-project")).enabled


def test_trace_payload_contains_only_allowlisted_workflow_metrics():
    client = FakeLangSmithClient()
    settings = TraceSettings.from_env(enabled_env())
    trace = SafeGraphTrace(settings, client=client)
    trace.stage_completed("dataset_context")
    metrics = trace.finish(status="success", question_category="group_by")

    assert metrics["trace_id"] == trace.trace_id
    assert metrics["execution_status"] == "SUCCESS"
    assert metrics["model_name"] == "openai/gpt-oss-20b"
    assert client.created[0]["name"] == "HR Data Analyst Request"
    assert client.created[0]["address"] == {
        "kind": "AGENT", "id": "gairaa-hr-ai-agent", "environment": "LOCAL"
    }
    assert "project_name" not in client.created[0]
    assert client.created[1]["address"] == client.created[0]["address"]
    assert "project_name" not in client.created[1]
    assert client.created[1]["name"] == "dataset_context"
    assert client.updated[-1][1]["outputs"]["execution_status"] == "SUCCESS"

    serialized = repr((client.created, client.updated, metrics))
    for forbidden in ("test-key-only", "employee@example.org", "MonthlyIncome=9000", "raw question"):
        assert forbidden not in serialized


def test_trace_errors_are_category_only_and_client_failures_do_not_raise():
    class BrokenClient(FakeLangSmithClient):
        def create_run(self, **kwargs):
            raise RuntimeError("private employee@example.org key=secret")

    trace = SafeGraphTrace(TraceSettings.from_env(enabled_env()), client=BrokenClient())
    metrics = trace.finish(status="failed", category="snowflake_error")
    assert metrics["trace_id"] is None
    assert metrics["execution_status"] == "FAILED"
    assert metrics["error_category"] == "analysis_error"


def test_enabled_trace_uses_streaming_graph_and_never_submits_graph_state(monkeypatch):
    client = FakeLangSmithClient()
    settings = TraceSettings.from_env(enabled_env())
    trace = SafeGraphTrace(settings, client=client)
    monkeypatch.setattr(agent_module.TraceSettings, "from_env", lambda: settings)
    monkeypatch.setattr(agent_module, "SafeGraphTrace", lambda _settings, **_kwargs: trace)

    class Registry:
        def purge(self): return []
        def resolve(self, conversation_id, batch_id): return (conversation_id or "thread", False)

    class Graph:
        def __init__(self): self.invoked = False
        def invoke(self, *_args, **_kwargs):
            self.invoked = True
            raise AssertionError("trace-enabled graph must use stage streaming")
        def stream(self, *_args, **_kwargs):
            yield {"dataset_context": {"dataset_context": {"employee@example.org": "private"}}}
            yield {"response": {"answer": "private answer", "intent": "group_by",
                                 "supporting_data": {"batch_id": batch_id, "salary": 98000}, "model_status": "planned"}}

    analyst = agent_module.AnalystAgent.__new__(agent_module.AnalystAgent)
    analyst.config = SimpleNamespace(model="openai/gpt-oss-20b")
    analyst.tools = object()
    analyst.registry = Registry()
    analyst.graph = Graph()
    analyst.checkpointer = object()
    batch_id = str(uuid4())
    response = analyst.ask(batch_id, "private question", "conversation-secret")

    assert response["answer"] == "private answer"
    assert response["trace_id"] == trace.trace_id
    assert response["execution_status"] == "SUCCESS"
    assert not analyst.graph.invoked
    assert [run["name"] for run in client.created] == [
        "HR Data Analyst Request", "schema_discovery", "answer_generation", "result_validation",
    ]
    serialized = repr((client.created, client.updated))
    for forbidden in ("employee@example.org", "private answer", "private question", "conversation-secret", batch_id, "98000"):
        assert forbidden not in serialized


def test_shared_client_reused_and_queue_saturation_fails_safe(monkeypatch):
    import queue
    from langgraph_ai import observability

    observability._SHARED_CLIENTS.clear()
    created_clients = []

    class StubClient:
        def __init__(self, **kwargs):
            created_clients.append(kwargs)

    monkeypatch.setattr("langsmith.Client", StubClient)
    c1 = observability._get_shared_client("key-a", "https://apac.api.smith.langchain.com")
    c2 = observability._get_shared_client("key-a", "https://apac.api.smith.langchain.com")
    c3 = observability._get_shared_client("key-b", "https://apac.api.smith.langchain.com")
    assert c1 is c2
    assert c1 is not c3
    assert len(created_clients) == 2

    full_queue = queue.Queue(maxsize=1)
    full_queue.put_nowait((lambda: None, None))
    monkeypatch.setattr(observability, "_ensure_trace_worker", lambda: full_queue)

    trace = SafeGraphTrace(TraceSettings.from_env(enabled_env()), client=FakeLangSmithClient())
    trace._async_dispatch = True
    trace.stage_completed("dataset_context")
    assert trace.enabled is False


def test_concurrent_traces_do_not_mix_trace_ids():
    import threading

    client = FakeLangSmithClient()
    settings = TraceSettings.from_env(enabled_env())
    results = []

    def run_one(idx: int):
        t = SafeGraphTrace(settings, client=client, request_id=f"req-{idx}")
        t.stage_completed("dataset_context")
        m = t.finish(status="success", question_category="summary")
        results.append((t.trace_id, m["trace_id"]))

    threads = [threading.Thread(target=run_one, args=(i,)) for i in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    trace_ids = [tid for tid, _ in results]
    assert len(set(trace_ids)) == 6
    assert all(tid == mid for tid, mid in results)
    root_ids = {str(item["id"]) for item in client.created if item["name"] == "HR Data Analyst Request"}
    assert root_ids == set(trace_ids)


def test_flush_tracing_waits_for_inflight_task_and_handles_timeout_and_failure(monkeypatch):
    import queue
    import threading
    from langgraph_ai import observability

    monkeypatch.setattr(observability, "_TRACE_QUEUE", None)
    monkeypatch.setattr(observability, "_TRACE_WORKER", None)
    q = observability._ensure_trace_worker()

    # 1 & 2. Waits while worker is actively processing the final item (queue already empty), then returns.
    started = threading.Event()
    release = threading.Event()
    completed = threading.Event()

    def slow_event():
        started.set()
        assert release.wait(timeout=2.0)
        completed.set()

    q.put((slow_event, None))
    assert started.wait(timeout=1.0)
    assert q.empty()

    flush_done = threading.Event()

    def run_flush():
        observability.flush_tracing(timeout=2.0)
        flush_done.set()

    flusher = threading.Thread(target=run_flush)
    flusher.start()
    assert not flush_done.wait(timeout=0.06)
    release.set()
    flusher.join(timeout=2.0)
    assert flush_done.is_set()
    assert completed.is_set()
    assert q.unfinished_tasks == 0

    # 3. Respects timeout when an event remains unfinished.
    hung_started = threading.Event()
    hung_release = threading.Event()

    def hung_event():
        hung_started.set()
        hung_release.wait(timeout=2.0)

    q.put((hung_event, None))
    assert hung_started.wait(timeout=1.0)
    observability.flush_tracing(timeout=0.05)
    assert q.unfinished_tasks > 0
    hung_release.set()
    observability.flush_tracing(timeout=1.0)
    assert q.unfinished_tasks == 0

    # 4. Failed event still calls task_done() in finally and does not leave unfinished_tasks elevated.
    errors = []

    def failing_event():
        raise RuntimeError("boom")

    q.put((failing_event, errors.append))
    observability.flush_tracing(timeout=1.0)
    assert errors == ["RuntimeError"]
    assert q.unfinished_tasks == 0
