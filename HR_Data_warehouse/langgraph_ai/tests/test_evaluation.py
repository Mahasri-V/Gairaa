from langgraph_ai.evaluation import (
    compare_answer, ensure_langsmith_synthetic_dataset, safe_actual_result,
    synthetic_evaluation_examples, validate_aggregate_question,
)


def test_scoring_separates_execution_from_accuracy_and_uses_numeric_tolerance():
    assert compare_answer(None, {"answer": "4"})[0] == "NOT_EVALUATED"
    assert compare_answer(100, {"supporting_data": {"value": 100.5}})[:2] == ("PASS", 10.0)
    assert compare_answer({"A": 4}, {"supporting_data": {"A": 4, "B": 3}})[0] == "PARTIAL"
    assert compare_answer("expected", {"answer": "different"})[0] == "FAIL"


def test_record_level_data_is_omitted_from_evaluation_persistence():
    actual, omitted = safe_actual_result({
        "answer": "Employee Amy example@example.org",
        "analysis_type": "records",
        "supporting_data": {"rows": [{"employee_id": "SYN-001", "name": "Synthetic Example"}]},
    })
    assert omitted
    assert "example@example.org" not in repr(actual)
    assert "SYN-001" not in repr(actual)
    assert compare_answer({"name": "Synthetic Example"}, actual, omitted=omitted)[0] == "NOT_EVALUATED"
    camel_case, omitted = safe_actual_result({"answer": "detail", "analysis_type": "records",
                                               "supporting_data": {"rows": [{"EmployeeNumber": 2014}]}})
    assert omitted and "2014" not in repr(camel_case)


def test_personal_lookup_questions_are_rejected_from_evaluation_history():
    validate_aggregate_question("What is average salary by department?")
    try:
        validate_aggregate_question("Show employee details for employee ID 2014")
    except ValueError as exc:
        assert "aggregate questions only" in str(exc)
    else:
        raise AssertionError("Person-level question was not rejected")


def test_synthetic_langsmith_dataset_is_created_once_without_application_data(monkeypatch):
    for key, value in {
        "LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "test-only",
        "LANGSMITH_ENDPOINT": "https://apac.api.smith.langchain.com",
        "LANGSMITH_HIDE_INPUTS": "true", "LANGSMITH_HIDE_OUTPUTS": "true",
        "LANGSMITH_HIDE_METADATA": "true",
    }.items():
        monkeypatch.setenv(key, value)
    class Dataset:
        id = "synthetic-dataset-id"

    class Client:
        def __init__(self): self.created = 0; self.examples = []
        def list_datasets(self, **kwargs): return iter([] if not self.created else [Dataset()])
        def create_dataset(self, name, **kwargs): self.created += 1; self.name = name; return Dataset()
        def list_examples(self, **kwargs): return iter(self.examples)
        def create_examples(self, **kwargs): self.examples = kwargs["examples"]

    client = Client()
    examples = synthetic_evaluation_examples()
    assert len(examples) == 9
    assert all(item["metadata"]["source"] == "synthetic_fixture" for item in examples)
    first = ensure_langsmith_synthetic_dataset(client=client)
    second = ensure_langsmith_synthetic_dataset(client=client)
    assert first["created"] is True and first["example_count"] == 9
    assert second["created"] is False
    assert client.created == 1
    assert all(item["metadata"]["source"] == "synthetic_fixture" for item in client.examples)
