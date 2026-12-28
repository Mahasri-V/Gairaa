from __future__ import annotations

import uuid
import re

import pytest
from langgraph_ai import persistence
from langgraph_ai.config import AnalystConfig

@pytest.fixture(autouse=True)
def no_live_postgres_in_unit_tests(monkeypatch):
    """Dataset query unit tests exercise Snowflake only, never local PostgreSQL."""
    monkeypatch.setattr(persistence, "load_mappings", lambda batch_id, schema: [])
    monkeypatch.setattr(persistence, "save_mappings", lambda batch_id, mappings, schema: None)

from langgraph_ai.snowflake_client import SnowflakeClient, validate_readonly_sql
from langgraph_ai.tools import (
    ColumnUnavailable, DatasetNotFound, PipelineNotComplete, SnowflakeAnalystTools, UnsupportedAnalysis,
    validate_batch_id,
)


class RecordingClient:
    def __init__(self, batch_status="SUCCEEDED"):
        self.batch_status = batch_status
        self.calls = []

    def fetch_all(self, sql, params=()):
        self.calls.append((sql, params))
        if "AS SOURCE_ROWS" in sql:
            return [(3, 2, 1, 0, 2)]
        if "CONTROL.APP_UPLOAD_BATCH" in sql:
            return [(params[0], "hr.csv", "CSV", "employee", self.batch_status, 3, 3, 2, 1, 0, 2)]
        if "TYPEOF(F.VALUE)" in sql:
            return [("department", "VARCHAR", 3), ("employee_id", "VARCHAR", 3)]
        if "COUNT(DISTINCT F.KEY::STRING)" in sql:
            return [(2,)]
        if "APP_QUALITY_METRIC" in sql and "MISSING_VALUES" in params:
            return [("department", 7)]
        if "APP_QUALITY_METRIC" in sql and "STANDARDIZED_VALUES" in params:
            return [(1,)]
        if "APP_QUALITY_METRIC" in sql and "INVALID_VALUES" in params:
            return [("invalid_date:hire_date", 2), ("invalid_salary", 1)]
        if "AS DEPARTMENT" in sql or "AS STATUS" in sql:
            return []
        if "COUNT(DISTINCT COALESCE(CLEAN_DATA" in sql:
            return [(2,)]
        if "COUNT(DISTINCT C.SOURCE_ROW_NUMBER)" in sql:
            return [(1,)]
        if "APP_CLEAN_RECORD" in sql and "GROUP BY ROW_STATUS" in sql:
            return [("DUPLICATE", 0), ("REJECTED", 1), ("VALID", 2)]
        return []


class NumericRecordingClient(RecordingClient):
    def fetch_all(self, sql, params=()):
        self.calls.append((sql, params))
        if "CONTROL.APP_UPLOAD_BATCH" in sql:
            return [(params[0], "hr.csv", "CSV", "employee", self.batch_status, 3, 3, 2, 1, 0, 2)]
        if "TYPEOF(F.VALUE)" in sql:
            return [("salary", "INTEGER", 3), ("bonus", "DOUBLE", 3), ("hire_date", "VARCHAR", 3)]
        if "COUNT(DISTINCT F.KEY::STRING)" in sql:
            return [(3,)]
        return []


class FakeCursor:
    def __init__(self):
        self.args = None
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def execute(self, sql, params, timeout=None): self.args = (sql, params, timeout)
    def fetchall(self): return [(1,)]


class FakeConnection:
    def __init__(self): self.item = FakeCursor(); self.closed = False
    def cursor(self): return self.item
    def close(self): self.closed = True


def test_batch_id_is_canonicalized_and_rejects_bad_values():
    value = str(uuid.uuid4()).upper()
    assert validate_batch_id(value) == value.lower()
    with pytest.raises(DatasetNotFound):
        validate_batch_id("not-a-uuid")


def test_readonly_query_guard_only_accepts_allowlisted_selects():
    validate_readonly_sql(
        "SELECT COUNT(*) FROM WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD WHERE BATCH_ID = %s"
    )
    for sql in (
        "DELETE FROM WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD WHERE BATCH_ID = %s",
        "SELECT * FROM OTHER_DB.PUBLIC.USERS WHERE BATCH_ID = %s",
        "SELECT 1; DROP TABLE WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD",
        "WITH SOURCE AS (SELECT * FROM WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD) DELETE FROM SOURCE",
    ):
        with pytest.raises(ValueError):
            validate_readonly_sql(sql)


def test_readonly_query_guard_accepts_single_select_with_allowlisted_ctes():
    validate_readonly_sql("""
        WITH SOURCE AS (
          SELECT BATCH_ID FROM WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD WHERE BATCH_ID = %s
        ), COUNTS AS (
          SELECT COUNT(*) AS ROW_COUNT FROM SOURCE
        )
        SELECT ROW_COUNT FROM COUNTS
    """)


def test_client_applies_batch_filter_timeout_and_closes_connection():
    connection = FakeConnection()
    client = SnowflakeClient(connection_factory=lambda: connection)
    batch_id = str(uuid.uuid4())
    result = client.fetch_all(
        "SELECT COUNT(*) FROM WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD WHERE BATCH_ID = %s",
        (batch_id,),
    )
    assert result == [(1,)]
    assert connection.item.args[1] == (batch_id,)
    assert connection.item.args[2] == 20
    assert connection.closed
    with pytest.raises(ValueError):
        client.fetch_all("SELECT COUNT(*) FROM WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD", ())


def test_request_session_reuses_connection_and_closes_on_failure():
    connection = FakeConnection()
    calls = []

    def connect_once():
        calls.append(True)
        return connection

    client = SnowflakeClient(connection_factory=connect_once)
    sql = "SELECT COUNT(*) FROM WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD WHERE BATCH_ID = %s"
    with pytest.raises(RuntimeError):
        with client.request_session():
            assert client.fetch_all(sql, (str(uuid.uuid4()),)) == [(1,)]
            assert client.fetch_all(sql, (str(uuid.uuid4()),)) == [(1,)]
            assert not connection.closed
            raise RuntimeError("analysis failed")
    assert len(calls) == 1
    assert connection.closed


def test_every_tool_query_binds_the_selected_batch():
    batch_id = str(uuid.uuid4())
    client = RecordingClient()
    tools = SnowflakeAnalystTools(client=client)
    result = tools.get_missing_values_by_column(batch_id)
    assert [(item["column"], item["count"]) for item in result["by_column"]] == [("department", 7)]
    sql, params = client.calls[-1]
    assert re.search(r"\bBATCH_ID\s*=\s*%s\b", sql, re.I)
    assert batch_id in params


def test_dataset_context_uses_persisted_batch_and_schema():
    batch_id = str(uuid.uuid4())
    client = RecordingClient()
    context = SnowflakeAnalystTools(client=client).get_dataset_context(batch_id)
    assert context["batch_id"] == batch_id
    assert context["file_name"] == "hr.csv"
    assert context["column_count"] == 2
    assert {col["name"] for col in context["columns"]} == {"department", "employee_id"}


def test_total_rows_queries_bronze_and_silver_with_selected_batch_and_returns_chart_free_evidence():
    class SourceRowsClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "AS SOURCE_ROWS" in sql:
                return [(100, 85, 12, 3, 96)]
            return super().fetch_all(sql, params)

    batch_id = str(uuid.uuid4())
    client = SourceRowsClient()
    result = SnowflakeAnalystTools(client=client).get_total_rows(batch_id)
    sql, params = next((sql, params) for sql, params in client.calls if "AS SOURCE_ROWS" in sql)
    validate_readonly_sql(sql)
    assert "BRONZE.APP_UPLOAD_RECORD" in sql
    assert "SILVER.APP_CLEAN_RECORD" in sql
    assert len(re.findall(r"BATCH_ID\s*=\s*%s", sql, re.I)) == 2
    assert params.count(batch_id) == 2
    assert result["total_rows"] == 100
    assert result["valid_rows"] == 85
    assert result["rejected_rows"] == 12
    assert result["duplicate_rows"] == 3
    assert result["distinct_employee_ids"] == 96
    assert result["batch_id"] == batch_id


def test_total_rows_does_not_convert_snowflake_errors_to_zero():
    class FailingSourceRows(RecordingClient):
        def fetch_all(self, sql, params=()):
            if "AS SOURCE_ROWS" in sql:
                raise RuntimeError("warehouse query failed")
            return super().fetch_all(sql, params)

    with pytest.raises(RuntimeError, match="warehouse query failed"):
        SnowflakeAnalystTools(client=FailingSourceRows()).get_total_rows(str(uuid.uuid4()))


def test_dataset_summary_evidence_carries_selected_batch_at_top_level():
    batch_id = str(uuid.uuid4())
    result = SnowflakeAnalystTools(client=RecordingClient()).get_dataset_summary(batch_id)
    assert result["batch_id"] == batch_id
    assert result["dataset"]["batch_id"] == batch_id
    assert result["quality"]["batch_id"] == batch_id


def test_context_refuses_a_batch_that_has_not_succeeded():
    client = RecordingClient(batch_status="SILVER_RUNNING")
    with pytest.raises(PipelineNotComplete):
        SnowflakeAnalystTools(client=client).get_dataset_context(str(uuid.uuid4()))


def test_invalid_issue_report_does_not_claim_invalid_cell_count():
    batch_id = str(uuid.uuid4())
    result = SnowflakeAnalystTools(client=RecordingClient()).get_invalid_values_by_column(batch_id)
    assert [(item["reason"], item["column"], item["count"]) for item in result["by_column"]] == [
        ("invalid_date:hire_date", "hire_date", 2)
    ]
    assert result["unattributed_reasons"][0]["reason"] == "invalid_salary"
    assert "not a count of invalid cells" in result["note"]


def test_missing_department_query_is_bound_and_read_only():
    batch_id = str(uuid.uuid4())
    client = RecordingClient()
    result = SnowflakeAnalystTools(client=client).get_employees_missing_department(batch_id)
    assert result["employee_records"] == 1
    for sql, params in client.calls:
        validate_readonly_sql(sql)
        assert re.search(r"\bBATCH_ID\s*=\s*%s\b", sql, re.I)
        assert batch_id in params


def test_missing_metrics_without_quality_marker_are_reported_unavailable():
    class NoQualityMarker(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "STANDARDIZED_VALUES" in params:
                return [(0,)]
            return super().fetch_all(sql, params)

    with pytest.raises(UnsupportedAnalysis, match="metadata is not recorded"):
        SnowflakeAnalystTools(client=NoQualityMarker()).get_missing_values_by_column(str(uuid.uuid4()))


def test_employee_count_uses_discovered_identifier_and_separates_source_valid_duplicate_rows():
    class EmployeeRows(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "file.csv", "CSV", "employee", "SUCCEEDED", 100, 100, 85, 12, 4, 85)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("worker_ref", "VARCHAR", 100)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(1,)]
            if "COUNT(DISTINCT NULLIF(TRIM(GET(C.CLEAN_DATA" in sql:
                return [(96, 85, 85, 12, 4)]
            return []

    batch_id = str(uuid.uuid4())
    client = EmployeeRows()
    result = SnowflakeAnalystTools(client=client).get_employee_count(batch_id)
    assert result["employee_count"] == result["distinct_employee_ids"] == 96
    assert result["valid_distinct_employee_ids"] == 85
    assert result["total_source_rows"] == 100
    assert result["pipeline_duplicate_extra_rows"] == 4
    sql, params = next(call for call in client.calls if "COUNT(DISTINCT NULLIF(TRIM(GET(C.CLEAN_DATA" in call[0])
    assert sum("CONTROL.APP_UPLOAD_BATCH" in query for query, _ in client.calls) == 1
    assert not any("AS CATEGORY" in query for query, _ in client.calls)
    assert "worker_ref" in params
    assert batch_id in params
    validate_readonly_sql(sql)


def test_employee_count_refuses_to_guess_without_an_unambiguous_identifier():
    class NoIdentifier(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "file.csv", "CSV", "employee", "SUCCEEDED", 100, 100, 85, 12, 4, 85)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("age", "INTEGER", 3), ("office", "VARCHAR", 3)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(2,)]
            return super().fetch_all(sql, params)

    with pytest.raises(UnsupportedAnalysis, match="no single unambiguous"):
        SnowflakeAnalystTools(client=NoIdentifier()).get_employee_count(str(uuid.uuid4()))


def test_missing_quality_reports_percentages_optional_manager_and_bounded_row_evidence():
    class MissingRows(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "file.csv", "CSV", "employee", "SUCCEEDED", 100, 100, 85, 12, 4, 85)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("department", "VARCHAR", 100), ("manager_id", "VARCHAR", 100)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(2,)]
            if "SELECT COLUMN_NAME,SUM(METRIC_VALUE)" in sql:
                return [("department", 25), ("manager_id", 100)]
            if "SELECT COLUMN_NAME,SOURCE_ROW_NUMBER,IDENTIFIER,VALUE" in sql:
                return [("department", 8, "W-8", None)]
            return super().fetch_all(sql, params)

    batch_id = str(uuid.uuid4())
    client = MissingRows()
    result = SnowflakeAnalystTools(client=client).get_missing_values_by_column(batch_id)
    assert result["total"] == 25
    department = next(item for item in result["by_column"] if item["column"] == "department")
    manager = next(item for item in result["by_column"] if item["column"] == "manager_id")
    assert department["percent_of_source_rows"] == 25.0
    assert manager["optional"] is True
    assert result["optional_column_missing_by_column"][0]["column"] == "manager_id"
    assert result["chart_type"] == "bar"
    assert result["columns"] == ["column", "count", "percent_of_source_rows", "optional"]
    assert result["rows"] == [
        {"column": "manager_id", "count": 100, "percent_of_source_rows": 100.0, "optional": True},
        {"column": "department", "count": 25, "percent_of_source_rows": 25.0, "optional": False},
    ]
    assert department["sample_records"] == [
        {"source_row_number": 8, "identifier": "W-8", "value": None}
    ]
    sample_sql, params = next(call for call in client.calls if "SELECT COLUMN_NAME,SOURCE_ROW_NUMBER,IDENTIFIER,VALUE" in call[0])
    assert batch_id in params
    validate_readonly_sql(sample_sql)


def test_duplicate_report_separates_id_groups_extra_rows_and_exact_row_hash_duplicates():
    class DuplicateRows(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "TYPEOF(F.VALUE)" in sql:
                return [("staff_identifier", "VARCHAR", 100)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(1,)]
            if "ROW_STATUS = %s" in sql and "COUNT(*)" in sql:
                return [(4,)]
            if "SUM(G.ROW_COUNT-1)" in sql and "ROW_HASH" not in sql:
                return [(4, 8, 4)]
            if "SUM(G.ROW_COUNT-1)" in sql and "ROW_HASH" in sql:
                return [(1, 2, 1)]
            if "APP_UPLOAD_RECORD" in sql and "RAW_DATA" in sql:
                return [
                    (1, "E-1", None, "VALID", 2, 1, 2, 1, "hash", {"employee_id": "E-1", "name": "A", "salary": 10}),
                    (2, "E-1", ["duplicate_employee_id", "duplicate_record_in_batch"], "DUPLICATE",
                     2, 2, 2, 2, "hash", {"employee_id": "E-1", "name": "A", "salary": 10}),
                ]
            return super().fetch_all(sql, params)

    batch_id = str(uuid.uuid4())
    client = DuplicateRows()
    result = SnowflakeAnalystTools(client=client).get_duplicate_records(batch_id)
    assert result["duplicate_records"] == 4
    assert result["duplicate_identifier_groups"] == 4
    assert result["rows_in_duplicate_identifier_groups"] == 8
    assert result["duplicate_identifier_extra_occurrences"] == 4
    assert result["exact_duplicate_groups"] == 1
    assert result["rows_in_exact_duplicate_groups"] == 2
    assert result["exact_duplicate_extra_occurrences"] == 1
    assert result["duplicate_identifier_details"][0]["source_row_number"] == 1
    assert result["duplicate_identifier_details"][0]["role"] == "original"
    assert result["exact_duplicate_details"][1]["role"] == "exact duplicate"
    assert result["columns"][:3] == ["employee_id", "name", "salary"]
    assert result["rows"][0]["name"] == "A"
    assert result["rows"][1]["salary"] == 10
    assert result["rows"][1]["_source_row_number"] == 2
    assert result["rows"][1]["_duplicate_reasons"] == ["duplicate_employee_id", "duplicate_record_in_batch"]
    detail_sql, detail_params = next((sql, params) for sql, params in client.calls if "APP_UPLOAD_RECORD" in sql)
    validate_readonly_sql(detail_sql)
    assert "RAW_DATA" in detail_sql and "LIMIT" not in detail_sql.upper()
    assert batch_id in detail_params
    assert result["chart_type"] is None


def test_duplicate_count_queries_are_batch_scoped_and_read_only():
    batch_id = str(uuid.uuid4())
    client = RecordingClient()
    SnowflakeAnalystTools(client=client).get_duplicate_records(batch_id)
    for sql, params in client.calls:
        if "APP_CLEAN_RECORD" in sql:
            validate_readonly_sql(sql)
            assert "BATCH_ID = %s" in sql
            assert batch_id in params


def test_validation_issue_counts_exclude_pipeline_duplicate_reasons():
    class MixedReasons(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "APP_QUALITY_METRIC" in sql and "INVALID_VALUES" in params:
                return [("invalid_email", 3), ("duplicate_employee_id", 4),
                        ("duplicate_record_in_batch", 2)]
            if "COUNT(DISTINCT C.SOURCE_ROW_NUMBER)" in sql:
                return [(2,)]
            return super().fetch_all(sql, params)

    result = SnowflakeAnalystTools(client=MixedReasons()).get_invalid_values(str(uuid.uuid4()))
    assert result["validation_issue_count"] == 3
    assert result["rows_with_validation_issues"] == 2
    assert [item["reason"] for item in result["by_reason"]] == ["invalid_email"]
    assert result["invalid_cell_count"] is None


def test_invalid_record_report_returns_every_rejected_bronze_record_and_reason():
    class InvalidRecordRows(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "GROUP BY ROW_STATUS" in sql:
                return [("VALID", 86), ("REJECTED", 10), ("DUPLICATE", 4)]
            if "S.REJECT_REASONS,B.RAW_DATA" in sql:
                return [(3, ["invalid_email"], {"employee_id": "E-3", "email": "bad"}),
                        (8, ["invalid_date:hire_date"], {"employee_id": "E-8", "hire_date": "bad"})]
            return super().fetch_all(sql, params)

    batch_id = str(uuid.uuid4())
    client = InvalidRecordRows()
    result = SnowflakeAnalystTools(client=client).get_invalid_record_counts(batch_id)
    assert result["batch_id"] == batch_id
    assert result["rows"] == [
        {"employee_id": "E-3", "email": "bad", "_source_row_number": 3, "_rejection_reasons": ["invalid_email"]},
        {"employee_id": "E-8", "hire_date": "bad", "_source_row_number": 8, "_rejection_reasons": ["invalid_date:hire_date"]},
    ]
    sql, params = next(call for call in client.calls if "S.REJECT_REASONS,B.RAW_DATA" in call[0])
    validate_readonly_sql(sql)
    assert "B.BATCH_ID = %s" in sql and "S.BATCH_ID = %s" in sql
    assert params.count(batch_id) == 2 and "LIMIT" not in sql.upper()


def test_attendance_summary_profiles_discovered_numeric_attendance_column():
    class AttendanceRows(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "TYPEOF(F.VALUE)" in sql:
                return [("attendance_days", "VARCHAR", 100), ("employee_id", "VARCHAR", 100)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(2,)]
            if "MEDIAN(TRY_TO_DOUBLE" in sql:
                return [(84, 20.90476, 21, 16, 26, 1756.0, 0, 0)]
            return super().fetch_all(sql, params)

    batch_id = str(uuid.uuid4())
    client = AttendanceRows()
    result = SnowflakeAnalystTools(client=client).get_attendance_summary(batch_id)
    assert result["column"] == "attendance_days"
    assert result["observations"] == 84 and result["average"] == 20.90476
    assert result["minimum"] == 16 and result["maximum"] == 26
    assert result["total_attendance_days"] == 1756.0
    sql, params = next(call for call in client.calls if "MEDIAN(TRY_TO_DOUBLE" in call[0])
    validate_readonly_sql(sql)
    assert params.count(batch_id) == 1 and "attendance_days" in params


def test_employee_status_and_record_lookup_are_schema_driven_and_batch_scoped():
    class EmployeeRows(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "TYPEOF(F.VALUE)" in sql:
                return [("employment_status", "VARCHAR", 3), ("worker_ref", "VARCHAR", 3)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(2,)]
            if "AS STATUS" in sql:
                return [("active", 2, 2), ("on leave", 1, 1)]
            if "B.RAW_DATA" in sql and "LEFT JOIN" in sql:
                return [(14, {"worker_ref": "2014", "employment_status": "Active"}, "VALID", None),
                        (15, {"worker_ref": "2014", "employment_status": "Active"}, "DUPLICATE", ["duplicate_employee_id"])]
            return super().fetch_all(sql, params)

    batch_id = str(uuid.uuid4())
    client = EmployeeRows()
    tools = SnowflakeAnalystTools(client=client)
    status = tools.get_employee_status_analysis(batch_id)
    assert status["status_column"] == "employment_status"
    assert status["active_employees"] == 2
    status_sql, status_params = next(call for call in client.calls if "AS STATUS" in call[0])
    validate_readonly_sql(status_sql)
    assert batch_id in status_params and "employment_status" in status_params
    lookup = tools.get_employee_records_by_id(batch_id, "2014")
    assert len(lookup["rows"]) == 2
    assert lookup["rows"][1]["_row_status"] == "DUPLICATE"
    lookup_sql, lookup_params = next(call for call in client.calls if "LEFT JOIN" in call[0])
    validate_readonly_sql(lookup_sql)
    assert lookup_params == (batch_id, "worker_ref", "2014")


def test_department_summary_resolves_non_ibm_schema_columns_and_batch_scopes_sql():
    class TeamRows(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "TYPEOF(F.VALUE)" in sql:
                return [("team_name", "VARCHAR", 5), ("person_ref", "VARCHAR", 5)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(2,)]
            if "GROUP_VALUE" in sql:
                return [("Research", 2, 40.0, 5), ("(Missing department)", 1, 20.0, 2)]
            return super().fetch_all(sql, params)

    batch_id = str(uuid.uuid4())
    client = TeamRows()
    result = SnowflakeAnalystTools(client=client).get_department_summary(batch_id)
    assert result["group_column"] == "team_name"
    assert result["identifier_column"] == "person_ref"
    assert result["departments"] == [{"department": "Research", "employees": 2,
                                      "percent_of_employees": 40.0, "records": 5}]
    assert result["missing_department_employees"] == 1
    assert result["missing_department_records"] == 2
    assert result["rows"][1]["department"] == "(Missing department)"
    assert result["chart_type"] == "bar"
    assert "percent_of_employees" in result["columns"]
    assert result["rows"][0] == result["departments"][0]
    assert len(result["rows"]) == len(result["departments"]) + 1
    sql, params = next(call for call in client.calls if "GROUP_VALUE" in call[0])
    assert "team_name" in params and "person_ref" in params and batch_id in params
    assert len(re.findall(r"(?<!%)%s", sql)) == len(params)
    assert "(Missing department)" in sql
    assert "LIMIT" not in sql.upper()
    assert "NULLIF(TRIM(GET(C.CLEAN_DATA, %s)::STRING),'') IS NOT NULL" not in sql
    validate_readonly_sql(sql)


def test_salary_statistics_resolves_dynamic_numeric_pay_column():
    class PayRows(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "TYPEOF(F.VALUE)" in sql:
                return [("base_pay", "NUMBER", 5), ("region_name", "VARCHAR", 5)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(2,)]
            if "MEDIAN(TRY_TO_DOUBLE(F.VALUE::STRING))" in sql:
                return [("base_pay", 5, 20, 80, 50, 48)]
            return super().fetch_all(sql, params)

    batch_id = str(uuid.uuid4())
    client = PayRows()
    result = SnowflakeAnalystTools(client=client).get_salary_statistics(batch_id)
    assert result["analyzed_columns"] == ["base_pay"]
    assert result["by_source_column"][0]["average"] == 50
    sql, params = next(call for call in client.calls if "MEDIAN(TRY_TO_DOUBLE(F.VALUE::STRING))" in call[0])
    assert batch_id in params and "base_pay" in params
    validate_readonly_sql(sql)


def test_location_count_resolves_schema_and_identifier_from_selected_batch():
    class LocationRows(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "TYPEOF(F.VALUE)" in sql:
                return [("office_site", "VARCHAR", 8), ("worker_key", "VARCHAR", 8)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(2,)]
            if "GROUP_VALUE" in sql:
                return [("North", 5, 62.5, 6), ("South", 2, 25.0, 2),
                        ("(Missing location)", 1, 12.5, 1)]
            return super().fetch_all(sql, params)

    batch_id = str(uuid.uuid4())
    client = LocationRows()
    result = SnowflakeAnalystTools(client=client).get_location_summary(batch_id)
    assert result["group_column"] == "office_site"
    assert result["identifier_column"] == "worker_key"
    assert result["groups"] == [
        {"value": "North", "employees": 5, "percent_of_employees": 62.5, "records": 6},
        {"value": "South", "employees": 2, "percent_of_employees": 25.0, "records": 2},
        {"value": "(Missing location)", "employees": 1, "percent_of_employees": 12.5, "records": 1},
    ]
    assert result["chart_type"] == "bar"
    assert result["rows"] == result["groups"]
    sql, params = next(call for call in client.calls if "GROUP_VALUE" in call[0])
    assert "office_site" in params and "worker_key" in params and batch_id in params
    assert len(re.findall(r"(?<!%)%s", sql)) == len(params)
    assert "(Missing location)" in sql
    assert "IS NOT NULL" not in sql
    validate_readonly_sql(sql)


def test_snowflake_client_rejects_bind_placeholder_mismatch_before_connecting():
    called = False

    def connection_factory():
        nonlocal called
        called = True
        raise AssertionError("a malformed query must be rejected before connecting")

    client = SnowflakeClient(connection_factory=connection_factory)
    with pytest.raises(ValueError, match="2 bind placeholders but 1 parameters"):
        client.fetch_all(
            "SELECT COUNT(*) FROM WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD WHERE BATCH_ID = %s AND ROW_STATUS = %s",
            (str(uuid.uuid4()),),
        )
    assert called is False


def test_diagnostic_error_sanitizer_redacts_common_secret_forms():
    from langgraph_ai.diagnostics import sanitize_error_message

    safe = sanitize_error_message("password=hunter2 token:abc123 Bearer secret-value boom")
    assert "hunter2" not in safe
    assert "abc123" not in safe
    assert "secret-value" not in safe
    assert "[REDACTED]" in safe


def test_location_count_reports_missing_or_ambiguous_schema_column():
    tools = SnowflakeAnalystTools(client=RecordingClient())
    with pytest.raises(ColumnUnavailable, match="No location column"):
        tools.get_location_summary(str(uuid.uuid4()))


def test_camel_case_column_reference_resolves_to_unique_normalized_schema_key():
    name, observed_types = SnowflakeAnalystTools._plan_column("MonthlyIncome", {
        "columns": [{"name": "monthly_income", "stored_types": ["INTEGER"]}],
    })
    assert name == "monthly_income"
    assert observed_types == {"INTEGER"}


def test_category_normalization_preserves_identifiers_and_personal_names():
    normalize = SnowflakeAnalystTools._is_categorical_text
    assert normalize("department_name", {"VARCHAR"})
    assert normalize("job_title", {"VARCHAR"})
    assert not normalize("employee_name", {"VARCHAR"})
    assert not normalize("employee_id", {"VARCHAR"})
    assert not normalize("worker_ref", {"VARCHAR"})
    assert not normalize("hire_date", {"VARCHAR"})
    assert not normalize("salary", {"NUMBER"})


def test_valid_record_counts_use_selected_batch_row_statuses():
    batch_id = str(uuid.uuid4())
    client = RecordingClient()
    result = SnowflakeAnalystTools(client=client).get_valid_record_counts(batch_id)
    status_sql, status_params = next(
        (sql, params) for sql, params in client.calls if "GROUP BY ROW_STATUS" in sql
    )
    assert (result["total_rows"], result["valid_rows"], result["rejected_rows"], result["duplicate_rows"]) == (3, 2, 1, 0)
    assert status_params == (batch_id,)
    validate_readonly_sql(status_sql)


def test_valid_record_counts_report_unclassified_source_rows_without_assuming_reconciliation():
    class IncompleteStatuses(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "GROUP BY ROW_STATUS" in sql:
                return [("VALID", 2), ("REJECTED", 0)]
            return super().fetch_all(sql, params)

    result = SnowflakeAnalystTools(client=IncompleteStatuses()).get_valid_record_counts(str(uuid.uuid4()))
    assert result["total_rows"] == 3
    assert result["valid_rows"] == 2
    assert result["unclassified_rows"] == 1
    assert result["reconciled"] is False


def test_all_analysis_tools_use_only_allowlisted_batch_scoped_selects():
    batch_id = str(uuid.uuid4())
    client = RecordingClient()
    tools = SnowflakeAnalystTools(client=client)
    calls = [
        lambda: tools.get_dataset_summary(batch_id),
        lambda: tools.get_total_rows(batch_id),
        lambda: tools.get_total_columns(batch_id),
        lambda: tools.get_missing_values(batch_id),
        lambda: tools.get_missing_values_by_column(batch_id),
        lambda: tools.get_invalid_values(batch_id),
        lambda: tools.get_invalid_values_by_column(batch_id),
        lambda: tools.get_duplicate_records(batch_id),
        lambda: tools.get_unique_values(batch_id, "department"),
        lambda: tools.get_column_data_types(batch_id),
        lambda: tools.get_numeric_statistics(batch_id, "department"),
        lambda: tools.get_categorical_summary(batch_id, "department"),
        lambda: tools.get_employee_count(batch_id),
        lambda: tools.get_employees_missing_department(batch_id),
        lambda: tools.get_department_summary(batch_id),
        lambda: tools.get_date_range(batch_id),
        lambda: tools.get_dataset_quality_report(batch_id),
    ]
    for call in calls:
        call()
    salary_client = NumericRecordingClient()
    SnowflakeAnalystTools(client=salary_client).get_salary_statistics(batch_id)
    client.calls.extend(salary_client.calls)
    assert client.calls
    for sql, params in client.calls:
        validate_readonly_sql(sql)
        assert re.search(r"\bBATCH_ID\s*=\s*%s\b", sql, re.I)
        assert batch_id in params


def test_dynamic_group_plan_uses_bound_schema_key_and_batch_id():
    batch_id = str(uuid.uuid4())
    client = RecordingClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "top_n", "group_by": ["department"],
        "metrics": [{"function": "count"}], "limit": 5,
    })
    sql, params = client.calls[-1]
    assert result["batch_id"] == batch_id
    assert result["columns"] == ["group_1", "count_records"]
    assert "COUNT(*)" in sql and "AVG(" not in sql
    assert "GROUP BY 1" in sql and "ORDER BY 2 DESC" in sql
    assert params == ("department", batch_id, "VALID", 5)
    validate_readonly_sql(sql)


@pytest.mark.parametrize("column", [
    "department", "business_travel", "job_role", "marital_status",
    "education_field", "over_time",
])
def test_grouped_employee_count_uses_generated_metric_alias_and_valid_batch_rows(column):
    class GroupedCountClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "hr.csv", "CSV", "employee", self.batch_status, 3, 3, 2, 1, 0, 2)]
            if "TYPEOF(F.VALUE)" in sql:
                types = {"over_time": "BOOLEAN"}
                return [(column, types.get(column, "VARCHAR"), 3)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(1,)]
            if "AS METRIC_1" in sql and "GROUP BY" in sql:
                return [("fixture-category", 1)]
            return []

    batch_id = str(uuid.uuid4())
    client = GroupedCountClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "group_by", "group_by": [column],
        "metrics": [{"function": "count", "column": None}],
        "sort_by": "metric_1", "sort_direction": "desc",
    })

    sql, params = next(
        (call for call in client.calls if "AS METRIC_1" in call[0])
    )
    validate_readonly_sql(sql)
    assert "COUNT(*) AS METRIC_1" in sql
    assert "GROUP BY 1" in sql and "ORDER BY 2 DESC, 1" in sql
    assert "C.ROW_STATUS = %s" in sql and "C.BATCH_ID = %s" in sql
    assert params == (column, batch_id, "VALID")
    assert result["batch_id"] == batch_id
    assert result["group_by"] == [column]
    assert result["columns"] == ["group_1", "count_records"]
    assert result["rows"] == [{"group_1": "fixture-category", "count_records": 1}]
    assert result["limit"] is None


def test_grouped_analysis_rejects_missing_group_and_extra_steps():
    batch_id = str(uuid.uuid4())
    client = RecordingClient()
    tools = SnowflakeAnalystTools(client=client)

    with pytest.raises(ColumnUnavailable, match="column to group"):
        tools.execute_analysis_plan(batch_id, {
            "operation": "group_by", "metrics": [{"function": "count"}],
        })
    with pytest.raises(UnsupportedAnalysis, match="additional steps"):
        tools.execute_analysis_plan(batch_id, {
            "operation": "group_by", "group_by": ["department"],
            "metrics": [{"function": "count"}],
            "steps": [{"operation": "aggregate"}],
        })
    with pytest.raises(UnsupportedAnalysis, match="summary functions"):
        tools.execute_analysis_plan(batch_id, {
            "operation": "group_by", "group_by": ["department"],
            "metrics": [{"function": "count_all"}],
        })


def test_grouped_analysis_can_return_chart_ready_pie_data():
    batch_id = str(uuid.uuid4())
    client = RecordingClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [{"function": "count"}], "chart_type": "pie",
    })
    assert result["chart_type"] == "pie"
    assert result["columns"] == ["group_1", "count_records"]


def test_dynamic_plan_rejects_unknown_column_before_querying():
    batch_id = str(uuid.uuid4())
    client = RecordingClient()
    with pytest.raises(ColumnUnavailable, match="selected upload"):
        SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
            "operation": "group_by", "group_by": ["department; DROP TABLE x"],
            "metrics": [{"function": "count"}],
        })
    assert all("department; DROP" not in sql for sql, _params in client.calls)


def test_dynamic_filters_bind_user_values_and_selected_batch():
    batch_id = str(uuid.uuid4())
    client = RecordingClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "filter", "filters": [{"column": "department", "operator": "eq", "value": "Sales' OR 1=1"}],
        "metrics": [{"function": "count"}],
    })
    sql, params = client.calls[-1]
    assert result["rows"] == []
    assert "Sales' OR 1=1" not in sql
    assert params == (batch_id, "VALID", "department", "sales' or 1=1")
    assert " LIMIT " not in sql
    validate_readonly_sql(sql)


def test_dynamic_analysis_supports_multiple_bound_conditions():
    batch_id = str(uuid.uuid4())
    client = NumericRecordingClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "filter", "filters": [
            {"column": "salary", "operator": "gte", "value": 50000},
            {"column": "hire_date", "operator": "contains", "value": "2024"},
        ], "metrics": [{"function": "count"}],
    })
    sql, params = client.calls[-1]
    assert params == (batch_id, "VALID", "salary", "50000", "hire_date", "%2024%")
    assert result["rows"] == []
    validate_readonly_sql(sql)


def test_dynamic_numeric_aggregations_validate_observed_types():
    batch_id = str(uuid.uuid4())
    client = NumericRecordingClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "aggregate", "metrics": [
            {"function": "avg", "column": "salary"},
            {"function": "sum", "column": "salary"},
            {"function": "stddev", "column": "bonus"},
        ],
    })
    sql, params = client.calls[-1]
    assert "AVG(TRY_TO_DOUBLE" in sql and "SUM(TRY_TO_DOUBLE" in sql and "STDDEV(TRY_TO_DOUBLE" in sql
    assert params == ("salary", "salary", "bonus", batch_id, "VALID")
    assert result["columns"] == ["avg_salary", "sum_salary", "stddev_bonus"]
    validate_readonly_sql(sql)
    with pytest.raises(UnsupportedAnalysis, match="numeric"):
        SnowflakeAnalystTools(client=RecordingClient()).execute_analysis_plan(batch_id, {
            "operation": "aggregate", "metrics": [{"function": "avg", "column": "department"}],
        })


def test_conditional_counts_and_percentage_share_grouped_rows_and_chart_metric():
    class AttritionClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "hr.csv", "CSV", "employee", self.batch_status, 3, 3, 2, 1, 0, 2)]
            if "TYPEOF(F.VALUE)" in sql:
                return [
                    ("attrition", "VARCHAR", 3), ("department", "VARCHAR", 3),
                    ("jobrole", "VARCHAR", 3), ("monthly_income", "INTEGER", 3),
                ]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(4,)]
            if "100.0 * BASE.METRIC_2 / NULLIF(BASE.METRIC_1, 0)" in sql:
                return [("Sales", 10, 2, 20.0), ("HR", 5, 1, 20.0)]
            return []

    batch_id = str(uuid.uuid4())
    client = AttritionClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [
            {"function": "count", "alias": "total_employees"},
            {"function": "count", "condition": {
                "column": "attrition", "operator": "eq", "value": "Yes",
            }, "alias": "employees_left"},
            {"function": "percentage", "numerator": "metric_2", "denominator": "metric_1",
             "alias": "attrition_percentage"},
        ],
        "sort_by": "metric_3", "sort_direction": "desc", "chart_type": "bar",
    })

    sql, params = client.calls[-1]
    validate_readonly_sql(sql)
    assert "COUNT(*) AS METRIC_1" in sql
    assert "COALESCE(COUNT_IF(LOWER(TRIM(GET(C.CLEAN_DATA, %s)::STRING)) = %s), 0) AS METRIC_2" in sql
    assert "100.0 * BASE.METRIC_2 / NULLIF(BASE.METRIC_1, 0)" in sql
    assert "ORDER BY 4 DESC" in sql
    assert "LIMIT" not in sql.upper()
    assert params == ("department", "attrition", "yes", batch_id, "VALID")
    assert result["batch_id"] == batch_id
    assert result["columns"] == [
        "group_1", "attrition_percentage", "total_employees", "employees_left",
    ]
    assert result["rows"] == [
        {"group_1": "Sales", "attrition_percentage": 20.0, "total_employees": 10, "employees_left": 2},
        {"group_1": "HR", "attrition_percentage": 20.0, "total_employees": 5, "employees_left": 1},
    ]
    assert result["chart_type"] == "bar"
    assert result["limit"] is None


def test_conditional_distinct_employee_counts_keep_outcome_filter_batch_scoped():
    class DistinctAttritionClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "synthetic.csv", "CSV", "employee", "SUCCEEDED", 3, 3, 3, 0, 0, 0)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("employee_id", "VARCHAR", 3), ("department", "VARCHAR", 3),
                        ("attrition", "VARCHAR", 3)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(3,)]
            if "APP_QUALITY_METRIC" in sql:
                return []
            return []

    batch_id = str(uuid.uuid4())
    client = DistinctAttritionClient()
    SnowflakeAnalystTools(client=client, config=AnalystConfig(provider="none")).execute_analysis_plan(batch_id, {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [
            {"function": "count_distinct", "column": "employee_id", "alias": "total_employees"},
            {"function": "count_distinct", "column": "employee_id",
             "condition": {"column": "attrition", "operator": "eq", "value": "Yes"},
             "alias": "employees_left"},
        ],
    })

    sql, params = client.calls[-1]
    validate_readonly_sql(sql)
    assert "COUNT(DISTINCT IFF((LOWER(TRIM(GET(C.CLEAN_DATA, %s)::STRING)) = %s)" in sql
    assert "GET(C.CLEAN_DATA, %s)::STRING, NULL))" in sql
    assert params == ("department", "employee_id", "attrition", "yes", "employee_id", batch_id, "VALID")


def test_conditional_distinct_count_requires_a_discovered_identifier_column():
    with pytest.raises(UnsupportedAnalysis, match="requires a discovered identifier"):
        SnowflakeAnalystTools(client=RecordingClient(), config=AnalystConfig(provider="none")).execute_analysis_plan(str(uuid.uuid4()), {
            "operation": "aggregate", "metrics": [{
                "function": "count_distinct", "condition": {
                    "column": "department", "operator": "eq", "value": "Finance",
                },
            }],
        })


def test_or_filters_are_grouped_and_values_remain_bound():
    batch_id = str(uuid.uuid4())
    client = RecordingClient()
    SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "filter", "filter_logic": "or",
        "filters": [
            {"column": "department", "operator": "eq", "value": "Sales' OR 1=1"},
            {"column": "employee_id", "operator": "eq", "value": "2007"},
        ],
        "metrics": [{"function": "count"}],
    })

    sql, params = client.calls[-1]
    assert "AND (LOWER(TRIM(GET(C.CLEAN_DATA, %s)::STRING)) = %s OR GET(C.CLEAN_DATA, %s)::STRING = %s)" in sql
    assert "Sales' OR 1=1" not in sql
    assert params == (
        batch_id, "VALID", "department", "sales' or 1=1", "employee_id", "2007",
    )
    validate_readonly_sql(sql)


def test_boolean_filter_uses_observed_boolean_type_and_bound_value():
    class BooleanClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "hr.csv", "CSV", "employee", self.batch_status, 3, 3, 2, 1, 0, 2)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("attrition", "BOOLEAN", 3), ("department", "VARCHAR", 3)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(2,)]
            return []

    batch_id = str(uuid.uuid4())
    client = BooleanClient()
    SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [{"function": "count", "condition": {
            "column": "attrition", "operator": "eq", "value": "Yes",
        }}],
    })

    sql, params = client.calls[-1]
    assert "COUNT_IF(TRY_TO_BOOLEAN(GET(C.CLEAN_DATA, %s)::STRING) = %s)" in sql
    assert params == ("department", "attrition", True, batch_id, "VALID")
    validate_readonly_sql(sql)


def test_invalid_percentage_reference_and_sort_alias_are_rejected():
    batch_id = str(uuid.uuid4())
    for metric in (
        {"function": "percentage", "numerator": "metric_1", "denominator": "metric_2"},
        {"function": "percentage", "numerator": "metric_1; DROP", "denominator": "metric_1"},
    ):
        with pytest.raises(UnsupportedAnalysis, match="percentage"):
            SnowflakeAnalystTools(client=NumericRecordingClient()).execute_analysis_plan(batch_id, {
                "operation": "aggregate",
                "metrics": [{"function": "count"}, metric],
            })

    with pytest.raises(UnsupportedAnalysis, match="sort field"):
        SnowflakeAnalystTools(client=RecordingClient()).execute_analysis_plan(batch_id, {
            "operation": "group_by", "group_by": ["department"],
            "metrics": [{"function": "count"}], "sort_by": "metric_2",
        })


def test_salary_varchar_average_uses_safe_numeric_conversion_and_chart_rows():
    class SalaryTextClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "hr.csv", "CSV", "employee", self.batch_status, 3, 3, 2, 1, 0, 2)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("department", "VARCHAR", 3), ("salary", "VARCHAR", 3)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(2,)]
            if "COUNT_IF(TRY_TO_DOUBLE" in sql:
                return [(2,)]
            if "AVG(TRY_TO_DOUBLE" in sql:
                return [("Sales", 42000.0)]
            return []

    batch_id = str(uuid.uuid4())
    client = SalaryTextClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [{"function": "avg", "column": "salary"}], "chart_type": "bar",
    })
    sql, params = next((sql, params) for sql, params in client.calls if "AVG(TRY_TO_DOUBLE" in sql)
    assert "TRY_TO_DOUBLE" in sql and "BATCH_ID = %s" in sql
    assert batch_id in params
    assert result["columns"] == ["group_1", "avg_salary"]
    assert result["rows"] == [{"group_1": "Sales", "avg_salary": 42000.0}]
    assert result["chart_type"] == "bar"


def test_aggregate_without_metric_is_rejected_instead_of_counted():
    client = RecordingClient()
    with pytest.raises(UnsupportedAnalysis, match="cannot be replaced with a record count"):
        SnowflakeAnalystTools(client=client).execute_analysis_plan(str(uuid.uuid4()), {
            "operation": "aggregate", "metrics": [],
        })
    assert all("AVG(" not in sql.upper() and "SUM(" not in sql.upper() for sql, _params in client.calls)


def test_grouped_analysis_without_metric_is_not_silently_changed_to_count():
    client = RecordingClient()
    with pytest.raises(UnsupportedAnalysis, match="cannot be replaced with a record count"):
        SnowflakeAnalystTools(client=client).execute_analysis_plan(str(uuid.uuid4()), {
            "operation": "group_by", "group_by": ["department"], "metrics": [],
        })
    assert all(" AS METRIC_1" not in sql.upper() for sql, _params in client.calls)


def test_dynamic_date_trend_and_correlation_use_only_validated_columns():
    batch_id = str(uuid.uuid4())
    client = NumericRecordingClient()
    tools = SnowflakeAnalystTools(client=client)
    trend = tools.execute_analysis_plan(batch_id, {
        "operation": "date_trend", "columns": ["hire_date"], "date_granularity": "month",
        "metrics": [{"function": "count"}],
    })
    trend_sql, trend_params = client.calls[-1]
    assert "DATE_TRUNC('MONTH'" in trend_sql
    assert trend["chart_type"] == "line" and trend["note"]
    assert trend_params == ("hire_date",) * 7 + (batch_id, "VALID")
    corr = tools.execute_analysis_plan(batch_id, {"operation": "correlation", "columns": ["salary", "bonus"]})
    corr_sql, corr_params = client.calls[-1]
    assert "CORR(" in corr_sql and corr["analyzed_columns"] == ["salary", "bonus"]
    assert corr["columns"] == ["column_1", "column_2", "paired_records", "correlation"]
    assert corr_params == ("salary", "bonus", "salary", "bonus", batch_id, "VALID")
    validate_readonly_sql(trend_sql)
    validate_readonly_sql(corr_sql)


def test_dynamic_record_query_projects_selected_fields_and_caps_batch_results():
    batch_id = str(uuid.uuid4())
    client = RecordingClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "records", "columns": ["employee_id", "department"],
        "sort_by": "employee_id", "sort_kind": "text", "sort_direction": "asc", "limit": 5,
    })
    sql, params = client.calls[-1]
    assert result["columns"] == ["employee_id", "department"]
    assert "ORDER BY GET(C.CLEAN_DATA, %s)::STRING ASC NULLS LAST LIMIT %s" in sql
    assert params == ("employee_id", "department", batch_id, "VALID", "employee_id", 5)
    validate_readonly_sql(sql)


def test_dynamic_record_query_without_explicit_user_limit_returns_all_matches():
    batch_id = str(uuid.uuid4())
    client = RecordingClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "records", "columns": ["employee_id", "department"],
    })
    sql, params = client.calls[-1]
    assert result["limit"] is None
    assert "LIMIT" not in sql.upper()
    assert params == ("employee_id", "department", batch_id, "VALID")
    validate_readonly_sql(sql)


def test_date_projection_filters_employee_id_without_sort_or_numeric_cast():
    class DateRecordClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "hr.csv", "CSV", "employee", self.batch_status, 3, 3, 2, 1, 0, 2)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("employee_id", "VARCHAR", 3), ("date_of_birth", "VARCHAR", 3)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(2,)]
            if "AS FIELD_1" in sql:
                return [("2007", "invalid-date-as-uploaded")]
            return []

    batch_id = str(uuid.uuid4())
    client = DateRecordClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "records", "columns": ["employee_id", "date_of_birth"],
        "filters": [{"column": "employee_id", "operator": "eq", "value": "2007"}],
        "limit": 10,
    })
    sql, params = client.calls[-1]
    assert result["batch_id"] == batch_id
    assert result["rows"] == [{"employee_id": "2007", "date_of_birth": "invalid-date-as-uploaded"}]
    assert "TRY_TO_DOUBLE" not in sql and "TRY_TO_DATE" not in sql and "ORDER BY" not in sql
    assert "BATCH_ID = %s" in sql and params == (
        "employee_id", "date_of_birth", batch_id, "VALID", "employee_id", "2007", 10,
    )
    validate_readonly_sql(sql)


def test_record_query_treats_blank_and_null_filter_values_as_missing():
    class MissingFieldClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "hr.csv", "CSV", "employee", self.batch_status, 3, 3, 2, 1, 0, 2)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("employee_id", "VARCHAR", 3), ("manager_id", "VARCHAR", 3)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(2,)]
            if "AS FIELD_1" in sql:
                return []
            return []

    batch_id = str(uuid.uuid4())
    client = MissingFieldClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "records", "columns": ["employee_id", "manager_id"],
        "filters": [{"column": "manager_id", "operator": "is_null"}], "limit": 20,
    })
    sql, params = client.calls[-1]
    assert result["rows"] == []
    assert "NULLIF(TRIM(GET(C.CLEAN_DATA, %s)::STRING),'') IS NULL" in sql
    assert params == ("employee_id", "manager_id", batch_id, "VALID", "manager_id", 20)
    assert batch_id in params
    validate_readonly_sql(sql)


def test_dynamic_filter_uses_schema_validated_date_comparison():
    class DateFilterClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "hr.csv", "CSV", "employee", self.batch_status, 3, 3, 2, 1, 0, 2)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("hire_date", "VARCHAR", 3)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(1,)]
            return []

    batch_id = str(uuid.uuid4())
    client = DateFilterClient()
    tools = SnowflakeAnalystTools(client=client)
    tools.execute_analysis_plan(batch_id, {
        "operation": "aggregate", "metrics": [{"function": "count"}],
        "filters": [{"column": "hire_date", "operator": "date_gt", "value": "2023-01-01"}],
    })
    sql, params = client.calls[-1]
    assert "TRY_TO_DATE(GET(C.CLEAN_DATA, %s)::STRING)" in sql
    assert params == (batch_id, "VALID") + ("hire_date",) * 7 + ("2023-01-01",)
    validate_readonly_sql(sql)


def test_date_like_varchar_is_not_numerically_validated_for_aggregate_or_numeric_stats():
    class DateOnlyClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "hr.csv", "CSV", "employee", self.batch_status, 3, 3, 2, 1, 0, 2)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("date_of_birth", "VARCHAR", 3)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(1,)]
            return []

    batch_id = str(uuid.uuid4())
    client = DateOnlyClient()
    tools = SnowflakeAnalystTools(client=client)
    with pytest.raises(UnsupportedAnalysis, match="date/time data"):
        tools.execute_analysis_plan(batch_id, {
            "operation": "aggregate", "metrics": [{"function": "avg", "column": "date_of_birth"}],
        })
    assert all("TRY_TO_DOUBLE" not in sql for sql, _params in client.calls)

    client = DateOnlyClient()
    with pytest.raises(UnsupportedAnalysis, match="date/time data"):
        SnowflakeAnalystTools(client=client).get_numeric_statistics(batch_id, "date_of_birth")
    assert all("TRY_TO_DOUBLE" not in sql for sql, _params in client.calls)


def test_count_distinct_and_most_common_date_use_the_requested_aggregation():
    batch_id = str(uuid.uuid4())
    client = NumericRecordingClient()
    tools = SnowflakeAnalystTools(client=client)
    distinct = tools.execute_analysis_plan(batch_id, {
        "operation": "aggregate", "metrics": [{"function": "count_distinct", "column": "hire_date"}],
    })
    sql, params = client.calls[-1]
    assert "COUNT(DISTINCT GET(C.CLEAN_DATA, %s)::STRING)" in sql
    assert distinct["columns"] == ["count_distinct_hire_date"]
    assert params == ("hire_date", batch_id, "VALID")

    common = tools.execute_analysis_plan(batch_id, {
        "operation": "top_n", "group_by": ["hire_date"],
        "metrics": [{"function": "count"}], "sort_by": "metric_1", "sort_direction": "desc", "limit": 1,
    })
    sql, _params = client.calls[-1]
    assert "GROUP BY 1 ORDER BY 2 DESC" in sql
    assert common["columns"] == ["group_1", "count_records"]


def test_multi_step_plan_runs_each_step_against_the_same_batch():
    batch_id = str(uuid.uuid4())
    client = RecordingClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "insights", "steps": [
            {"operation": "group_by", "group_by": ["department"], "metrics": [{"function": "count"}]},
            {"operation": "distinct", "columns": ["employee_id"]},
        ],
    })
    assert len(result["steps"]) == 2
    queries = [(sql, params) for sql, params in client.calls if "BATCH_ID = %s" in sql]
    assert len(queries) >= 4
    assert all(batch_id in params for _sql, params in queries)


def test_outlier_analysis_uses_an_allowlisted_batch_scoped_template():
    batch_id = str(uuid.uuid4())
    client = NumericRecordingClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "outliers", "columns": ["salary"],
    })
    sql, params = client.calls[-1]
    validate_readonly_sql(sql)
    assert result["columns"] == ["column", "outlier_count", "q1", "q3", "lower_bound", "upper_bound"]
    assert params == ("salary", batch_id, "VALID", "salary", "salary", batch_id, "VALID", "salary")


def test_range_banding_uses_validated_half_open_ranges_and_accounts_for_null_invalid_and_outside():
    class BandClient(NumericRecordingClient):
        def fetch_all(self, sql, params=()):
            if "AS VALUE_BAND" in sql:
                self.calls.append((sql, params))
                return [("Under 18", 2), ("18 to 25", 3), ("Missing values", 1),
                        ("Invalid numeric values", 1), ("Outside configured ranges", 2)]
            if "TYPEOF(F.VALUE)" in sql:
                self.calls.append((sql, params))
                return [("age_years", "INTEGER", 9)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                self.calls.append((sql, params))
                return [(1,)]
            return super().fetch_all(sql, params)

    batch_id = str(uuid.uuid4())
    client = BandClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "range_bands", "columns": ["age_years"],
        "bands": [
            {"label": "Under 18", "lower": None, "upper": 18},
            {"label": "18 to 25", "lower": 18, "upper": 26},
        ],
    })
    sql, params = next((sql, params) for sql, params in client.calls if "AS VALUE_BAND" in sql)
    validate_readonly_sql(sql)
    assert "BATCH_ID = %s" in sql and "ROW_STATUS = %s" in sql
    assert "Missing values" in params and "Invalid numeric values" in params
    assert "Outside configured ranges" in params
    assert result["analyzed_columns"] == ["age_years"]
    assert result["total_accounted_rows"] == 9
    assert sum(row["record_count"] for row in result["rows"]) == 9
    assert result["rows"][-3:][0]["band"] == "Missing values"
    assert result["chart_type"] == "bar"


def test_range_banding_rejects_overlapping_ranges_before_query_execution():
    client = NumericRecordingClient()
    batch_id = str(uuid.uuid4())
    with pytest.raises(UnsupportedAnalysis, match="overlap"):
        SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
            "operation": "range_bands", "columns": ["salary"],
            "bands": [{"label": "A", "lower": 0, "upper": 50},
                      {"label": "B", "lower": 49, "upper": 100}],
        })
    assert not any("AS VALUE_BAND" in sql for sql, _params in client.calls)


def test_quartile_range_bands_are_batch_scoped_and_account_for_missing_and_invalid_values():
    class QuartileClient(NumericRecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "TYPEOF(F.VALUE)" in sql:
                return [("salary", "NUMBER", 3), ("employee_id", "VARCHAR", 3)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(3,)]
            if "NTILE(4) OVER" in sql:
                return [
                    ("Quartile 1", 2, 2, 100, 200, 1),
                    ("Quartile 2", 2, 2, 250, 300, 2),
                    ("Missing values", 1, 0, None, None, 5),
                    ("Invalid numeric values", 1, 0, None, None, 6),
                ]
            return super().fetch_all(sql, params)

    batch_id = str(uuid.uuid4())
    client = QuartileClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "range_bands", "columns": ["salary"],
        "band_method": "quartile", "count_column": "employee_id", "chart_type": "bar",
    })

    sql, params = next((sql, params) for sql, params in client.calls if "NTILE(4) OVER" in sql)
    validate_readonly_sql(sql)
    assert "NTILE(4) OVER (ORDER BY NUMERIC_VALUE)" in sql
    assert "GROUP BY 1, 6" in sql
    assert "C.BATCH_ID=%s AND C.ROW_STATUS=%s" in sql
    assert params == ("salary", "salary", "employee_id", batch_id, "VALID")
    assert result["batch_id"] == batch_id
    assert result["count_column"] == "employee_id"
    assert result["total_accounted_rows"] == 6
    assert sum(row["record_count"] for row in result["rows"]) == 6
    assert result["rows"][-2]["band"] == "Missing values"
    assert result["rows"][-1]["band"] == "Invalid numeric values"
    assert result["chart_type"] == "bar"


def test_selected_batch_percentage_uses_selected_batch_denominator():
    class SelectedBatchPercentageClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "hr.csv", "CSV", "employee", self.batch_status, 3, 3, 2, 1, 0, 2)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("department", "VARCHAR", 3), ("employee_id", "VARCHAR", 3)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(2,)]
            if sql.startswith("SELECT COUNT(DISTINCT") and "APP_FACT_HR_RECORD" in sql:
                return [(3,)]
            if "NULLIF(%s, 0)" in sql:
                return [("Sales", 2, 3, 200 / 3), ("HR", 2, 3, 200 / 3)]
            return []

    batch_id = str(uuid.uuid4())
    client = SelectedBatchPercentageClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "group_by", "group_by": ["department"],
        "metrics": [
            {"function": "count_distinct", "column": "employee_id", "alias": "group_employees"},
            {"function": "count_distinct", "column": "employee_id", "alias": "all_employees"},
            {"function": "percentage", "numerator": "metric_1", "denominator": "metric_2",
             "denominator_scope": "selected_batch", "alias": "share_of_batch"},
        ],
    })

    sql, params = next((sql, params) for sql, params in client.calls if "NULLIF(%s, 0)" in sql)
    validate_readonly_sql(sql)
    assert "C.BATCH_ID = %s" in sql and batch_id in params
    assert "100.0 * BASE.METRIC_1 / NULLIF(%s, 0)" in sql
    denominator_sql, denominator_params = next(
        (sql, params) for sql, params in client.calls
        if sql.startswith("SELECT COUNT(DISTINCT") and "APP_FACT_HR_RECORD" in sql
    )
    assert "GROUP BY" not in denominator_sql and batch_id in denominator_params
    assert params[:2] == (3, 3)
    assert result["batch_id"] == batch_id
    assert result["rows"] == [
        {"group_1": "Sales", "share_of_batch": 200 / 3, "group_employees": 2, "all_employees": 3},
        {"group_1": "HR", "share_of_batch": 200 / 3, "group_employees": 2, "all_employees": 3},
    ]


def test_date_trend_ranking_preserves_all_ties():
    class TrendClient(NumericRecordingClient):
        def fetch_all(self, sql, params=()):
            if "DATE_TRUNC" in sql:
                self.calls.append((sql, params))
                return [("2024-02-01", 2), ("2024-03-01", 2), ("2024-01-01", 1)]
            return super().fetch_all(sql, params)

    batch_id = str(uuid.uuid4())
    result = SnowflakeAnalystTools(client=TrendClient()).execute_analysis_plan(batch_id, {
        "operation": "date_trend", "columns": ["hire_date"],
        "metrics": [{"function": "count"}], "sort_by": "metric_1",
        "sort_direction": "desc", "include_ties": True,
    })
    assert len(result["rows"]) == 2
    assert [row["group_1"] for row in result["rows"]] == ["2024-02-01", "2024-03-01"]


def test_grouped_ranking_preserves_ties_without_truncating_query():
    class RankingClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            if "AS METRIC_1" in sql and "GROUP BY 1" in sql and "ORDER BY" in sql:
                self.calls.append((sql, params))
                return [("Finance", 2), ("IT", 2), ("Operations", 1)]
            return super().fetch_all(sql, params)

    batch_id = str(uuid.uuid4())
    client = RankingClient()
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {
        "operation": "top_n", "group_by": ["department"], "metrics": [{"function": "count"}],
        "sort_by": "metric_1", "sort_direction": "desc", "limit": 1, "include_ties": True,
    })
    assert [row["group_1"] for row in result["rows"]] == ["Finance", "IT"]
    sql, params = next((sql, params) for sql, params in client.calls if "AS METRIC_1" in sql and "ORDER BY" in sql)
    assert "LIMIT" not in sql and batch_id in params


def test_outcome_value_profile_is_limited_and_scoped_to_selected_batch():
    class OutcomeClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "hr.csv", "CSV", "employee", "SUCCEEDED", 3, 3, 3, 0, 0, 3)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("employment_outcome", "VARCHAR", 3), ("team", "VARCHAR", 3)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(2,)]
            if "AS CATEGORY" in sql:
                return [("Departed", 1, 2), ("Active", 2, 2)]
            return []

    batch_id = str(uuid.uuid4())
    client = OutcomeClient()
    context = SnowflakeAnalystTools(client=client).get_dataset_context(batch_id)
    sql, params = next((sql, params) for sql, params in client.calls if "AS CATEGORY" in sql)
    validate_readonly_sql(sql)
    assert context["outcome_values"]["employment_outcome"] == {
        "values": ["Departed", "Active"], "category_count": 2, "profiled_values": 2,
    }
    assert params[1] == batch_id and params[-1] == 12


def test_batch_context_is_cached_briefly_and_returns_isolated_copies():
    batch_id = str(uuid.uuid4())
    client = RecordingClient()
    tools = SnowflakeAnalystTools(client=client)

    first = tools.get_dataset_context(batch_id)
    calls_after_discovery = len(client.calls)
    first["columns"].append({"name": "caller_mutation", "stored_types": ["VARCHAR"]})
    second = tools.get_dataset_context(batch_id)

    assert len(client.calls) == calls_after_discovery
    assert all(item["name"] != "caller_mutation" for item in second["columns"])
    assert second["batch_id"] == batch_id


def test_mapping_profile_uses_one_bounded_batch_query_and_excludes_sensitive_fields():
    class ProfileClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "SAMPLE_INDEX" in sql:
                return [("department", "Sales"), ("gender", "Female")]
            return []

    batch_id = str(uuid.uuid4())
    client = ProfileClient()
    tools = SnowflakeAnalystTools(client=client)
    profile = tools.get_mapping_profile(batch_id, [
        {"name": "department", "stored_types": ["VARCHAR"]},
        {"name": "gender", "stored_types": ["VARCHAR"]},
        {"name": "email", "stored_types": ["VARCHAR"]},
        {"name": "annual_salary", "stored_types": ["NUMBER"]},
    ])

    assert profile == [{"column": "department", "values": ["Sales"]},
                       {"column": "gender", "values": ["Female"]}]
    assert len(client.calls) == 1
    sql, params = client.calls[0]
    validate_readonly_sql(sql)
    assert sql.startswith("SELECT ") and "LIMIT 100" in sql and "SAMPLE_INDEX <= 5" in sql
    assert params == (batch_id, "VALID", "department", "gender")
    assert "email" not in params and "annual_salary" not in params


def test_employee_count_uses_discovered_identifier_and_selected_batch_once():
    class DynamicEmployeeClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "people.csv", "CSV", "people", "SUCCEEDED", 1470, 1470, 1470, 0, 0, 0)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("worker_ref", "VARCHAR", 1470)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(1,)]
            if "COUNT(DISTINCT GET(C.CLEAN_DATA" in sql:
                return [(1470,)]
            return []

    batch_id = str(uuid.uuid4())
    client = DynamicEmployeeClient()
    tools = SnowflakeAnalystTools(client=client)
    context = tools.get_dataset_context(batch_id)
    assert context["columns"] == [{"name": "worker_ref", "stored_types": ["VARCHAR"]}]
    result = tools.execute_analysis_plan(batch_id, {"operation": "aggregate", "metrics": [
        {"function": "count_distinct", "column": "worker_ref", "alias": "employee_count"},
    ]})

    count_queries = [(sql, params) for sql, params in client.calls
                     if "COUNT(DISTINCT GET(C.CLEAN_DATA" in sql]
    assert len(count_queries) == 1
    sql, params = count_queries[0]
    validate_readonly_sql(sql)
    assert "BATCH_ID = %s" in sql and "ROW_STATUS = %s" in sql
    assert params == ("worker_ref", batch_id, "VALID")
    assert result["rows"] == [{"employee_count": 1470}]
    assert result["query_template"] == sql
    assert result["query_parameter_count"] == 3


def test_employee_count_snowflake_error_is_not_converted_to_zero():
    class FailingCountClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "people.csv", "CSV", "people", "SUCCEEDED", 10, 10, 10, 0, 0, 0)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("worker_ref", "VARCHAR", 10)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(1,)]
            if "COUNT(DISTINCT GET(C.CLEAN_DATA" in sql:
                raise RuntimeError("Snowflake query failed")
            return []

    tools = SnowflakeAnalystTools(client=FailingCountClient())
    batch_id = str(uuid.uuid4())
    with pytest.raises(RuntimeError, match="Snowflake query failed"):
        tools.execute_analysis_plan(batch_id, {"operation": "aggregate", "metrics": [
            {"function": "count_distinct", "column": "worker_ref"},
        ]})


def test_schema_only_context_skips_outcome_profile_and_is_not_reused_for_complex_plans():
    class OutcomeContextClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "hr.csv", "CSV", "employee", "SUCCEEDED", 3, 3, 3, 0, 0, 0)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("employee_id", "VARCHAR", 3), ("attrition", "VARCHAR", 3)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(2,)]
            if "AS CATEGORY" in sql:
                return [("Yes", 1, 2), ("No", 2, 2)]
            return []

    batch_id = str(uuid.uuid4())
    client = OutcomeContextClient()
    tools = SnowflakeAnalystTools(client=client)

    fast_context = tools.get_simple_dataset_context(batch_id)
    assert fast_context["outcome_values"] == {}
    assert not any("AS CATEGORY" in sql for sql, _params in client.calls)

    full_context = tools.get_dataset_context(batch_id)
    assert full_context["outcome_values"]["attrition"]["values"] == ["Yes", "No"]
    assert sum("AS CATEGORY" in sql for sql, _params in client.calls) == 1


def test_insights_prioritize_observed_numeric_measures_and_categorical_dimensions():
    class ProfiledTools(SnowflakeAnalystTools):
        def _require_numeric_values(self, batch_id, column, types):
            assert batch_id == "selected-batch" and column == "salary"

    tools = ProfiledTools(client=RecordingClient())
    steps = tools._automatic_insight_steps({"batch_id": "selected-batch", "columns": [
        {"name": "employee_id", "stored_types": ["VARCHAR"]},
        {"name": "hire_date", "stored_types": ["VARCHAR"]},
        {"name": "salary", "stored_types": ["VARCHAR"]},
        {"name": "training_hours", "stored_types": ["INTEGER"]},
        {"name": "attendance_period", "stored_types": ["VARCHAR"]},
        {"name": "department", "stored_types": ["VARCHAR"]},
    ]})
    assert [metric["column"] for metric in steps[1]["metrics"]] == ["salary", "training_hours"]
    assert any(step.get("group_by") == ["department"] for step in steps)
    assert "employee_id" not in str(steps) and "hire_date" not in str(steps)


def test_automatic_insights_are_schema_grounded_and_bounded():
    tools = SnowflakeAnalystTools(client=RecordingClient())
    context = {"columns": [
        {"name": "net_amount", "stored_types": ["NUMBER"]},
        {"name": "discount", "stored_types": ["DOUBLE"]},
        {"name": "region", "stored_types": ["VARCHAR"]},
        {"name": "channel", "stored_types": ["VARCHAR"]},
        {"name": "customer_id", "stored_types": ["VARCHAR"]},
        {"name": "order_outcome", "stored_types": ["VARCHAR"]},
    ], "outcome_values": {"order_outcome": {"values": ["Failed", "Complete"], "category_count": 2}}}

    steps = tools._automatic_insight_steps(context)

    assert 1 <= len(steps) <= 6
    assert steps[0]["operation"] == "summary"
    assert all(column not in str(steps) for column in ("customer_id",))
    assert any(step.get("group_by") == ["region"] for step in steps)
    rates = [step for step in steps if any(metric.get("function") == "percentage" for metric in step.get("metrics", []))]
    assert rates and rates[0]["metrics"][1]["condition"]["value"] == "Failed"


def test_empty_insights_plan_executes_bounded_analyses_for_the_selected_batch():
    class InsightsClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "sales.csv", "CSV", "generic", "SUCCEEDED", 5, 5, 5, 0, 0, 0)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("revenue", "NUMBER", 5), ("cost", "NUMBER", 5),
                        ("region", "VARCHAR", 5), ("conversion_outcome", "VARCHAR", 5)]
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(4,)]
            if "AS CATEGORY" in sql:
                return [("Converted", 2, 2), ("Not Converted", 3, 2)]
            if "APP_QUALITY_METRIC" in sql and len(params) > 1 and params[1] == "STANDARDIZED_VALUES":
                return [(1,)]
            return []

    client = InsightsClient()
    batch_id = str(uuid.uuid4())
    result = SnowflakeAnalystTools(client=client).execute_analysis_plan(batch_id, {"operation": "insights"})

    assert result["operation"] == "insights"
    assert 1 <= len(result["steps"]) <= 6
    assert all(step["result"]["batch_id"] == batch_id for step in result["steps"])
    assert any("BATCH_ID = %s" in sql and batch_id in params for sql, params in client.calls)


@pytest.mark.parametrize(("max_columns", "schema_rows", "expected_count", "expect_distinct_query"), [
    (10, [("col_a", "VARCHAR", 5), ("col_b", "NUMBER", 5)], 2, False),
    (2, [("col_a", "VARCHAR", 5), ("col_b", "NUMBER", 5)], 3, True),
])
def test_column_count_uses_schema_when_below_limit_and_queries_at_limit(max_columns, schema_rows, expected_count, expect_distinct_query):
    class LimitClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "hr.csv", "CSV", "employee", "SUCCEEDED", 5, 5, 5, 0, 0, 5)]
            if "TYPEOF(F.VALUE)" in sql:
                return list(schema_rows)
            if "COUNT(DISTINCT F.KEY::STRING)" in sql:
                return [(expected_count,)]
            return []

    client = LimitClient()
    cfg = AnalystConfig(provider="none", max_columns=max_columns)
    tools = SnowflakeAnalystTools(client=client, config=cfg)
    ctx = tools.get_simple_dataset_context(str(uuid.uuid4()))
    assert ctx["column_count"] == expected_count
    has_distinct = any("COUNT(DISTINCT F.KEY::STRING)" in sql for sql, _ in client.calls)
    assert has_distinct is expect_distinct_query


def test_partial_simple_context_reuses_schema_on_upgrade_and_invalidates_cleanly():
    class UpgradeClient(RecordingClient):
        def fetch_all(self, sql, params=()):
            self.calls.append((sql, params))
            if "CONTROL.APP_UPLOAD_BATCH" in sql:
                return [(params[0], "hr.csv", "CSV", "employee", "SUCCEEDED", 5, 5, 5, 0, 0, 5)]
            if "TYPEOF(F.VALUE)" in sql:
                return [("department", "VARCHAR", 5), ("salary", "NUMBER", 5)]
            if "AS CATEGORY" in sql:
                return []
            if "ROW_NUMBER() OVER" in sql:
                return [("department", "Engineering")]
            return []

    client = UpgradeClient()
    tools = SnowflakeAnalystTools(client=client, config=AnalystConfig(provider="none", context_cache_ttl_seconds=300))
    batch_id = str(uuid.uuid4())
    simple = tools.get_simple_dataset_context(batch_id)
    assert simple["column_count"] == 2
    schema_calls_before = sum(1 for sql, _ in client.calls if "TYPEOF(F.VALUE)" in sql)
    full = tools.get_dataset_context(batch_id)
    schema_calls_after = sum(1 for sql, _ in client.calls if "TYPEOF(F.VALUE)" in sql)
    assert schema_calls_before == 1
    assert schema_calls_after == 1
    assert full["categorical_values"]["department"] == ["Engineering"]

    tools.invalidate_batch_cache(batch_id)
    tools.get_simple_dataset_context(batch_id)
    assert sum(1 for sql, _ in client.calls if "TYPEOF(F.VALUE)" in sql) == 2
