"""Monitoring contracts: synthetic populations and owned temporary databases only."""

from contextlib import closing
import json
import sqlite3
from unittest.mock import Mock
from reliabilityml.monitoring_contract import event_provenance, approved_identity

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from reliabilityml import api, config, dashboard_monitoring as dashboard, monitoring


@pytest.fixture
def client(private_service):
    original = list(api.app.router.routes)
    if not any(getattr(route, "path", "") == "/dashboard/monitoring" for route in original):
        api.app.include_router(dashboard.router)
    try:
        with TestClient(api.app, headers={"X-API-Key": private_service}) as service:
            yield service
    finally:
        api.app.router.routes[:] = original


@pytest.fixture
def event_db(private_service):
    path = config.get_v2_db_path()
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(monitoring._CREATE_EVENTS)
        connection.execute(f"PRAGMA application_id = {monitoring._APPLICATION_ID}")
        connection.execute(f"PRAGMA user_version = {monitoring._SCHEMA_VERSION}")
        connection.commit()
    return path


def record(event_id, engine=None, **changes):
    return {
        "id": event_id, "engine_id": event_id if engine is None else engine,
        "recorded_at_utc": "2026-01-02T00:00:00+00:00", "observed_cycle": 10,
        "predicted_rul_cycles": 50.0, "model_uri": dashboard._MODEL_URI,
        "endpoint_inputs_json": json.dumps(dict.fromkeys(dashboard._INPUTS, 1.0)),
        "provenance_json": (json.dumps(event_provenance(approved_identity()))
                            if changes.get("model_uri", dashboard._MODEL_URI) == dashboard._MODEL_URI else None),
        **changes,
    }


def insert(path, rows):
    with closing(sqlite3.connect(path)) as connection:
        connection.executemany(
            "INSERT INTO prediction_events VALUES "
            "(:id, :recorded_at_utc, :engine_id, :observed_cycle, "
            ":predicted_rul_cycles, :model_uri, :endpoint_inputs_json, :provenance_json)", rows,
        )
        connection.commit()


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong-key-with-valid-format-00000000"}])
def test_unauthorized_never_connects(client, monkeypatch, headers):
    connect = Mock(side_effect=AssertionError("Unauthorized storage access"))
    monkeypatch.setattr(dashboard.sqlite3, "connect", connect)
    client.headers.pop("X-API-Key")
    assert client.get("/dashboard/monitoring", headers=headers).status_code == 401
    connect.assert_not_called()


@pytest.mark.parametrize("count,state", [(0, "insufficient_samples"), (29, "insufficient_samples"),
                                         (30, "reference_unavailable")])
def test_contract_never_fabricates_reference(client, event_db, count, state, monkeypatch):
    insert(event_db, [record(index) for index in range(1, count + 1)])
    compare = Mock(side_effect=AssertionError("No production reference exists"))
    monkeypatch.setattr(dashboard, "compare_mean_shift", compare)
    response = client.get("/dashboard/monitoring")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"status", "reference", "current", "drift", "limits", "threshold"}
    assert body["status"] == "available"
    assert body["reference"] == {
        "status": "unavailable", "healthy_reference_available": False,
        "message": "No approved verified healthy-reference population is configured",
    }
    assert body["current"] == {
        "eligible_distinct_engines": count, "minimum_distinct_engines": 30,
        "scan_limit": 1000, "scanned_rows": count, "scan_truncated": False,
        "unknown_model_rows": 0, "invalid_rows": 0,
        "selection": "latest event id per engine within bounded scan",
        "freshness_utc": "2026-01-02T00:00:00+00:00" if count else None,
    }
    assert body["drift"]["state"] == state
    assert body["drift"]["items"] == []
    assert body["threshold"] == 1.0
    assert "provenance is unknown" in body["limits"][0]
    assert "not prediction accuracy, fault detection" in body["limits"][1]
    compare.assert_not_called()


def test_repeated_engine_is_not_thirty_samples(client, event_db):
    insert(event_db, [record(index, engine=1) for index in range(1, 31)])
    body = client.get("/dashboard/monitoring").json()
    assert body["current"]["eligible_distinct_engines"] == 1
    assert body["drift"]["state"] == "insufficient_samples"


def test_latest_selection_precedes_identity_and_value_validation(client, event_db):
    rows = [record(index) for index in range(1, 5)]
    rows += [record(5, engine=1, endpoint_inputs_json="{}"),
             record(6, engine=2, model_uri="C:/private/model"),
             record(7, engine=3, predicted_rul_cycles=float("inf")),
             record(8, engine=0)]
    insert(event_db, rows)
    body = client.get("/dashboard/monitoring").json()
    assert body["current"]["eligible_distinct_engines"] == 1
    assert body["current"]["invalid_rows"] == 3
    assert body["current"]["unknown_model_rows"] == 1
    assert "private" not in json.dumps(body)


@pytest.mark.parametrize("uri", ["/local/model", "file:///private/model", "models:/ReliabilityML-FD001-RUL/1",
                                 "models:/ReliabilityML-FD001-RUL/2/", "models:/other/2"])
def test_legacy_uri_alone_cannot_attest_artifact_identity(client, event_db, uri):
    insert(event_db, [record(1, model_uri=uri)])
    current = client.get("/dashboard/monitoring").json()["current"]
    assert current["eligible_distinct_engines"] == 0
    assert current["unknown_model_rows"] == 1


def test_verified_local_export_is_eligible_without_literal_uri_match(client, event_db):
    insert(event_db, [record(1, model_uri="C:/approved/local/export",
                             provenance_json=json.dumps(event_provenance(approved_identity())))])
    assert client.get("/dashboard/monitoring").json()["current"]["eligible_distinct_engines"] == 1


def test_schema_one_events_remain_readonly_legacy_without_false_attestation(client):
    path = config.get_v2_db_path()
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(monitoring._CREATE_EVENTS_V1)
        connection.execute(f"PRAGMA application_id={monitoring._APPLICATION_ID}")
        connection.execute("PRAGMA user_version=1")
        connection.execute(
            "INSERT INTO prediction_events VALUES (1, '2026-01-02T00:00:00+00:00',1,31,42.0,?,?)",
            (dashboard._MODEL_URI, json.dumps(dict.fromkeys(dashboard._INPUTS, 1.0))),
        )
        connection.commit()
    before = path.read_bytes()
    body = client.get("/dashboard/monitoring").json()
    assert body["current"]["eligible_distinct_engines"] == 0
    assert body["current"]["unknown_model_rows"] == 1
    item = client.get("/dashboard/events").json()["items"][0]
    assert item["event_schema_version"] == 1 and item["model_sha256"] is None
    assert "Legacy" in item["provenance"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("payload", ["{}", "[]", "null", "not-json", "[" * 1500,
                                    json.dumps(dict.fromkeys(dashboard._INPUTS, True)),
                                    json.dumps(dict.fromkeys(dashboard._INPUTS, "1")),
                                    json.dumps(dict.fromkeys(dashboard._INPUTS, float("inf"))),
                                    json.dumps(dict.fromkeys(dashboard._INPUTS[:-1], 1.0))])
def test_invalid_inputs_are_not_eligible(client, event_db, payload):
    insert(event_db, [record(1, endpoint_inputs_json=payload)])
    current = client.get("/dashboard/monitoring").json()["current"]
    assert current["eligible_distinct_engines"] == 0
    assert current["invalid_rows"] == 1


def test_scan_is_bounded_before_dedup_and_text_is_capped(client, event_db, monkeypatch):
    insert(event_db, [record(index, engine=1) for index in range(1, 1003)])
    insert(event_db, [record(1003, engine=2, endpoint_inputs_json="x" * 100000),
                      record(1004, engine=3, model_uri="x" * 100000,
                             recorded_at_utc="x" * 100000)])
    original = dashboard.summarize_current
    def summarize(rows):
        assert len(rows) == 1001
        assert rows[0]["model_uri"] is None
        assert rows[0]["recorded_at_utc"] is None
        assert rows[1]["endpoint_inputs_json"] is None
        return original(rows)
    monkeypatch.setattr(dashboard, "summarize_current", summarize)
    current = client.get("/dashboard/monitoring").json()["current"]
    assert current["scanned_rows"] == 1000
    assert current["scan_truncated"] is True
    assert current["eligible_distinct_engines"] == 1
    assert current["unknown_model_rows"] == current["invalid_rows"] == 1


@pytest.mark.parametrize("schema", ["missing", "empty", "unknown", "altered", "wal"])
def test_missing_or_unsupported_storage_is_sanitized_without_mutation(client, schema, monkeypatch):
    path = config.get_v2_db_path()
    if schema != "missing":
        with closing(sqlite3.connect(path)) as connection:
            if schema in ("altered", "wal"):
                connection.execute(monitoring._CREATE_EVENTS)
                connection.execute(f"PRAGMA application_id = {monitoring._APPLICATION_ID}")
                connection.execute(f"PRAGMA user_version = {monitoring._SCHEMA_VERSION}")
                if schema == "altered":
                    connection.execute("CREATE INDEX extra ON prediction_events(engine_id)")
                else:
                    connection.execute("PRAGMA journal_mode=WAL")
            elif schema == "unknown":
                connection.execute("CREATE TABLE secret (value TEXT)")
            connection.commit()
    before = path.read_bytes() if path.exists() else None
    verifier = Mock(wraps=monitoring._verify_or_initialize)
    monkeypatch.setattr(monitoring, "_verify_or_initialize", verifier)
    response = client.get("/dashboard/monitoring")
    assert response.status_code == 503
    assert response.json() == {"detail": "Dashboard monitoring unavailable"}
    assert (path.read_bytes() if path.exists() else None) == before
    if schema != "altered":
        verifier.assert_not_called()


def test_readonly_close_budget_and_no_writes(client, event_db, monkeypatch):
    connect = sqlite3.connect
    connections, statements = [], []
    before = event_db.read_bytes()
    def readonly(location, **kwargs):
        assert location.endswith("?mode=ro") and kwargs["uri"] is True
        assert 0 < kwargs["timeout"] < 1
        connection = connect(location, **kwargs)
        connection.set_trace_callback(statements.append)
        connections.append(connection)
        return connection
    verifier = monitoring._verify_or_initialize
    def verify(connection):
        assert connection.execute("PRAGMA query_only").fetchone()[0] == 1
        assert connection.execute("PRAGMA application_id").fetchone()[0] == monitoring._APPLICATION_ID
        verifier(connection)
    monkeypatch.setattr(dashboard.sqlite3, "connect", readonly)
    monkeypatch.setattr(monitoring, "_verify_or_initialize", verify)
    assert client.get("/dashboard/monitoring").status_code == 200
    assert any("LIMIT 1001" in statement for statement in statements)
    assert not any("count(" in statement.lower() or "integrity" in statement.lower()
                   for statement in statements)
    assert not any(statement.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE", "CREATE"))
                   for statement in statements)
    assert event_db.read_bytes() == before
    assert not event_db.with_name(event_db.name + "-journal").exists()
    for connection in connections:
        with pytest.raises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")


def test_expired_budget_is_sanitized(client, event_db, monkeypatch):
    # TestClient/uvicorn startup consumes an indeterminate number of
    # time.monotonic() ticks before the handler runs, so a finite tick
    # sequence cannot reliably exceed the handler's dynamic deadline
    # (now + 0.9). Advance the clock on every call instead; once the
    # handler computes deadline = now + 0.9, the next tick exceeds it.
    counter = [0.0]
    def fake_monotonic():
        counter[0] += 1.0
        return counter[0]
    monkeypatch.setattr(dashboard.time, "monotonic", fake_monotonic)
    response = client.get("/dashboard/monitoring")
    assert response.status_code == 503
    assert response.json() == {"detail": "Dashboard monitoring unavailable"}


def cohort(count=30, value=1.0):
    return pd.DataFrame([
        {"id": index, "engine_id": index, **dict.fromkeys(dashboard._COLUMNS, value)}
        for index in range(1, count + 1)
    ])


@pytest.mark.parametrize("before,now", [(29, 30), (30, 29)])
def test_helper_requires_thirty_distinct_in_both_cohorts(before, now, monkeypatch):
    compare = Mock()
    monkeypatch.setattr(dashboard, "compare_mean_shift", compare)
    result = dashboard.evaluate_shift(cohort(before), cohort(now), reference_kind="synthetic")
    assert result["state"] == "insufficient_samples" and result["items"] == []
    compare.assert_not_called()


@pytest.mark.parametrize("side", ["reference", "current"])
def test_helper_deduplicates_both_cohorts_and_does_not_fall_back(side):
    reference, current = cohort(), cohort()
    duplicate = cohort(1)
    duplicate.loc[0, "id"] = 100
    duplicate.loc[0, dashboard._COLUMNS[0]] = float("nan")
    if side == "reference":
        reference = pd.concat([reference, duplicate], ignore_index=True)
    else:
        current = pd.concat([current, duplicate], ignore_index=True)
    result = dashboard.evaluate_shift(reference, current, reference_kind="synthetic")
    assert result["state"] == "insufficient_samples"
    assert result[f"{side}_distinct_engines"] == 29


def test_helper_same_engine_thirty_rows_is_insufficient():
    reference = cohort()
    reference["engine_id"] = 1
    result = dashboard.evaluate_shift(reference, cohort(), reference_kind="synthetic")
    assert result["reference_distinct_engines"] == 1
    assert result["state"] == "insufficient_samples"


@pytest.mark.parametrize("value,state,unbounded", [(1.0, "no_alert", False), (2.0, "alert", True)])
def test_helper_reuses_comparison_and_serializes_zero_std(client, value, state, unbounded, monkeypatch):
    compare = Mock(wraps=dashboard.compare_mean_shift)
    monkeypatch.setattr(dashboard, "compare_mean_shift", compare)
    result = dashboard.evaluate_shift(cohort(), cohort(value=value), reference_kind="synthetic")
    assert result["state"] == state
    assert result["reference"] == {"kind": "synthetic", "healthy_reference_available": False}
    assert result["threshold"] == 1.0
    compare.assert_called_once()
    assert compare.call_args.kwargs == {"min_samples": 30, "alert_threshold": 1.0}
    for item in result["items"]:
        assert item["unbounded"] is unbounded
        assert item["alert"] is unbounded
        assert item["shift_in_reference_std"] == (None if unbounded else 0.0)
    json.dumps(result, allow_nan=False)


def test_helper_threshold_is_one_reference_std_and_kind_is_explicit():
    reference, current = cohort(), cohort()
    reference[dashboard._COLUMNS] = [[0.0] * len(dashboard._COLUMNS)] * 15 + [
        [2.0] * len(dashboard._COLUMNS)
    ] * 15
    current[dashboard._COLUMNS] = 2.0
    result = dashboard.evaluate_shift(reference, current, reference_kind="verified_healthy_validation")
    assert result["reference"]["healthy_reference_available"] is True
    assert result["state"] == "alert"
    assert all(item["shift_in_reference_std"] == 1.0 and item["alert"] for item in result["items"])
    current[dashboard._COLUMNS] = 1.5
    assert dashboard.evaluate_shift(reference, current, reference_kind="synthetic")["state"] == "no_alert"
    with pytest.raises(ValueError):
        dashboard.evaluate_shift(reference, current, reference_kind="healthy")
