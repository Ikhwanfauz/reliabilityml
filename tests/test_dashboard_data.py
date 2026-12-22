"""Dashboard contracts using synthetic observations and private temporary storage."""

from contextlib import closing
import hashlib
from io import BytesIO
import sqlite3
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from reliabilityml import api, config, dashboard_data as dashboard, monitoring
from reliabilityml.features import SENSORS


@pytest.fixture
def client(private_service):
    # Parent integration owns mounting the router in production.
    original = list(api.app.router.routes)
    if not any(getattr(route, "path", "") == "/dashboard/engines" for route in original):
        api.app.include_router(dashboard.router)
    try:
        with TestClient(api.app, headers={"X-API-Key": private_service}) as service:
            yield service
    finally:
        api.app.router.routes[:] = original


@pytest.fixture
def observed_source(tmp_path, monkeypatch):
    rows = []
    for unit in range(1, 101):
        count = 303 if unit == 1 else 151 if unit == 100 else 129
        for cycle in range(1, count + 1):
            rows.append(" ".join(map(str, [unit, cycle, 0.1, 0.2, 0.3, *range(1, 22)])))
    payload = ("\n".join(rows) + "\n").encode("ascii")
    path = tmp_path / "test_FD001.txt"
    path.write_bytes(payload)
    monkeypatch.setenv("RELIABILITYML_FD001_TEST_PATH", str(path))
    monkeypatch.setitem(dashboard.EXPECTED_FILES, "test_FD001.txt", {
        **dashboard.EXPECTED_FILES["test_FD001.txt"],
        "sha256": hashlib.sha256(payload).hexdigest(),
    })
    return path


def test_engine_contract_and_pagination(client, observed_source, monkeypatch):
    loader = Mock(side_effect=AssertionError("Must not load a model"))
    monkeypatch.setattr(api, "get_model", loader)
    page = client.get("/dashboard/engines?limit=2").json()
    assert page["items"] == [
        {"engine_id": 1, "observed_cycles": 303},
        {"engine_id": 2, "observed_cycles": 129},
    ]
    assert page["next_after"] == 2
    assert page["sensors"] == SENSORS
    assert page["source"] == {
        "dataset": "NASA C-MAPSS FD001", "partition": "official_test",
        "kind": "simulated/replayed observed data",
        "sha256": hashlib.sha256(observed_source.read_bytes()).hexdigest(),
    }
    assert set(page["model"]) == {"name", "version", "model_id", "sha256"}
    assert page["model"]["sha256"] == dashboard.MODEL_SHA256
    assert client.get("/dashboard/engines?after=99").json()["items"] == [
        {"engine_id": 100, "observed_cycles": 151},
    ]
    assert client.get("/dashboard/engines?after=100").json()["next_after"] is None
    assert len(client.get("/dashboard/engines").json()["items"]) == 100
    loader.assert_not_called()


def test_prefix_is_prediction_observation_shape(client, observed_source, monkeypatch):
    response = client.get("/dashboard/engines/2?through_cycle=3")
    assert response.status_code == 200
    body = response.json()
    assert body["observed_cycle"] == 3
    assert [row["cycle"] for row in body["history"]] == [1, 2, 3]
    for row in body["history"]:
        assert set(row) == {"cycle", "setting_1", "setting_2", "sensors"}
        assert set(row["sensors"]) == set(SENSORS)
        api.Observation.model_validate(row)
    assert len(client.get("/dashboard/engines/1").json()["history"]) == 303
    assert client.get("/dashboard/engines/2?through_cycle=130").status_code == 422
    monkeypatch.setenv("RELIABILITYML_MAX_HISTORY_SIZE", "2")
    assert client.get("/dashboard/engines/2").status_code == 422
    assert client.get("/dashboard/engines/2?through_cycle=2").status_code == 200
    monkeypatch.setenv("RELIABILITYML_MAX_HISTORY_SIZE", "invalid")
    assert client.get("/dashboard/engines/2").status_code == 503


@pytest.mark.parametrize("query", ["limit=0", "limit=101", "after=-1", "after=101", "limit=x"])
def test_engine_query_limits(client, query):
    assert client.get("/dashboard/engines?" + query).status_code == 422


@pytest.mark.parametrize("suffix,status", [
    ("0", 404), ("101", 404), ("-1", 404), ("x", 422),
    ("1?through_cycle=0", 422), ("1?through_cycle=304", 422),
])
def test_engine_ids_and_prefix_limits(client, suffix, status):
    assert client.get("/dashboard/engines/" + suffix).status_code == status


@pytest.mark.parametrize("value", [None, "relative/test_FD001.txt", "", "missing"])
def test_source_requires_explicit_existing_absolute_file(client, monkeypatch, tmp_path, value):
    if value is None:
        monkeypatch.delenv("RELIABILITYML_FD001_TEST_PATH", raising=False)
    else:
        monkeypatch.setenv("RELIABILITYML_FD001_TEST_PATH", str(tmp_path / value) if value == "missing" else value)
    response = client.get("/dashboard/engines")
    assert response.status_code == 503
    assert response.json() == {"detail": "Dashboard observed data unavailable"}


def test_every_request_rechecks_hash_before_parser(client, observed_source, monkeypatch):
    assert client.get("/dashboard/engines").status_code == 200
    observed_source.write_bytes(observed_source.read_bytes() + b"tampered")
    reader = Mock()
    monkeypatch.setattr(dashboard, "load_history", reader)
    assert client.get("/dashboard/engines").status_code == 503
    reader.assert_not_called()


@pytest.mark.parametrize("damage", [
    "columns", "order", "engine_order", "ids", "rows", "nonfinite", "duplicate", "max_cycle",
])
def test_verified_but_invalid_schema_is_rejected(client, observed_source, monkeypatch, damage):
    lines = observed_source.read_text().splitlines()
    if damage == "columns":
        lines[0] += " 1"
    elif damage == "order":
        lines[0], lines[1] = lines[1], lines[0]
    elif damage == "engine_order":
        lines = lines[303:432] + lines[:303] + lines[432:]
    elif damage == "ids":
        lines = ["101 " + line.split(" ", 1)[1] if line.startswith("100 ") else line for line in lines]
    elif damage == "rows":
        lines.pop()
    elif damage == "nonfinite":
        lines[0] = lines[0].replace("0.1", "nan")
    elif damage == "max_cycle":
        moved = lines.pop(302)
        lines.append("100 152 " + moved.split(" ", 2)[2])
    else:
        lines[1] = lines[0]
    payload = ("\n".join(lines) + "\n").encode()
    observed_source.write_bytes(payload)
    monkeypatch.setitem(dashboard.EXPECTED_FILES, "test_FD001.txt", {
        **dashboard.EXPECTED_FILES["test_FD001.txt"], "sha256": hashlib.sha256(payload).hexdigest(),
    })
    assert client.get("/dashboard/engines").status_code == 503


def test_parser_receives_verified_bytes_only(client, observed_source, monkeypatch):
    original = dashboard.load_history
    def parse(stream):
        assert isinstance(stream, BytesIO)
        assert stream.getvalue() == observed_source.read_bytes()
        return original(stream)
    monkeypatch.setattr(dashboard, "load_history", parse)
    assert client.get("/dashboard/engines").status_code == 200


def test_source_size_cap_before_parser(client, observed_source, monkeypatch):
    payload = b" " * (8 * 1024 * 1024 + 1)
    observed_source.write_bytes(payload)
    monkeypatch.setitem(dashboard.EXPECTED_FILES, "test_FD001.txt", {
        **dashboard.EXPECTED_FILES["test_FD001.txt"], "sha256": hashlib.sha256(payload).hexdigest(),
    })
    reader = Mock()
    monkeypatch.setattr(dashboard, "load_history", reader)
    assert client.get("/dashboard/engines").status_code == 503
    reader.assert_not_called()


def test_source_disappearance_is_not_cached(client, observed_source):
    assert client.get("/dashboard/engines").status_code == 200
    observed_source.unlink()
    assert client.get("/dashboard/engines").status_code == 503


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong-key-with-valid-format-00000000"}])
def test_unauthorized_never_calls_readers(client, monkeypatch, headers):
    source, database = Mock(), Mock()
    monkeypatch.setattr(dashboard, "_observed_source", source)
    monkeypatch.setattr(dashboard.sqlite3, "connect", database)
    client.headers.pop("X-API-Key")
    for route in ("/dashboard/engines", "/dashboard/engines/1", "/dashboard/events"):
        assert client.get(route, headers=headers).status_code == 401
    source.assert_not_called()
    database.assert_not_called()


@pytest.fixture
def event_db(private_service):
    path = config.get_v2_db_path()
    monitoring.initialize_storage(path)
    model = dashboard._model_metadata()
    approved = f"models:/{model['name']}/{model['version']}"
    for index, uri in enumerate((approved, "C:/private/model", "file:///secret/export", approved), 1):
        monitoring.record_prediction(
            path, engine_id=1 if index % 2 else 2, observed_cycle=index,
            predicted_rul_cycles=40.5, model_uri=uri,
            endpoint_inputs={"private-history": 123.0},
        )
    return path, approved


def test_events_readonly_keyset_filter_and_redaction(client, event_db):
    path, approved = event_db
    before = path.read_bytes()
    page = client.get("/dashboard/events?limit=2").json()
    assert [item["event_id"] for item in page["items"]] == [4, 3]
    assert page["next_before_id"] == 3
    assert page["items"][0]["model_reference"] == "Artifact identity not recorded"
    assert page["items"][1]["model_reference"] == "Artifact identity not recorded"
    for item in page["items"]:
        assert set(item) == {"event_id", "recorded_at_utc", "engine_id", "observed_cycle",
                             "predicted_rul_cycles", "model_reference", "provenance",
                             "event_schema_version", "model_sha256", "monitoring_run_id"}
        assert "Legacy or unverified" in item["provenance"]
    remaining = client.get("/dashboard/events?limit=2&before_id=3").json()
    assert [item["event_id"] for item in remaining["items"]] == [2, 1]
    assert remaining["next_before_id"] is None
    filtered = client.get("/dashboard/events?engine_id=1&before_id=4").json()
    assert [item["event_id"] for item in filtered["items"]] == [3, 1]
    assert client.get("/dashboard/events?engine_id=999").json() == {"items": [], "next_before_id": None}
    assert "private" not in str(page) + str(remaining)
    assert "secret" not in str(page)
    assert path.read_bytes() == before
    assert not path.with_name(path.name + "-journal").exists()


@pytest.mark.parametrize("query", [
    "limit=0", "limit=101", "before_id=0", "engine_id=-1", "before_id=x",
    "before_id=9223372036854775808", "engine_id=9223372036854775808",
])
def test_event_query_limits(client, query):
    assert client.get("/dashboard/events?" + query).status_code == 422


@pytest.mark.parametrize("schema", ["missing", "empty", "unknown", "altered", "wal"])
def test_events_reject_missing_or_unsupported_storage_without_writes(client, schema):
    path = config.get_v2_db_path()
    if schema in ("altered", "wal"):
        monitoring.initialize_storage(path)
    if schema != "missing":
        with closing(sqlite3.connect(path)) as connection:
            if schema == "unknown":
                connection.execute("CREATE TABLE private (secret TEXT)")
            elif schema == "altered":
                connection.execute("CREATE INDEX extra ON prediction_events(engine_id)")
            elif schema == "wal":
                connection.execute("PRAGMA journal_mode=WAL")
            connection.commit()
    before = path.read_bytes() if path.exists() else None
    response = client.get("/dashboard/events")
    assert response.status_code == 503
    assert response.json() == {"detail": "Dashboard events unavailable"}
    assert (path.read_bytes() if path.exists() else None) == before


def test_events_connection_is_readonly_and_explicitly_closed(client, event_db, monkeypatch):
    connect = sqlite3.connect
    connections = []
    statements = []
    def readonly(location, **kwargs):
        assert location.endswith("?mode=ro")
        assert kwargs["uri"] is True and kwargs["timeout"] == 1.0
        connection = connect(location, **kwargs)
        connection.set_trace_callback(statements.append)
        connections.append(connection)
        return connection
    monkeypatch.setattr(dashboard.sqlite3, "connect", readonly)
    assert client.get("/dashboard/events").status_code == 200
    assert "PRAGMA query_only = ON" in statements
    assert not any("integrity_check" in statement.lower() or "count(" in statement.lower()
                   for statement in statements)
    assert not any(statement.lstrip().upper().startswith(("INSERT", "UPDATE", "CREATE", "DELETE"))
                   for statement in statements)
    for connection in connections:
        with pytest.raises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")


def test_unknown_storage_never_calls_initializing_verifier(client, monkeypatch):
    path = config.get_v2_db_path()
    with closing(sqlite3.connect(path)):
        pass
    verifier = Mock()
    monkeypatch.setattr(monitoring, "_verify_or_initialize", verifier)
    assert client.get("/dashboard/events").status_code == 503
    verifier.assert_not_called()


def test_events_query_only_is_enabled_before_shared_verifier(client, event_db, monkeypatch):
    original = monitoring._verify_or_initialize
    def verify(connection):
        assert connection.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("DELETE FROM prediction_events")
        original(connection)
    monkeypatch.setattr(monitoring, "_verify_or_initialize", verify)
    assert client.get("/dashboard/events").status_code == 200


def test_events_lock_failure_is_sanitized(client, event_db):
    path, _ = event_db
    with closing(sqlite3.connect(path, isolation_level=None)) as connection:
        connection.execute("BEGIN EXCLUSIVE")
        try:
            response = client.get("/dashboard/events")
        finally:
            connection.rollback()
    assert response.status_code == 503
    assert response.json() == {"detail": "Dashboard events unavailable"}


def test_events_sanitize_nonfinite_and_untrusted_text(client, event_db):
    path, _ = event_db
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(
            "UPDATE prediction_events SET predicted_rul_cycles=?, recorded_at_utc=?, model_uri=? WHERE id=4",
            (float("inf"), "private-path", "x" * 10000),
        )
        connection.commit()
    response = client.get("/dashboard/events?limit=1")
    assert response.status_code == 200
    item = response.json()["items"][0]
    assert item["predicted_rul_cycles"] is None
    assert item["recorded_at_utc"] is None
    assert item["model_reference"] == "Artifact identity not recorded"
    assert "private-path" not in response.text
