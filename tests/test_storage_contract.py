import json
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

import pytest

from reliabilityml import config, monitoring


APPLICATION_ID = 0x524D4C32
CREATE_EVENTS = """
    CREATE TABLE prediction_events (
        id INTEGER PRIMARY KEY,
        recorded_at_utc TEXT NOT NULL,
        engine_id INTEGER NOT NULL,
        observed_cycle INTEGER NOT NULL,
        predicted_rul_cycles REAL NOT NULL,
        model_uri TEXT NOT NULL,
        endpoint_inputs_json TEXT NOT NULL
    )
"""
EXPECTED_COLUMNS = [
    (0, "id", "INTEGER", 0, None, 1),
    (1, "recorded_at_utc", "TEXT", 1, None, 0),
    (2, "engine_id", "INTEGER", 1, None, 0),
    (3, "observed_cycle", "INTEGER", 1, None, 0),
    (4, "predicted_rul_cycles", "REAL", 1, None, 0),
    (5, "model_uri", "TEXT", 1, None, 0),
    (6, "endpoint_inputs_json", "TEXT", 1, None, 0),
]


@pytest.fixture
def storage_path():
    # Do not use pytest's tmp_path: its base can be configured inside the repo.
    workspace = Path(__file__).resolve().parents[1]
    temp_root = Path(tempfile.gettempdir()).resolve()
    assert not temp_root.is_relative_to(workspace)
    with tempfile.TemporaryDirectory(prefix="reliabilityml-storage-", dir=temp_root) as root:
        yield Path(root) / "events.db"


def record(db_path):
    monitoring.record_prediction(
        db_path,
        engine_id=7,
        observed_cycle=31,
        predicted_rul_cycles=42.5,
        model_uri="models:/ReliabilityML-FD001-RUL/2",
        endpoint_inputs={"sensor_2": 642.3, "setting_1": 0.1},
    )


def test_initialize_storage_is_versioned_and_idempotent(storage_path):
    monitoring.initialize_storage(storage_path)
    original = storage_path.read_bytes()
    monitoring.initialize_storage(storage_path)
    assert storage_path.read_bytes() == original
    with closing(sqlite3.connect(storage_path)) as connection:
        assert connection.execute("PRAGMA application_id").fetchone() == (APPLICATION_ID,)
        assert connection.execute("PRAGMA user_version").fetchone() == (monitoring._SCHEMA_VERSION,)
        assert connection.execute("PRAGMA journal_mode").fetchone() == ("delete",)
        assert connection.execute("PRAGMA table_info(prediction_events)").fetchall() == (
            EXPECTED_COLUMNS + [(7, "provenance_json", "TEXT", 0, None, 0)]
        )
        assert connection.execute("SELECT count(*) FROM prediction_events").fetchone() == (0,)


def test_record_prediction_persists_without_retention(storage_path):
    record(storage_path)
    record(storage_path)
    with closing(sqlite3.connect(storage_path)) as connection:
        rows = connection.execute("SELECT * FROM prediction_events ORDER BY id").fetchall()
    assert len(rows) == 2
    assert [row[0] for row in rows] == [1, 2]
    assert rows[0][1].endswith("+00:00")
    assert rows[0][2:6] == (7, 31, 42.5, "models:/ReliabilityML-FD001-RUL/2")
    assert rows[0][6] == json.dumps({"setting_1": 0.1, "sensor_2": 642.3}, sort_keys=True)


@pytest.mark.parametrize("operation", [monitoring.initialize_storage, record])
@pytest.mark.parametrize(
    "statements",
    [
        ["CREATE TABLE unrelated (value TEXT)"],
        [CREATE_EVENTS],  # The historical unowned V1 table must never be adopted.
        [f"PRAGMA application_id = {APPLICATION_ID}"],
        ["PRAGMA user_version = 1"],
        ["PRAGMA application_id = 1234", "PRAGMA user_version = 1", CREATE_EVENTS],
        [f"PRAGMA application_id = {APPLICATION_ID}", "PRAGMA user_version = 2", CREATE_EVENTS],
        [f"PRAGMA application_id = {APPLICATION_ID}", "PRAGMA user_version = 0", CREATE_EVENTS],
    ],
)
def test_unknown_storage_is_refused_without_mutation(storage_path, statements, operation):
    with closing(sqlite3.connect(storage_path)) as connection:
        for statement in statements:
            connection.execute(statement)
        connection.commit()
    original = storage_path.read_bytes()
    with pytest.raises(ValueError):
        operation(storage_path)
    assert storage_path.read_bytes() == original


@pytest.mark.parametrize("operation", [monitoring.initialize_storage, record])
@pytest.mark.parametrize(
    "mutation",
    [
        "CREATE TABLE unexpected (id INTEGER)",
        "CREATE INDEX unexpected ON prediction_events(engine_id)",
        "CREATE VIEW unexpected AS SELECT * FROM prediction_events",
        "CREATE TRIGGER unexpected AFTER INSERT ON prediction_events BEGIN SELECT 1; END",
        "ALTER TABLE prediction_events ADD COLUMN unexpected TEXT",
        "DROP TABLE prediction_events",
    ],
)
def test_owned_unexpected_objects_are_refused_without_mutation(storage_path, mutation, operation):
    monitoring.initialize_storage(storage_path)
    with closing(sqlite3.connect(storage_path)) as connection:
        connection.execute(mutation)
        connection.commit()
    original = storage_path.read_bytes()
    with pytest.raises(ValueError):
        operation(storage_path)
    assert storage_path.read_bytes() == original


@pytest.mark.parametrize(
    "schema",
    [
        CREATE_EVENTS.replace("engine_id INTEGER", "engine_id TEXT"),
        CREATE_EVENTS.replace("engine_id INTEGER NOT NULL", "engine_id INTEGER"),
        CREATE_EVENTS.replace("engine_id INTEGER NOT NULL", "engine_id INTEGER NOT NULL DEFAULT 0"),
        CREATE_EVENTS.replace("id INTEGER PRIMARY KEY", "id INTEGER"),
        CREATE_EVENTS.replace("engine_id", "other_id"),
        CREATE_EVENTS.replace("model_uri TEXT NOT NULL", "model_uri TEXT NOT NULL CHECK (length(model_uri) > 0)"),
        CREATE_EVENTS.rstrip() + " STRICT",
    ],
)
def test_owned_column_or_table_drift_is_refused(storage_path, schema):
    with closing(sqlite3.connect(storage_path)) as connection:
        connection.execute(schema)
        connection.execute(f"PRAGMA application_id = {APPLICATION_ID}")
        connection.execute("PRAGMA user_version = 1")
        connection.commit()
    original = storage_path.read_bytes()
    with pytest.raises(ValueError):
        record(storage_path)
    assert storage_path.read_bytes() == original


@pytest.mark.parametrize("operation", [monitoring.initialize_storage, record])
def test_path_validation_precedes_connection(storage_path, monkeypatch, operation):
    def reject_path(value):
        assert value == storage_path
        raise ValueError("Rejected path")

    def unexpected_connect(*args, **kwargs):
        pytest.fail("Connection attempted before path validation")

    monkeypatch.setattr(config, "validate_v2_db_path", reject_path)
    monkeypatch.setattr(monitoring.sqlite3, "connect", unexpected_connect)
    with pytest.raises(ValueError, match="Rejected path"):
        operation(storage_path)
    assert not storage_path.exists()


@pytest.mark.parametrize("failure", [None, "ddl", "version", "insert", "commit", "journal"])
def test_connections_closed_and_failed_transactions_rolled_back(storage_path, monkeypatch, failure):
    original_connect = sqlite3.connect
    connections = []

    class TrackedConnection(sqlite3.Connection):
        closed = False
        synchronous_at_begin = None

        def execute(self, sql, *args, **kwargs):
            normalized = " ".join(sql.split()).upper()
            if normalized == "BEGIN IMMEDIATE":
                self.synchronous_at_begin = super().execute("PRAGMA synchronous").fetchone()[0]
            if failure == "ddl" and normalized.startswith("CREATE TABLE"):
                super().execute(sql, *args, **kwargs)
                raise sqlite3.OperationalError("Injected DDL failure")
            if failure == "version" and normalized.startswith("PRAGMA USER_VERSION ="):
                raise sqlite3.OperationalError("Injected version failure")
            if failure == "insert" and normalized.startswith("INSERT INTO"):
                super().execute(sql, *args, **kwargs)
                raise sqlite3.OperationalError("Injected insert failure")
            if failure == "journal" and normalized == "PRAGMA JOURNAL_MODE":
                raise sqlite3.OperationalError("Injected journal failure")
            return super().execute(sql, *args, **kwargs)

        def commit(self):
            if failure == "commit":
                raise sqlite3.OperationalError("Injected commit failure")
            return super().commit()

        def close(self):
            self.closed = True
            return super().close()

    def tracked_connect(*args, **kwargs):
        assert kwargs["timeout"] == 1.0
        assert kwargs["isolation_level"] is None
        connection = original_connect(*args, factory=TrackedConnection, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(monitoring.sqlite3, "connect", tracked_connect)
    if failure:
        with pytest.raises(sqlite3.OperationalError, match="Injected"):
            record(storage_path)
    else:
        record(storage_path)
    assert len(connections) == 1
    assert connections[0].closed
    if failure != "journal":
        assert connections[0].synchronous_at_begin == 2  # FULL
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connections[0].execute("SELECT 1")
    if failure:
        with closing(original_connect(storage_path)) as connection:
            assert connection.execute("PRAGMA application_id").fetchone() == (0,)
            assert connection.execute("PRAGMA user_version").fetchone() == (0,)
            assert connection.execute("SELECT name FROM sqlite_schema").fetchall() == []


def test_readiness_connection_is_closed(storage_path, monkeypatch):
    original_connect = sqlite3.connect
    connections = []

    def tracked_connect(*args, **kwargs):
        connection = original_connect(*args, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(monitoring.sqlite3, "connect", tracked_connect)
    monitoring.initialize_storage(storage_path)
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connections[0].execute("SELECT 1")


@pytest.mark.parametrize("operation", [monitoring.initialize_storage, record])
def test_wal_is_refused_without_changing_journal_mode(storage_path, operation):
    monitoring.initialize_storage(storage_path)
    with closing(sqlite3.connect(storage_path)) as connection:
        assert connection.execute("PRAGMA journal_mode = WAL").fetchone() == ("wal",)
    original = storage_path.read_bytes()
    with pytest.raises(ValueError, match="DELETE journal"):
        operation(storage_path)
    assert storage_path.read_bytes() == original
    with closing(sqlite3.connect(storage_path)) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert connection.execute("SELECT count(*) FROM prediction_events").fetchone() == (0,)


@pytest.mark.parametrize("operation", [monitoring.initialize_storage, record])
def test_locked_storage_fails_with_bounded_wait(storage_path, operation):
    monitoring.initialize_storage(storage_path)
    with closing(sqlite3.connect(storage_path, isolation_level=None)) as connection:
        connection.execute("BEGIN EXCLUSIVE")
        try:
            started = time.monotonic()
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                operation(storage_path)
            assert time.monotonic() - started < 2.5
        finally:
            connection.rollback()
