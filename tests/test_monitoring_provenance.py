import json
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from types import ModuleType

import pytest

from reliabilityml import monitoring


@pytest.fixture
def storage_path():
    workspace = Path(__file__).resolve().parents[1]
    temp_root = Path(tempfile.gettempdir()).resolve()
    assert not temp_root.is_relative_to(workspace)
    with tempfile.TemporaryDirectory(prefix="reliabilityml-provenance-", dir=temp_root) as root:
        yield Path(root) / "events.db"


@pytest.fixture
def provenance_validator(monkeypatch):
    # Isolate storage serialization from the independently maintained event contract.
    module = ModuleType("reliabilityml.monitoring_contract")
    calls = []

    def validate(provenance):
        calls.append(provenance)
        if provenance.get("corrupted"):
            raise ValueError("Corrupted provenance")

    module.validate_event_provenance = validate
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return calls


def create_v1(path, schema=None):
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(schema or monitoring._CREATE_EVENTS_V1)
        connection.execute(f"PRAGMA application_id = {monitoring._APPLICATION_ID}")
        connection.execute("PRAGMA user_version = 1")
        connection.execute(
            "INSERT INTO prediction_events VALUES (?, ?, ?, ?, ?, ?, ?)",
            (19, "legacy timestamp", 7, 31, 42.5, "unknown://legacy-model", "not JSON"),
        )
        connection.commit()


def record(path, **kwargs):
    monitoring.record_prediction(
        path,
        engine_id=8,
        observed_cycle=32,
        predicted_rul_cycles=41.5,
        model_uri="models:/ReliabilityML-FD001-RUL/2",
        endpoint_inputs={"sensor_2": 642.3},
        **kwargs,
    )


def test_exact_v1_migrates_and_preserves_unknown_legacy_rows(storage_path):
    create_v1(storage_path)
    with closing(sqlite3.connect(storage_path)) as connection:
        legacy_row = connection.execute("SELECT * FROM prediction_events").fetchone()

    record(storage_path)
    monitoring.initialize_storage(storage_path)

    with closing(sqlite3.connect(storage_path)) as connection:
        assert monitoring._verify_or_initialize(connection) == 2
        assert connection.execute("PRAGMA user_version").fetchone() == (2,)
        assert connection.execute("PRAGMA table_info(prediction_events)").fetchall() == (
            monitoring._EVENT_COLUMNS
        )
        rows = connection.execute("SELECT * FROM prediction_events ORDER BY id").fetchall()
    assert rows[0] == legacy_row + (None,)
    assert rows[1][0] == 20
    assert rows[1][-1] is None


def test_new_v2_provenance_is_durable(storage_path, provenance_validator):
    provenance = {"source": "verified-test", "metadata": {"run": "scratch"}}
    record(storage_path, provenance=provenance)
    record(storage_path)
    monitoring.initialize_storage(storage_path)

    assert provenance_validator == [provenance]
    with closing(sqlite3.connect(storage_path)) as connection:
        assert monitoring._verify_or_initialize(connection) == monitoring._SCHEMA_VERSION == 2
        sql = connection.execute(
            "SELECT sql FROM sqlite_schema WHERE name = 'prediction_events'"
        ).fetchone()[0]
        assert " ".join(sql.split()) == " ".join(monitoring._CREATE_EVENTS.split())
        rows = connection.execute(
            "SELECT provenance_json FROM prediction_events ORDER BY id"
        ).fetchall()
    assert rows == [(json.dumps(provenance, sort_keys=True, allow_nan=False),), (None,)]
    assert json.loads(rows[0][0]) == provenance


@pytest.mark.parametrize("version", [1, 2])
def test_owned_known_version_verification_is_read_only(storage_path, version):
    if version == 1:
        create_v1(storage_path)
    else:
        monitoring.initialize_storage(storage_path)
    original = storage_path.read_bytes()
    statements = []
    with closing(sqlite3.connect(storage_path.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("PRAGMA query_only = ON")
        connection.set_trace_callback(statements.append)
        assert monitoring._verify_or_initialize(connection) == version
        assert not connection.in_transaction
    assert storage_path.read_bytes() == original
    assert all(
        statement.lstrip().upper().startswith(("SELECT ", "PRAGMA "))
        and "=" not in statement
        for statement in statements
    )


def test_empty_storage_initialization_requires_transaction(storage_path):
    with closing(sqlite3.connect(storage_path, isolation_level=None)) as connection:
        with pytest.raises(ValueError, match="writer transaction"):
            monitoring._verify_or_initialize(connection)
        assert connection.execute("SELECT * FROM sqlite_schema").fetchall() == []
        assert connection.execute("PRAGMA application_id").fetchone() == (0,)
        connection.execute("BEGIN IMMEDIATE")
        assert monitoring._verify_or_initialize(connection) == 2
        connection.rollback()
        assert connection.execute("SELECT * FROM sqlite_schema").fetchall() == []


@pytest.mark.parametrize("failure", ["insert", "commit"])
def test_failed_write_rolls_back_migration(storage_path, monkeypatch, failure):
    create_v1(storage_path)
    original = storage_path.read_bytes()
    connect = sqlite3.connect
    connections = []

    class FailingConnection(sqlite3.Connection):
        successful_commits = 0
        closed = False

        def execute(self, sql, *args, **kwargs):
            result = super().execute(sql, *args, **kwargs)
            if failure == "insert" and sql.lstrip().upper().startswith("INSERT INTO"):
                raise sqlite3.OperationalError("Injected insert failure")
            return result

        def commit(self):
            if failure == "commit":
                raise sqlite3.OperationalError("Injected commit failure")
            super().commit()
            self.successful_commits += 1

        def close(self):
            self.closed = True
            super().close()

    def failing_connect(*args, **kwargs):
        connection = connect(*args, factory=FailingConnection, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(monitoring.sqlite3, "connect", failing_connect)
    with pytest.raises(sqlite3.OperationalError, match="Injected"):
        record(storage_path)
    assert len(connections) == 1
    assert connections[0].successful_commits == 0
    assert connections[0].closed
    assert storage_path.read_bytes() == original
    with closing(connect(storage_path)) as connection:
        assert monitoring._verify_or_initialize(connection) == 1
        assert connection.execute("SELECT count(*) FROM prediction_events").fetchone() == (1,)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(
    "mutation",
    [
        "CREATE TABLE extra (id INTEGER)",
        "CREATE INDEX extra ON prediction_events(engine_id)",
        "CREATE VIEW extra AS SELECT * FROM prediction_events",
        "CREATE TRIGGER extra AFTER INSERT ON prediction_events BEGIN SELECT 1; END",
        "ALTER TABLE prediction_events ADD COLUMN extra TEXT",
        "PRAGMA application_id = 1234",
        "PRAGMA user_version = 3",
    ],
)
def test_invalid_storage_rejected_without_commit(storage_path, monkeypatch, version, mutation):
    if version == 1:
        create_v1(storage_path)
    else:
        monitoring.initialize_storage(storage_path)
    with closing(sqlite3.connect(storage_path)) as connection:
        connection.execute(mutation)
        connection.commit()
    original = storage_path.read_bytes()
    connect = sqlite3.connect

    class NoCommitConnection(sqlite3.Connection):
        def commit(self):
            pytest.fail("Invalid schema reached commit")

    monkeypatch.setattr(
        monitoring.sqlite3,
        "connect",
        lambda *args, **kwargs: connect(*args, factory=NoCommitConnection, **kwargs),
    )
    with pytest.raises(ValueError):
        record(storage_path)
    assert storage_path.read_bytes() == original


@pytest.mark.parametrize(
    "schema",
    [
        monitoring._CREATE_EVENTS.replace(
            "provenance_json TEXT", "provenance_json TEXT NOT NULL"
        ),
        monitoring._CREATE_EVENTS.replace(
            "provenance_json TEXT", "provenance_json TEXT DEFAULT '{}'"
        ),
        monitoring._CREATE_EVENTS.replace(
            "provenance_json TEXT", "provenance_json TEXT CHECK (length(provenance_json) < 8193)"
        ),
        monitoring._CREATE_EVENTS.rstrip() + " STRICT",
        monitoring._CREATE_EVENTS_V1,
    ],
)
def test_v2_sql_drift_rejected(storage_path, schema):
    with closing(sqlite3.connect(storage_path)) as connection:
        connection.execute(schema)
        connection.execute(f"PRAGMA application_id = {monitoring._APPLICATION_ID}")
        connection.execute("PRAGMA user_version = 2")
        connection.commit()
    original = storage_path.read_bytes()
    with pytest.raises(ValueError, match="schema"):
        monitoring.initialize_storage(storage_path)
    assert storage_path.read_bytes() == original


@pytest.mark.parametrize(
    "provenance",
    [
        {"corrupted": True},
        {"value": float("nan")},
        {"value": float("inf")},
        {"value": object()},
        {"payload": "x" * 8192},
        {"payload": "\u00e9" * 4096},
        [],
        "not a dictionary",
    ],
)
@pytest.mark.parametrize("existing_v1", [False, True])
def test_corrupted_provenance_never_opens_writer(
    storage_path, monkeypatch, provenance_validator, provenance, existing_v1
):
    if existing_v1:
        create_v1(storage_path)
    original = storage_path.read_bytes() if existing_v1 else None

    def unexpected_connect(*args, **kwargs):
        pytest.fail("Invalid provenance opened a writer")

    monkeypatch.setattr(monitoring.sqlite3, "connect", unexpected_connect)
    with pytest.raises((ValueError, TypeError)):
        record(storage_path, provenance=provenance)
    if existing_v1:
        assert storage_path.read_bytes() == original
    else:
        assert not storage_path.exists()


def test_provenance_size_boundary(storage_path, provenance_validator):
    overhead = len(json.dumps({"payload": ""}, sort_keys=True).encode("utf-8"))
    provenance = {"payload": "x" * (8192 - overhead)}
    record(storage_path, provenance=provenance)
    with closing(sqlite3.connect(storage_path)) as connection:
        stored = connection.execute("SELECT provenance_json FROM prediction_events").fetchone()[0]
    assert len(stored.encode("utf-8")) == 8192
    assert json.loads(stored) == provenance


def test_legacy_write_does_not_import_provenance_contract(storage_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "reliabilityml.monitoring_contract", None)
    record(storage_path)
    with closing(sqlite3.connect(storage_path)) as connection:
        assert connection.execute("SELECT provenance_json FROM prediction_events").fetchone() == (
            None,
        )
