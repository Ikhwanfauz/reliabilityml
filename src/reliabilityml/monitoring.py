import json
import re
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from reliabilityml import config


_APPLICATION_ID = 0x524D4C32
_SCHEMA_VERSION = 2
_CREATE_EVENTS_V1 = """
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
_EVENT_COLUMNS_V1 = [
    (0, "id", "INTEGER", 0, None, 1),
    (1, "recorded_at_utc", "TEXT", 1, None, 0),
    (2, "engine_id", "INTEGER", 1, None, 0),
    (3, "observed_cycle", "INTEGER", 1, None, 0),
    (4, "predicted_rul_cycles", "REAL", 1, None, 0),
    (5, "model_uri", "TEXT", 1, None, 0),
    (6, "endpoint_inputs_json", "TEXT", 1, None, 0),
]
_CREATE_EVENTS = _CREATE_EVENTS_V1.replace(
    "endpoint_inputs_json TEXT NOT NULL",
    "endpoint_inputs_json TEXT NOT NULL,\n        provenance_json TEXT",
)
_EVENT_COLUMNS = _EVENT_COLUMNS_V1 + [(7, "provenance_json", "TEXT", 0, None, 0)]


def _verify_or_initialize(connection: sqlite3.Connection) -> int:
    application_id = connection.execute("PRAGMA application_id").fetchone()[0]
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    objects = connection.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_schema ORDER BY type, name"
    ).fetchall()

    if application_id == 0 and version == 0 and not objects:
        if not connection.in_transaction:
            raise ValueError("Storage initialization requires a writer transaction")
        connection.execute(_CREATE_EVENTS)
        connection.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
        connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
        return _SCHEMA_VERSION

    if application_id != _APPLICATION_ID or version not in (1, _SCHEMA_VERSION):
        raise ValueError("Storage ownership or schema version is not supported")

    if len(objects) != 1 or objects[0][:3] != (
        "table", "prediction_events", "prediction_events"
    ):
        raise ValueError("Unexpected storage schema")
    columns = connection.execute("PRAGMA table_info(prediction_events)").fetchall()
    # table_info alone does not expose triggers, CHECK constraints or table options.
    expected_columns = _EVENT_COLUMNS_V1 if version == 1 else _EVENT_COLUMNS
    expected_sql = _CREATE_EVENTS_V1 if version == 1 else _CREATE_EVENTS
    stored_sql = " ".join(objects[0][3].split()).upper()
    expected_sql = " ".join(expected_sql.split()).upper()
    if version == _SCHEMA_VERSION:
        # ALTER ADD COLUMN places commas/closing parentheses differently from CREATE.
        stored_sql = re.sub(r"\s*([(),])\s*", r"\1", stored_sql)
        expected_sql = re.sub(r"\s*([(),])\s*", r"\1", expected_sql)
    if columns != expected_columns or stored_sql != expected_sql:
        raise ValueError("Unexpected prediction_events schema")
    return version


@contextmanager
def _storage_transaction(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    path = config.validate_v2_db_path(db_path)
    with closing(sqlite3.connect(path, timeout=1.0, isolation_level=None)) as connection:
        try:
            # Read only: never switch an unknown database out of WAL or other modes.
            mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
            if mode.lower() != "delete":
                raise ValueError("Storage requires DELETE journal mode")
            connection.execute("PRAGMA synchronous = FULL")
            connection.execute("BEGIN IMMEDIATE")
            version = _verify_or_initialize(connection)
            if version == 1:
                connection.execute(
                    "ALTER TABLE prediction_events ADD COLUMN provenance_json TEXT"
                )
                connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
                if _verify_or_initialize(connection) != _SCHEMA_VERSION:
                    raise ValueError("Storage migration did not produce schema 2")
            yield connection
            connection.commit()
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise


def initialize_storage(db_path: str | Path) -> None:
    """Initialize or verify dedicated V2 storage for authenticated readiness."""
    with _storage_transaction(db_path):
        pass


def record_prediction(
    db_path: str | Path,
    *,
    engine_id: int,
    observed_cycle: int,
    predicted_rul_cycles: float,
    model_uri: str,
    endpoint_inputs: dict[str, float],
    provenance: dict | None = None,
) -> None:
    inputs_json = json.dumps(endpoint_inputs, sort_keys=True, allow_nan=False)
    provenance_json = None
    if provenance is not None:
        from reliabilityml.monitoring_contract import validate_event_provenance

        if not isinstance(provenance, dict):
            raise ValueError("Event provenance must be a dictionary")
        validate_event_provenance(provenance)
        provenance_json = json.dumps(provenance, sort_keys=True, allow_nan=False)
        if len(provenance_json.encode("utf-8")) > 8192:
            raise ValueError("Event provenance exceeds 8192 bytes")
    recorded_at = datetime.now(timezone.utc).isoformat()

    with _storage_transaction(db_path) as connection:
        connection.execute(
            """
            INSERT INTO prediction_events (
                recorded_at_utc, engine_id, observed_cycle,
                predicted_rul_cycles, model_uri, endpoint_inputs_json, provenance_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                recorded_at,
                engine_id,
                observed_cycle,
                predicted_rul_cycles,
                model_uri,
                inputs_json,
                provenance_json,
            ),
        )
