import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from reliabilityml import config


_APPLICATION_ID = 0x524D4C32
_SCHEMA_VERSION = 1
_CREATE_EVENTS = """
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
_EVENT_COLUMNS = [
    (0, "id", "INTEGER", 0, None, 1),
    (1, "recorded_at_utc", "TEXT", 1, None, 0),
    (2, "engine_id", "INTEGER", 1, None, 0),
    (3, "observed_cycle", "INTEGER", 1, None, 0),
    (4, "predicted_rul_cycles", "REAL", 1, None, 0),
    (5, "model_uri", "TEXT", 1, None, 0),
    (6, "endpoint_inputs_json", "TEXT", 1, None, 0),
]


def _verify_or_initialize(connection: sqlite3.Connection) -> None:
    application_id = connection.execute("PRAGMA application_id").fetchone()[0]
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    objects = connection.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_schema ORDER BY type, name"
    ).fetchall()

    if application_id == 0 and version == 0 and not objects:
        connection.execute(_CREATE_EVENTS)
        connection.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
        connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
        return

    if application_id != _APPLICATION_ID or version != _SCHEMA_VERSION:
        raise ValueError("Storage ownership or schema version is not supported")

    if len(objects) != 1 or objects[0][:3] != (
        "table", "prediction_events", "prediction_events"
    ):
        raise ValueError("Unexpected storage schema")
    columns = connection.execute("PRAGMA table_info(prediction_events)").fetchall()
    # table_info alone does not expose triggers, CHECK constraints or table options.
    if columns != _EVENT_COLUMNS or " ".join(objects[0][3].split()).upper() != (
        " ".join(_CREATE_EVENTS.split()).upper()
    ):
        raise ValueError("Unexpected prediction_events schema")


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
            _verify_or_initialize(connection)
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
) -> None:
    inputs_json = json.dumps(endpoint_inputs, sort_keys=True, allow_nan=False)
    recorded_at = datetime.now(timezone.utc).isoformat()

    with _storage_transaction(db_path) as connection:
        connection.execute(
            """
            INSERT INTO prediction_events (
                recorded_at_utc, engine_id, observed_cycle,
                predicted_rul_cycles, model_uri, endpoint_inputs_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                recorded_at,
                engine_id,
                observed_cycle,
                predicted_rul_cycles,
                model_uri,
                inputs_json,
            ),
        )
