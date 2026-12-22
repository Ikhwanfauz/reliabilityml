"""Read-only dashboard adapters; authentication belongs to the API middleware."""

from contextlib import closing
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sqlite3
import time

from fastapi import APIRouter, HTTPException, Query

from reliabilityml import config, monitoring
from reliabilityml.data import HISTORY_COLUMNS, load_history
from reliabilityml.evaluation_foundation import EXPECTED_FILES
from reliabilityml.evaluation_runner import MODEL_SHA256, TRUST
from reliabilityml.features import SENSORS


router = APIRouter(prefix="/dashboard")
_MAX_SOURCE_BYTES = 8 * 1024 * 1024
_PROVENANCE = "Event source not recorded; not a sensor trajectory"
_UNKNOWN_MODEL = "Artifact identity not recorded"


def _model_metadata():
    trust = json.loads(TRUST.read_text(encoding="utf-8"))
    if (trust["schema_version"] != 1
            or trust["files"]["model.skops"] != MODEL_SHA256):
        raise ValueError("Unapproved metadata")
    return {
        "name": trust["model_name"], "version": trust["model_version"],
        "model_id": trust["model_id"], "sha256": MODEL_SHA256,
    }


def _observed_source():
    value = os.environ.get("RELIABILITYML_FD001_TEST_PATH")
    if not value:
        raise ValueError("Observed source is not configured")
    path = Path(value)
    if not path.is_absolute() or path.name != "test_FD001.txt" or not path.is_file():
        raise ValueError("Invalid observed source")
    with path.open("rb") as stream:
        payload = stream.read(_MAX_SOURCE_BYTES + 1)
    expected = EXPECTED_FILES["test_FD001.txt"]
    digest = hashlib.sha256(payload).hexdigest()
    if len(payload) > _MAX_SOURCE_BYTES or digest != expected["sha256"]:
        raise ValueError("Observed source checksum mismatch")
    # Parse the very same verified bytes, never reopen the source for parsing.
    history = load_history(BytesIO(payload))
    if (list(history.columns) != HISTORY_COLUMNS or len(history) != 13096
            or set(history["unit_id"]) != set(range(1, 101))
            or int(history["cycle"].max()) != 303
            or not history.index.equals(
                history.sort_values(["unit_id", "cycle"]).index
            )):
        raise ValueError("Unexpected official test schema")
    source = {
        "dataset": "NASA C-MAPSS FD001", "partition": "official_test",
        "kind": "simulated/replayed observed data", "sha256": digest,
    }
    return history, source, _model_metadata()


@router.get("/engines")
def engines(limit: int = Query(100, ge=1, le=100), after: int = Query(0, ge=0, le=100)):
    try:
        history, source, model = _observed_source()
        counts = history.groupby("unit_id", sort=True).size()
        ids = [int(engine_id) for engine_id in counts.index if engine_id > after]
        page = ids[:limit]
        return {
            "source": source, "model": model, "sensors": SENSORS,
            "items": [{"engine_id": engine_id, "observed_cycles": int(counts[engine_id])}
                      for engine_id in page],
            "next_after": page[-1] if len(ids) > limit else None,
        }
    except Exception:
        raise HTTPException(503, "Dashboard observed data unavailable") from None


@router.get("/engines/{engine_id}")
def engine_history(engine_id: int, through_cycle: int | None = Query(None, ge=1, le=303)):
    if engine_id not in range(1, 101):
        raise HTTPException(404, "Engine not found")
    try:
        history, source, model = _observed_source()
        observed = history.loc[history["unit_id"] == engine_id]
        endpoint = len(observed) if through_cycle is None else through_cycle
        history_limit = config.get_max_history_size()
    except Exception:
        raise HTTPException(503, "Dashboard observed data unavailable") from None
    if endpoint > len(observed) or endpoint > history_limit:
        raise HTTPException(422, "Invalid observed prefix")
    return {
        "source": source, "model": model, "engine_id": engine_id,
        "observed_cycle": endpoint,
        "history": [
            {"cycle": int(row["cycle"]), "setting_1": float(row["setting_1"]),
             "setting_2": float(row["setting_2"]),
             "sensors": {sensor: float(row[sensor]) for sensor in SENSORS}}
            for _, row in observed.iloc[:endpoint].iterrows()
        ],
    }


@router.get("/events")
def events(
    limit: int = Query(25, ge=1, le=100),
    before_id: int | None = Query(None, gt=0, le=2**63 - 1),
    engine_id: int | None = Query(None, gt=0, le=2**63 - 1),
):
    try:
        path = config.get_v2_db_path()
        if not path.is_file():
            raise ValueError("Storage must already exist")
        model = _model_metadata()
        approved_uri = f"models:/{model['name']}/{model['version']}"
        deadline = time.monotonic() + 1.0
        with closing(sqlite3.connect(
            path.as_uri() + "?mode=ro", uri=True, timeout=1.0, isolation_level=None,
        )) as connection:
            connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            connection.execute("PRAGMA query_only = ON")
            connection.execute("BEGIN")
            if (connection.execute("PRAGMA application_id").fetchone()[0]
                    != monitoring._APPLICATION_ID
                    or connection.execute("PRAGMA user_version").fetchone()[0]
                    not in (1, monitoring._SCHEMA_VERSION)):
                raise ValueError("Unknown storage")
            if connection.execute("PRAGMA journal_mode").fetchone()[0].lower() != "delete":
                raise ValueError("Unsupported journal mode")
            # Ownership is checked first so this helper cannot initialize a database.
            version = monitoring._verify_or_initialize(connection)
            provenance_column = ("CASE WHEN length(CAST(provenance_json AS BLOB)) <= 8192 "
                                 "THEN provenance_json END" if version == 2 else "NULL")
            clauses, parameters = [], []
            if before_id is not None:
                clauses.append("id < ?")
                parameters.append(before_id)
            if engine_id is not None:
                clauses.append("engine_id = ?")
                parameters.append(engine_id)
            where = " WHERE " + " AND ".join(clauses) if clauses else ""
            rows = connection.execute(
                "SELECT id, CASE WHEN length(recorded_at_utc) <= 64 THEN recorded_at_utc END, "
                "CASE WHEN typeof(engine_id) = 'integer' THEN engine_id END, "
                "CASE WHEN typeof(observed_cycle) = 'integer' THEN observed_cycle END, "
                "CASE WHEN typeof(predicted_rul_cycles) IN ('integer', 'real') "
                "THEN predicted_rul_cycles END, "
                "CASE WHEN length(model_uri) <= 256 THEN model_uri END, "
                + provenance_column + " "
                "FROM prediction_events" + where + " ORDER BY id DESC LIMIT ?",
                [*parameters, limit + 1],
            ).fetchall()
            if time.monotonic() >= deadline:
                raise ValueError("Read budget exceeded")
        items = []
        from reliabilityml.monitoring_contract import eligible_provenance
        for event_id, recorded_at, unit, cycle, prediction, uri, raw_provenance in rows[:limit]:
            provenance = eligible_provenance(raw_provenance)
            try:
                timestamp = datetime.fromisoformat(recorded_at)
                if timestamp.utcoffset() != timezone.utc.utcoffset(timestamp):
                    raise ValueError("Not UTC")
                recorded_at = timestamp.astimezone(timezone.utc).isoformat()
            except (ValueError, TypeError, OverflowError):
                recorded_at = None
            items.append({
                "event_id": event_id, "recorded_at_utc": recorded_at,
                "engine_id": unit if type(unit) is int and unit > 0 else None,
                "observed_cycle": cycle if type(cycle) is int and cycle > 0 else None,
                "predicted_rul_cycles": prediction if isinstance(prediction, (int, float))
                and math.isfinite(prediction) else None,
                "model_reference": approved_uri if provenance else _UNKNOWN_MODEL,
                "model_sha256": provenance["model_identity"]["sha256"] if provenance else None,
                "event_schema_version": 2 if provenance else 1,
                "monitoring_run_id": provenance["monitoring_run_id"] if provenance else None,
                "provenance": ("Verified loaded artifact; source origin requires replay validation"
                               if provenance else "Legacy or unverified artifact identity. " + _PROVENANCE),
            })
        return {"items": items, "next_before_id": items[-1]["event_id"]
                if len(rows) > limit else None}
    except Exception:
        raise HTTPException(503, "Dashboard events unavailable") from None
