"""Bounded descriptive monitoring; authentication is owned by the parent API."""

from contextlib import closing
from datetime import datetime, timezone
import json
import math
import sqlite3
import time

from fastapi import APIRouter
from fastapi.responses import JSONResponse
import pandas as pd

from reliabilityml import config, monitoring
from reliabilityml.drift import compare_mean_shift
from reliabilityml.features import SENSORS
from reliabilityml.monitoring_contract import eligible_provenance


router = APIRouter(prefix="/dashboard")
_MODEL_URI = "models:/ReliabilityML-FD001-RUL/2"
_INPUTS = ["setting_1", "setting_2", *SENSORS]
_COLUMNS = [*_INPUTS, "predicted_rul_cycles"]
_MINIMUM = 30
_SCAN_LIMIT = 1000
_REFERENCE_MESSAGE = "No approved verified healthy-reference population is configured"


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _utc(value):
    try:
        stamp = datetime.fromisoformat(value)
        if stamp.utcoffset() == timezone.utc.utcoffset(stamp):
            return stamp.astimezone(timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def summarize_current(records):
    """Summarize at most 1000 event dicts, selecting latest IDs before validation.

    Unknown/invalid counters cover selected events (invalid engine IDs count
    individually), not superseded events. Freshness is latest eligible UTC time.
    """
    records = list(records)
    scanned = sorted(records[:_SCAN_LIMIT], key=lambda row: row["id"], reverse=True)
    seen, eligible = set(), []
    unknown = invalid = 0
    for row in scanned:
        engine = row["engine_id"]
        if type(engine) is not int or engine <= 0:
            invalid += 1
            continue
        if engine in seen:
            continue
        # A newer invalid or unknown-model event must suppress older valid ones.
        seen.add(engine)
        if eligible_provenance(row.get("provenance_json")) is None:
            unknown += 1
            continue
        try:
            inputs = json.loads(row["endpoint_inputs_json"])
            if (not isinstance(inputs, dict) or set(inputs) != set(_INPUTS)
                    or not all(_finite(value) for value in inputs.values())
                    or not _finite(row["predicted_rul_cycles"])):
                raise ValueError("Invalid endpoint values")
        except (TypeError, ValueError, OverflowError, RecursionError):
            invalid += 1
            continue
        eligible.append(row)
    stamps = [stamp for row in eligible if (stamp := _utc(row["recorded_at_utc"]))]
    count = len(eligible)
    return {
        "status": "available",
        "reference": {"status": "unavailable", "healthy_reference_available": False,
                      "message": _REFERENCE_MESSAGE},
        "current": {
            "eligible_distinct_engines": count, "minimum_distinct_engines": _MINIMUM,
            "scan_limit": _SCAN_LIMIT, "scanned_rows": len(scanned),
            "scan_truncated": len(records) > _SCAN_LIMIT,
            "unknown_model_rows": unknown, "invalid_rows": invalid,
            "selection": "latest event id per engine within bounded scan",
            "freshness_utc": max(stamps) if stamps else None,
        },
        "drift": {
            "state": "insufficient_samples" if count < _MINIMUM else "reference_unavailable",
            "items": [],
            "message": ("At least 30 distinct eligible engines are required; "
                        + _REFERENCE_MESSAGE if count < _MINIMUM else _REFERENCE_MESSAGE),
        },
        "limits": [
            "Dataset provenance is unknown outside validated replay; legacy events lack verified artifact identity; endpoint inputs are not sensor trajectories.",
            "Descriptive drift is not prediction accuracy, fault detection, or a health classification.",
        ],
        "threshold": 1.0,
    }


def evaluate_shift(reference, current, *, reference_kind):
    """Pure future-reference adapter, never called by the production endpoint.

    Callers must explicitly identify synthetic fixtures or an independently
    verified healthy-validation cohort; this function cannot attest provenance.
    Both frames require event id, engine_id and all monitored columns.
    """
    if reference_kind not in ("synthetic", "verified_healthy_validation"):
        raise ValueError("An explicit reference kind is required")
    cohorts = []
    for frame in (reference, current):
        if not {"id", "engine_id", *_COLUMNS}.issubset(frame.columns):
            raise ValueError("Missing monitoring columns or event identity")
        if not frame["id"].map(lambda value: _finite(value) and value > 0 and int(value) == value).all():
            raise ValueError("Invalid event IDs")
        latest = frame.sort_values("id", ascending=False).drop_duplicates("engine_id")
        valid = latest["engine_id"].map(
            lambda value: _finite(value) and value > 0 and int(value) == value
        )
        for column in _COLUMNS:
            valid &= latest[column].map(_finite)
        cohorts.append(latest.loc[valid])
    before, now = cohorts
    result = {
        "reference": {"kind": reference_kind,
                      "healthy_reference_available": reference_kind == "verified_healthy_validation"},
        "reference_distinct_engines": len(before), "current_distinct_engines": len(now),
        "threshold": 1.0, "state": "insufficient_samples", "items": [],
        "message": "Descriptive mean shifts only; not accuracy, faults, or health classifications.",
    }
    if min(len(before), len(now)) < _MINIMUM:
        return result
    items = compare_mean_shift(before, now, _COLUMNS, min_samples=_MINIMUM, alert_threshold=1.0)
    for item in items:
        shift = item["shift_in_reference_std"]
        item["unbounded"] = math.isinf(shift)
        # Protect JSON serialization even if finite inputs overflow a mean/std.
        for key in ("reference_mean", "current_mean", "shift_in_reference_std"):
            if not math.isfinite(item[key]):
                item[key] = None
    result.update(state="alert" if any(item["alert"] for item in items) else "no_alert", items=items)
    return result


@router.get("/monitoring")
def monitoring_summary():
    try:
        path = config.get_v2_db_path()
        if not path.is_file():
            raise ValueError("Storage must already exist")
        deadline = time.monotonic() + 0.9
        if time.monotonic() >= deadline:
            raise ValueError("Read budget exceeded")
        with closing(sqlite3.connect(
            path.as_uri() + "?mode=ro", uri=True, timeout=0.1, isolation_level=None,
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
            version = monitoring._verify_or_initialize(connection)
            provenance_column = ("CASE WHEN length(CAST(provenance_json AS BLOB)) <= 8192 "
                                 "THEN provenance_json END" if version == 2 else "NULL")
            cursor = connection.execute(
                "SELECT id, "
                "CASE WHEN typeof(engine_id) = 'integer' THEN engine_id END AS engine_id, "
                "CASE WHEN typeof(predicted_rul_cycles) IN ('integer', 'real') "
                "THEN predicted_rul_cycles END AS predicted_rul_cycles, "
                "CASE WHEN typeof(recorded_at_utc) = 'text' "
                "AND length(CAST(recorded_at_utc AS BLOB)) <= 64 THEN recorded_at_utc END AS recorded_at_utc, "
                "CASE WHEN typeof(model_uri) = 'text' "
                "AND length(CAST(model_uri AS BLOB)) <= 256 THEN model_uri END AS model_uri, "
                "CASE WHEN typeof(endpoint_inputs_json) = 'text' "
                "AND length(CAST(endpoint_inputs_json AS BLOB)) <= 8192 "
                "THEN endpoint_inputs_json END AS endpoint_inputs_json, "
                + provenance_column + " AS provenance_json "
                "FROM prediction_events ORDER BY id DESC LIMIT ?", (_SCAN_LIMIT + 1,),
            )
            names = [column[0] for column in cursor.description]
            records = [dict(zip(names, row)) for row in cursor.fetchall()]
            if time.monotonic() >= deadline:
                raise ValueError("Read budget exceeded")
        result = summarize_current(records)
        if time.monotonic() >= deadline:
            raise ValueError("Read budget exceeded")
        return result
    except Exception:
        return JSONResponse(status_code=503, content={"detail": "Dashboard monitoring unavailable"})
