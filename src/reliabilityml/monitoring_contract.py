"""Versioned descriptive reference/event contracts, not health attestations."""

import hashlib
import json
import math
import os
import re

import pandas as pd

from reliabilityml.drift import compare_mean_shift
from reliabilityml.evaluation_foundation import EXPECTED_FILES
from reliabilityml.evaluation_runner import MODEL_SHA256, TRUST
from reliabilityml.features import SENSORS

COLUMNS = ["setting_1", "setting_2", *SENSORS, "predicted_rul_cycles"]


def _finite_frame(frame):
    if not all(type(value) in (int, float) and math.isfinite(value)
               for column in COLUMNS for value in frame[column].tolist()):
        raise ValueError("Monitoring values must be finite numeric observations")


def approved_identity():
    manifest = json.loads(TRUST.read_text(encoding="utf-8"))
    if manifest["files"]["model.skops"] != MODEL_SHA256:
        raise ValueError("Unapproved monitoring identity")
    return {key: manifest[key] for key in ("model_name", "model_version", "model_id", "run_id")} | {"sha256": MODEL_SHA256}


def validate_event_provenance(value):
    if (not isinstance(value, dict) or set(value) != {
        "schema_version", "model_identity", "artifact_verified", "monitoring_run_id", "source_sha256",
    } or value["schema_version"] != 2 or type(value["schema_version"]) is not int
            or value["model_identity"] != approved_identity() or value["artifact_verified"] is not True):
        raise ValueError("Invalid event provenance")
    run = value["monitoring_run_id"]
    if run is not None and (not isinstance(run, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run) is None):
        raise ValueError("Invalid monitoring run identity")
    source = value["source_sha256"]
    if source is not None and (source != EXPECTED_FILES["test_FD001.txt"]["sha256"] or run is None):
        raise ValueError("Invalid replay source declaration")
    return value


def event_provenance(identity):
    if identity is None:
        return None
    return validate_event_provenance({
        "schema_version": 2, "model_identity": identity, "artifact_verified": True,
        "monitoring_run_id": os.environ.get("RELIABILITYML_MONITORING_RUN_ID"),
        "source_sha256": os.environ.get("RELIABILITYML_MONITORING_SOURCE_SHA256"),
    })


def eligible_provenance(payload):
    if payload is None:
        return None
    try:
        return validate_event_provenance(json.loads(payload))
    except (TypeError, ValueError, RecursionError):
        return None


def reference_contract(frame, *, run_id, source_sha256, selection):
    if (source_sha256 != EXPECTED_FILES["test_FD001.txt"]["sha256"]
            or not isinstance(run_id, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run_id) is None
            or not isinstance(selection, str) or not 1 <= len(selection) <= 512):
        raise ValueError("Invalid reference source, selection or run identity")
    _finite_frame(frame)
    ids = frame["engine_id"].tolist()
    if (len(ids) != len(set(ids)) or not all(type(unit) is int and unit > 0 for unit in ids)
            or len(ids) < 30 or list(frame.columns) != ["engine_id", *COLUMNS]
            or not all(math.isfinite(float(value)) for value in frame[COLUMNS].to_numpy().flat)):
        raise ValueError("Invalid reference cohort or feature contract")
    metadata = {
        "schema_version": 1, "monitoring_run_id": run_id,
        "source": {"dataset": "FD001", "partition": "official_test", "sha256": source_sha256,
                   "kind": "engine_disjoint_observed_replay_not_verified_healthy"},
        "engine_ids": sorted(ids), "columns": COLUMNS, "model_identity": approved_identity(),
        "selection": selection, "minimum_distinct_engines": 30, "threshold": 1.0,
        "healthy_reference_available": False,
    }
    payload = {"metadata": metadata, "rows": frame.to_dict(orient="records")}
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return payload


def evaluate_reference(reference, current, *, monitoring_run_id):
    if reference is None:
        return {"state": "reference_unavailable", "items": []}
    payload = {key: reference[key] for key in ("metadata", "rows")}
    actual = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
    metadata = reference["metadata"]
    if (actual != reference.get("sha256") or metadata["schema_version"] != 1
            or metadata["model_identity"] != approved_identity() or metadata["columns"] != COLUMNS
            or metadata["source"] != {"dataset": "FD001", "partition": "official_test",
                                      "sha256": EXPECTED_FILES["test_FD001.txt"]["sha256"],
                                      "kind": "engine_disjoint_observed_replay_not_verified_healthy"}
            or metadata["minimum_distinct_engines"] != 30 or metadata["threshold"] != 1.0
            or metadata["monitoring_run_id"] != monitoring_run_id
            or metadata["healthy_reference_available"] is not False):
        raise ValueError("Reference version, digest or identity mismatch")
    if not all(set(row) == {"engine_id", *COLUMNS} for row in reference["rows"]):
        raise ValueError("Reference row schema mismatch")
    before = pd.DataFrame(reference["rows"], columns=["engine_id", *COLUMNS])
    if list(before.columns) != ["engine_id", *COLUMNS] or list(current.columns) != list(before.columns):
        raise ValueError("Monitoring columns or order mismatch")
    for frame in (before, current):
        _finite_frame(frame)
        ids = frame["engine_id"].tolist()
        if len(ids) != len(set(ids)) or not all(type(unit) is int and unit > 0 for unit in ids):
            raise ValueError("Duplicate or invalid engine identities")
    if sorted(before["engine_id"].tolist()) != metadata["engine_ids"]:
        raise ValueError("Reference engine list mismatch")
    overlap = set(before.engine_id) & set(current.engine_id)
    if overlap:
        raise ValueError("Reference and current engines overlap")
    counts = {"reference_count": len(before), "current_count": len(current), "overlap_count": 0}
    if min(len(before), len(current)) < 30:
        return {"state": "insufficient_samples", "items": [], **counts}
    report = compare_mean_shift(before, current, COLUMNS, min_samples=30, alert_threshold=1.0)
    for item in report:
        item["unbounded"] = math.isinf(item["shift_in_reference_std"])
        for name in ("reference_mean", "current_mean", "shift_in_reference_std"):
            if not math.isfinite(item[name]):
                item[name] = None
    return {"state": "alert" if any(item["alert"] for item in report) else "no_alert", "items": report, **counts}
