import copy
import hashlib
import json
import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from reliabilityml import monitoring_contract as contract, model_runtime, monitoring


def frame(first=1, count=30, offset=0.0):
    return pd.DataFrame([{"engine_id": engine, **{column: float(engine % 3) + offset for column in contract.COLUMNS}}
                         for engine in range(first, first + count)], columns=["engine_id", *contract.COLUMNS])


def reference():
    return contract.reference_contract(frame(), run_id="test-run", selection="synthetic test only",
                                       source_sha256=contract.EXPECTED_FILES["test_FD001.txt"]["sha256"])


def rehash(value):
    value["sha256"] = hashlib.sha256(json.dumps({key: value[key] for key in ("metadata", "rows")},
                                               sort_keys=True, allow_nan=False).encode()).hexdigest()


def test_disjoint_normal_and_controlled_shift_use_existing_statistic():
    before = reference()
    normal = contract.evaluate_reference(before, frame(31), monitoring_run_id="test-run")
    shifted = contract.evaluate_reference(before, frame(31, offset=3.0), monitoring_run_id="test-run")
    assert normal["state"] == "no_alert" and shifted["state"] == "alert"
    assert normal["overlap_count"] == 0
    assert normal["reference_count"] == normal["current_count"] == 30
    assert len(shifted["items"]) == 18
    assert before["metadata"]["healthy_reference_available"] is False
    assert shifted["items"][0]["shift_in_reference_std"] == pytest.approx(3.0 / (2 / 3)**0.5)


def test_missing_and_insufficient_reference_are_explicit():
    assert contract.evaluate_reference(None, frame(31), monitoring_run_id="test-run")["state"] == "reference_unavailable"
    value = reference()
    assert contract.evaluate_reference(value, frame(31, 29), monitoring_run_id="test-run")["state"] == "insufficient_samples"
    value["rows"] = value["rows"][:29]
    value["metadata"]["engine_ids"] = value["metadata"]["engine_ids"][:29]
    rehash(value)
    assert contract.evaluate_reference(value, frame(31), monitoring_run_id="test-run")["state"] == "insufficient_samples"


@pytest.mark.parametrize("change", ["digest", "version", "identity", "source", "run", "columns", "health", "ids"])
def test_corrupt_or_incompatible_reference_fails_closed(change):
    value = reference()
    if change == "digest":
        value["rows"][0]["sensor_2"] += 1
    else:
        fields = {
            "version": ("schema_version", 99), "identity": ("model_identity", {}),
            "source": ("source", {"sha256": "wrong"}), "run": ("monitoring_run_id", "wrong"),
            "columns": ("columns", []), "health": ("healthy_reference_available", True), "ids": ("engine_ids", []),
        }
        key, replacement = fields[change]
        value["metadata"][key] = replacement
        rehash(value)
    with pytest.raises((ValueError, KeyError)):
        contract.evaluate_reference(value, frame(31), monitoring_run_id="test-run")


@pytest.mark.parametrize("kind", ["duplicate", "overlap", "nan", "bool", "string"])
def test_invalid_current_or_contaminated_cohort_rejected(kind):
    current = frame(31)
    if kind == "duplicate":
        current.loc[1, "engine_id"] = current.loc[0, "engine_id"]
    elif kind == "overlap":
        current.loc[0, "engine_id"] = 1
    else:
        current["sensor_2"] = current["sensor_2"].astype(object)
        current.loc[0, "sensor_2"] = {"nan": float("nan"), "bool": True, "string": "1"}[kind]
    with pytest.raises(ValueError):
        contract.evaluate_reference(reference(), current, monitoring_run_id="test-run")


def test_reference_survives_sorted_json_roundtrip():
    value = json.loads(json.dumps(reference(), sort_keys=True))
    assert contract.evaluate_reference(value, frame(31), monitoring_run_id="test-run")["state"] == "no_alert"


def test_loaded_identity_does_not_follow_mutated_configuration(monkeypatch):
    model = object()
    monkeypatch.setenv("RELIABILITYML_MODEL_URI", "first-local-export")
    monkeypatch.setattr(model_runtime, "local_export", lambda uri: uri)
    monkeypatch.setattr(model_runtime, "load_trusted_model", lambda directory: model)
    model_runtime.get_model.cache_clear()
    try:
        assert model_runtime.get_model() is model
        monkeypatch.setenv("RELIABILITYML_MODEL_URI", "models:/wrong/999")
        assert model_runtime.loaded_model_identity(model) == contract.approved_identity()
        assert model_runtime.loaded_model_identity(object()) is None
    finally:
        model_runtime.get_model.cache_clear()


def test_provenance_is_validated_and_legacy_remains_unknown(monkeypatch):
    monkeypatch.delenv("RELIABILITYML_MONITORING_RUN_ID", raising=False)
    monkeypatch.delenv("RELIABILITYML_MONITORING_SOURCE_SHA256", raising=False)
    value = contract.event_provenance(contract.approved_identity())
    assert contract.eligible_provenance(json.dumps(value)) == value
    assert contract.eligible_provenance(None) is None
    changed = copy.deepcopy(value)
    changed["model_identity"]["sha256"] = "wrong"
    assert contract.eligible_provenance(json.dumps(changed)) is None
    monkeypatch.setenv("RELIABILITYML_MONITORING_RUN_ID", "invalid/name")
    with pytest.raises(ValueError):
        contract.event_provenance(contract.approved_identity())
