import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from reliabilityml import evaluation_foundation as foundation
from reliabilityml import evaluation_runner as runner
from reliabilityml.features import BASE_FEATURES, build_std_features


def synthetic_history():
    rows = []
    for engine in range(1, 101):
        for cycle in range(1, 33):
            row = {name: float(engine + cycle) for name in BASE_FEATURES}
            row.update(engine_id=engine, cycle=cycle, rul=99999, failure_cycle=100000)
            rows.append(row)
    return pd.DataFrame(rows)


def context():
    return {"dataset_partition": "test", "count": 100, "endpoints": [
        {"engine_id": engine, "cycle": 31} for engine in range(1, 101)
    ]}


def test_endpoint_features_never_include_labels_or_future_readings():
    history = synthetic_history()
    keys, features = runner.endpoint_features(history, context())
    assert features.shape == (100, 48)
    assert features["cycle"].tolist() == [31] * 100
    assert keys["engine_id"].tolist() == list(range(1, 101))
    assert not set(features.columns) & {"rul", "failure_cycle", "engine_id"}
    changed = history.copy()
    changed[["rul", "failure_cycle"]] = -1e10
    changed.loc[changed["cycle"] == 32, "sensor_2"] = 1e10
    pd.testing.assert_frame_equal(features, runner.endpoint_features(changed, context())[1])


@pytest.mark.parametrize("kind", ["development", "count", "duplicate", "missing_engine"])
def test_only_exact_official_endpoint_set_is_allowed(kind):
    selected = context()
    if kind == "development":
        selected["dataset_partition"] = "train"
    elif kind == "count":
        selected["count"] = 20
    elif kind == "duplicate":
        selected["endpoints"][1]["engine_id"] = 1
    else:
        selected["endpoints"].pop()
    with pytest.raises(ValueError):
        runner.endpoint_features(synthetic_history(), selected)


@pytest.mark.parametrize("kind", ["wrong_class", "wrong_count", "reordered", "missing_names"])
def test_feature_schema_mismatches_rejected_without_fitting(kind):
    columns = build_std_features(synthetic_history()).columns.tolist()
    model = RandomForestRegressor()
    model.n_features_in_ = 48
    model.feature_names_in_ = np.array(columns)
    if kind == "wrong_class":
        model = Mock()
    elif kind == "wrong_count":
        model.n_features_in_ = 33
    elif kind == "reordered":
        model.feature_names_in_ = np.array(columns[::-1])
    else:
        del model.feature_names_in_
    with pytest.raises(ValueError):
        runner.validate_model_schema(model, columns)


def test_predictions_precede_scoring_labels_and_apply_v1_clipping():
    keys, features = runner.endpoint_features(synthetic_history(), context())
    events = []
    model = Mock()
    def predict(inputs):
        events.append("predict")
        assert inputs is features
        assert "rul" not in inputs
        return np.full(100, -1.0)
    model.predict.side_effect = predict
    def labels():
        events.append("labels")
        return pd.Series(np.ones(100), index=range(1, 101))
    scores, predictions = runner.score_official(model, features, keys, labels)
    assert events == ["predict", "labels"]
    assert scores["count"] == 100
    assert scores["mae"] == scores["rmse"] == 1
    assert scores["mean_signed_error"] == -1
    assert (predictions == 0).all()
    model.fit.assert_not_called()


@pytest.mark.parametrize("predictions", [np.zeros(99), np.zeros((100, 1)), np.full(100, np.nan)])
def test_invalid_predictions_fail_before_scoring_labels(predictions):
    keys, features = runner.endpoint_features(synthetic_history(), context())
    model, labels = Mock(), Mock()
    model.predict.return_value = predictions
    with pytest.raises(ValueError):
        runner.score_official(model, features, keys, labels)
    labels.assert_not_called()


def test_label_key_mismatch_is_rejected():
    keys, features = runner.endpoint_features(synthetic_history(), context())
    model = Mock()
    model.predict.return_value = np.zeros(100)
    with pytest.raises(ValueError, match="alignment"):
        runner.score_official(model, features, keys, lambda: pd.Series(np.ones(100), index=range(100)))


def frozen_copy(tmp_path):
    for name in ("checksums.json", "dataset.json", "splits.json", "endpoints.json"):
        (tmp_path / name).write_bytes((runner.FROZEN / name).read_bytes())


def update_checksum(directory, filename):
    path = directory / "checksums.json"
    checksums = json.loads(path.read_text())
    checksums["files"][filename] = runner.text_hash(directory / filename)
    path.write_text(json.dumps(checksums))


def test_bad_checksum_fails_before_dataset_access(tmp_path, monkeypatch):
    frozen_copy(tmp_path)
    (tmp_path / "splits.json").write_text("{}")
    verify = Mock()
    monkeypatch.setattr(foundation, "verify_fd001", verify)
    with pytest.raises(ValueError, match="checksum"):
        runner.validate_protocol(tmp_path / "absent-raw", tmp_path)
    verify.assert_not_called()


@pytest.mark.parametrize("kind", ["target", "engine_ids", "endpoint", "version"])
def test_self_consistently_rehashed_tampering_fails_closed(tmp_path, monkeypatch, kind):
    frozen_copy(tmp_path)
    dataset = json.loads((tmp_path / "dataset.json").read_text())
    splits = json.loads((tmp_path / "splits.json").read_text())
    endpoints = json.loads((tmp_path / "endpoints.json").read_text())
    baseline_dataset = json.loads(json.dumps({key: value for key, value in dataset.items() if key != "provenance"}))
    monkeypatch.setattr(foundation, "verify_fd001", lambda raw: (baseline_dataset, None, None))
    # JSON round trip copies values before mutating the rehashed files.
    baseline_splits = json.loads(json.dumps(splits))
    baseline_endpoints = json.loads(json.dumps(endpoints))
    monkeypatch.setattr(foundation, "freeze_splits_and_endpoints", lambda train, test: (baseline_splits, baseline_endpoints))
    if kind == "target":
        dataset["target"]["cap"] = 125
        filename, changed = "dataset.json", dataset
    elif kind == "engine_ids":
        splits["training_ids"][0] = splits["validation_ids"][0]
        filename, changed = "splits.json", splits
    elif kind == "endpoint":
        endpoints["contexts"]["official_test"]["endpoints"][0]["cycle"] += 1
        filename, changed = "endpoints.json", endpoints
    else:
        endpoints["schema_version"] = 99
        filename, changed = "endpoints.json", endpoints
    (tmp_path / filename).write_text(json.dumps(changed))
    update_checksum(tmp_path, filename)
    with pytest.raises(ValueError):
        runner.validate_protocol(tmp_path / "absent-raw", tmp_path)


def test_unapproved_or_corrupt_model_fails_closed(tmp_path):
    trust = json.loads(runner.TRUST.read_text())
    for name in trust["files"]:
        (tmp_path / name).write_bytes(b"synthetic corrupt artifact")
    with pytest.raises(ValueError, match="checksum"):
        runner.validate_export(tmp_path)
    trust["files"]["model.skops"] = hashlib.sha256(b"alternate-model").hexdigest()
    with pytest.raises(ValueError, match="identity"):
        runner.validate_export(tmp_path, trust)


def test_protocol_failure_precedes_model_loading(monkeypatch):
    monkeypatch.setattr(runner, "validate_protocol", Mock(side_effect=ValueError("bad protocol")))
    export = Mock()
    monkeypatch.setattr(runner, "validate_export", export)
    with pytest.raises(ValueError, match="bad protocol"):
        runner.evaluate(Path("unused-raw"), Path("unused-model"))
    export.assert_not_called()
