import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from reliabilityml.baseline import split_engine_ids
from reliabilityml.evaluation import select_observation_rows
from reliabilityml.evaluation_foundation import (
    EXPECTED_FILES,
    align_endpoint_results,
    canonical_sha256,
    endpoint_eligibility,
    freeze_splits_and_endpoints,
    observation_inputs,
    preprocess_partitions,
    truncate_at_endpoints,
    verify_fd001,
)
from reliabilityml.features import (
    BASE_FEATURES, build_features, build_sequence_features, build_std_features,
)
from reliabilityml.windows import build_windows


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "configs/evaluation/fd001-v1"


def make_history(lengths):
    rows = []
    for engine_id, length in lengths.items():
        for cycle in range(1, length + 1):
            row = {name: float(engine_id * 10 + cycle) for name in BASE_FEATURES}
            row.update(engine_id=engine_id, cycle=cycle, rul=length-cycle, failure_cycle=length)
            rows.append(row)
    return pd.DataFrame(rows)


def test_frozen_artifact_checksums_and_portable_provenance():
    checksums = json.loads((FROZEN / "checksums.json").read_text())
    for name, expected in checksums["files"].items():
        assert hashlib.sha256((FROZEN / name).read_text(encoding="ascii").encode("ascii")).hexdigest() == expected
    dataset = json.loads((FROZEN / "dataset.json").read_text())
    assert dataset["target"]["cap"] is None
    assert "not untouched" in dataset["exposure"]
    assert "not an out-of-fold" in dataset["exposure"]
    for filename, spec in EXPECTED_FILES.items():
        for key, value in spec.items():
            assert dataset["files"][filename][key] == value
    assert len(dataset["history_columns"]) == 26
    provenance = dataset["provenance"]
    for name, expected in provenance["source_sha256"].items():
        assert not Path(name).is_absolute()
        assert hashlib.sha256((ROOT / name).read_text(encoding="utf-8").encode()).hexdigest() == expected
    for artifact in FROZEN.glob("*.json"):
        text = artifact.read_text()
        assert "C:\\" not in text and "C:/" not in text and "/Users/" not in text


def test_frozen_outer_split_exact_order_and_fold_coverage():
    splits = json.loads((FROZEN / "splits.json").read_text())
    training, validation = split_engine_ids(range(1, 101), seed=42)
    assert splits["training_ids"] == training.tolist()
    assert splits["validation_ids"] == validation.tolist()
    assert len(training) == 80 and len(validation) == 20
    assert set(training).isdisjoint(validation)
    assert set(training) | set(validation) == set(range(1, 101))
    assert splits["membership_sha256"] == canonical_sha256({"training": training.tolist(), "validation": validation.tolist()})
    seen = []
    for fold in splits["folds"]:
        payload = {key: value for key, value in fold.items() if key != "sha256"}
        assert canonical_sha256(payload) == fold["sha256"]
        assert set(fold["fit_ids"]).isdisjoint(fold["check_ids"])
        assert set(fold["fit_ids"]) | set(fold["check_ids"]) == set(training)
        assert set(fold["check_ids"]).isdisjoint(validation)
        seen.extend(fold["check_ids"])
    assert sorted(seen) == sorted(training)


def test_protocol_replays_v1_selection_without_sensor_or_label_dependency():
    history = make_history({engine: 35 + engine % 5 for engine in range(1, 101)})
    splits, endpoints = freeze_splits_and_endpoints(history, history)
    again = freeze_splits_and_endpoints(history.copy(), history.copy())
    assert (splits, endpoints) == again
    validation = history.loc[history["engine_id"].isin(splits["validation_ids"])]
    original = select_observation_rows(validation, seed=42)
    frozen = endpoints["contexts"]["outer_validation"]["endpoints"]
    assert [(row["engine_id"], row["cycle"]) for row in frozen] == list(zip(original["engine_id"], original["cycle"]))
    changed = history.copy()
    changed[["rul", "failure_cycle", "sensor_2"]] = -99999
    assert freeze_splits_and_endpoints(changed, changed) == (splits, endpoints)


def test_frozen_endpoints_have_same_keys_for_every_comparable_model():
    frozen = json.loads((FROZEN / "endpoints.json").read_text())
    assert set(frozen["contexts"]) == {"outer_validation", "cv_fold_1", "cv_fold_2", "cv_fold_3", "official_test"}
    for context in frozen["contexts"].values():
        keys = context["endpoints"]
        assert context["count"] == len(keys)
        assert canonical_sha256(keys) == context["endpoints_sha256"]
        common = [{"engine_id": row["engine_id"], "cycle": row["cycle"]} for row in keys if row["eligible_30_cycle_window"]]
        assert len(common) == context["common_30_cycle_count"]
        assert canonical_sha256(common) == context["common_30_cycle_keys_sha256"]
        expected = pd.DataFrame(common)
        results = expected.iloc[::-1].assign(predicted_rul=12.0)
        aligned = align_endpoint_results(expected, results)
        pd.testing.assert_frame_equal(aligned[["engine_id", "cycle"]], expected)


@pytest.mark.parametrize("kind", ["missing", "extra", "duplicate", "wrong_cycle"])
def test_model_specific_endpoint_drops_or_changes_rejected(kind):
    expected = pd.DataFrame({"engine_id": [1, 2], "cycle": [30, 31]})
    results = expected.assign(predicted_rul=10)
    if kind == "missing":
        results = results.iloc[:1]
    elif kind == "extra":
        results = pd.concat([results, pd.DataFrame({"engine_id": [3], "cycle": [31], "predicted_rul": [10]})])
    elif kind == "duplicate":
        results = pd.concat([results, results.iloc[:1]])
    else:
        results.loc[0, "cycle"] = 31
    with pytest.raises(ValueError):
        align_endpoint_results(expected, results)


def test_common_30_cycle_eligibility_includes_30_excludes_29_without_resampling():
    history = make_history({1: 35, 2: 35})
    endpoints = pd.DataFrame({"engine_id": [1, 2], "cycle": [29, 30]})
    eligibility = endpoint_eligibility(history, endpoints)
    assert eligibility["eligible_30_cycle_window"].tolist() == [False, True]
    common = eligibility.loc[eligibility["eligible_30_cycle_window"]]
    truncated = truncate_at_endpoints(history, common)
    windows, indices = build_windows(truncated, window_size=30)
    tabular = build_std_features(truncated).loc[indices]
    assert windows.shape == (1, 30, 18)
    assert len(tabular) == 1
    assert truncated.loc[indices, ["engine_id", "cycle"]].to_records(index=False).tolist() == [(2, 30)]


@pytest.mark.parametrize("builder", [build_features, build_std_features, build_sequence_features])
def test_feature_labels_future_values_and_other_engines_do_not_leak(builder):
    history = make_history({1: 40, 2: 40})
    endpoints = pd.DataFrame({"engine_id": [1], "cycle": [31]})
    inputs = truncate_at_endpoints(history, endpoints)
    assert inputs["cycle"].max() == 31
    assert inputs["engine_id"].unique().tolist() == [1]
    assert set(inputs.columns) == {"engine_id", *BASE_FEATURES}
    original = builder(inputs)
    changed = history.copy()
    changed[["rul", "failure_cycle"]] = 1e9
    changed.loc[(changed["cycle"] > 31) | (changed["engine_id"] == 2), BASE_FEATURES[1:]] = -1e9
    pd.testing.assert_frame_equal(original, builder(truncate_at_endpoints(changed, endpoints)))
    # Also check the original builders when given the full labeled history.
    full_original = builder(history).iloc[:31]
    pd.testing.assert_frame_equal(full_original, builder(changed).iloc[:31])


def test_windows_exclude_labels_future_cycles_and_other_engine_boundaries():
    history = make_history({1: 40, 2: 40})
    endpoints = pd.DataFrame({"engine_id": [1, 2], "cycle": [31, 32]})
    truncated = truncate_at_endpoints(history, endpoints)
    windows, indices = build_windows(truncated, window_size=30)
    keys = truncated.loc[indices, ["engine_id", "cycle"]]
    assert keys.to_records(index=False).tolist() == [(1, 30), (1, 31), (2, 30), (2, 31), (2, 32)]
    assert windows.shape == (5, 30, len(BASE_FEATURES))
    assert windows[2, :, BASE_FEATURES.index("cycle")].tolist() == list(range(1, 31))
    assert windows[2, 0, BASE_FEATURES.index("sensor_2")] == 21
    changed = history.copy()
    changed[["rul", "failure_cycle"]] = -100
    changed.loc[changed["cycle"] > 32, "sensor_2"] = 1e9
    again, _ = build_windows(truncate_at_endpoints(changed, endpoints), window_size=30)
    np.testing.assert_array_equal(windows, again)


def test_preprocessing_statistics_fit_only_training_rows_and_ignore_labels():
    training = make_history({1: 32})
    evaluation = make_history({2: 32})
    scaler = StandardScaler()
    x_train, x_check = preprocess_partitions(scaler, training, evaluation)
    expected = build_features(observation_inputs(training))
    np.testing.assert_allclose(scaler.mean_, expected.mean())
    np.testing.assert_allclose(scaler.var_, expected.var(ddof=0))
    assert scaler.n_samples_seen_ == 32
    assert x_train.shape == x_check.shape == (32, 33)
    evaluation["sensor_2"] = 1e9
    evaluation["rul"] = -1e9
    second = StandardScaler()
    preprocess_partitions(second, training, evaluation)
    np.testing.assert_array_equal(scaler.mean_, second.mean_)
    np.testing.assert_array_equal(scaler.scale_, second.scale_)
    with pytest.raises(ValueError, match="overlap"):
        preprocess_partitions(StandardScaler(), training, training)


@pytest.mark.parametrize("kind", ["gap", "duplicate", "nonfinite", "fractional"])
def test_observation_prefix_validation(kind):
    history = make_history({1: 4})
    if kind == "gap":
        history = history.drop(index=1)
    elif kind == "duplicate":
        history.loc[1, "cycle"] = 1
    elif kind == "nonfinite":
        history.loc[1, "sensor_2"] = float("inf")
    else:
        history["cycle"] = history["cycle"].astype(float)
        history.loc[1, "cycle"] = 1.5
    with pytest.raises(ValueError):
        observation_inputs(history)


@pytest.mark.parametrize("cycles", [[99], [1, 2]])
def test_missing_or_duplicate_engine_endpoints_rejected(cycles):
    endpoints = pd.DataFrame({"engine_id": [1] * len(cycles), "cycle": cycles})
    with pytest.raises(ValueError):
        endpoint_eligibility(make_history({1: 4}), endpoints)


def test_corrupt_dataset_fails_closed_without_modifying_file(tmp_path):
    corrupt = tmp_path / "train_FD001.txt"
    corrupt.write_bytes(b"corrupt fixture, not raw data")
    before = corrupt.read_bytes()
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_fd001(tmp_path)
    assert corrupt.read_bytes() == before
