"""Focused tests for bounded, fixed-seed grouped permutation importance.

No model fitting, no labels, no sklearn import at module level.
"""

import numpy as np
import pandas as pd
import pytest

from reliabilityml.explainability import (
    DEFAULT_REPEATS,
    DEFAULT_SEED,
    feature_groups,
    grouped_permutation_importance,
)
from reliabilityml.features import SENSORS, build_std_features


CONTRACT = (
    ["cycle", "setting_1", "setting_2"]
    + SENSORS
    + [f"{sensor}_mean_5" for sensor in SENSORS]
    + [f"{sensor}_std_5" for sensor in SENSORS]
)


def make_features(n=6):
    frame = pd.DataFrame({name: [0.0] * n for name in CONTRACT})
    frame["sensor_2"] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0][:n]
    frame["sensor_2_mean_5"] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0][:n]
    frame["sensor_2_std_5"] = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0][:n]
    return frame


class Sensor2GroupModel:
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        idx = [CONTRACT.index(n) for n in ("sensor_2", "sensor_2_mean_5", "sensor_2_std_5")]
        return X[:, idx].sum(axis=1)


class SumModel:
    def predict(self, X):
        return np.asarray(X, dtype=float).sum(axis=1)


def test_feature_groups_covers_contract_ordered_no_overlap():
    history = pd.DataFrame(
        {
            "engine_id": [1, 1, 2, 2],
            "cycle": [1, 2, 1, 2],
            "setting_1": [1.0, 2.0, 1.0, 2.0],
            "setting_2": [1.0, 2.0, 1.0, 2.0],
        }
    )
    for sensor in SENSORS:
        history[sensor] = 1.0
    features = build_std_features(history)
    groups = feature_groups(features.columns)
    flat = [name for group in groups for name in group]
    assert set(flat) == set(features.columns)
    assert len(flat) == len(set(flat)) == 48
    assert groups[0] == ["cycle"] and groups[1] == ["setting_1"] and groups[2] == ["setting_2"]
    sensor2 = [g for g in groups if g[0] == "sensor_2"][0]
    assert sensor2 == ["sensor_2", "sensor_2_mean_5", "sensor_2_std_5"]


def test_grouped_permutation_importance_is_deterministic_fixed_seed():
    features = make_features()
    model = Sensor2GroupModel()
    first = grouped_permutation_importance(model, features, seed=DEFAULT_SEED, n_repeats=DEFAULT_REPEATS)
    second = grouped_permutation_importance(model, features, seed=DEFAULT_SEED, n_repeats=DEFAULT_REPEATS)
    assert first[1] == second[1]
    assert first[0] == second[0] == 0.0


def test_grouped_permutation_importance_isolates_sensor2_group():
    features = make_features()
    model = Sensor2GroupModel()
    _, importances, groups = grouped_permutation_importance(model, features, seed=DEFAULT_SEED, n_repeats=1)
    sensor2_index = [i for i, g in enumerate(groups) if g[0] == "sensor_2"][0]
    cycle_index = [i for i, g in enumerate(groups) if g[0] == "cycle"][0]
    assert importances[sensor2_index] > 0.0
    assert importances[cycle_index] == 0.0


def test_grouped_permutation_importance_non_negative():
    features = make_features()
    model = SumModel()
    _, importances, _ = grouped_permutation_importance(model, features, seed=DEFAULT_SEED, n_repeats=1)
    for value in importances.values():
        assert value >= 0.0


def test_grouped_permutation_importance_respects_repeats():
    features = make_features()
    model = Sensor2GroupModel()
    _, importances_one, groups = grouped_permutation_importance(
        model, features, seed=DEFAULT_SEED, n_repeats=1
    )
    _, importances_many, _ = grouped_permutation_importance(
        model, features, seed=DEFAULT_SEED, n_repeats=5
    )
    assert set(importances_one) == set(importances_many) == set(range(len(groups)))


def test_rejects_model_without_predict():
    features = make_features()
    with pytest.raises(ValueError, match="predict"):
        grouped_permutation_importance(object(), features)


def test_rejects_empty_features():
    empty = pd.DataFrame({name: [] for name in CONTRACT})
    with pytest.raises(ValueError, match="empty"):
        grouped_permutation_importance(Sensor2GroupModel(), empty)


def test_rejects_keys_length_mismatch():
    features = make_features()
    with pytest.raises(ValueError, match="Keys"):
        grouped_permutation_importance(Sensor2GroupModel(), features, keys=[1, 2])


def test_group_members_move_together():
    features = make_features()
    captured = []

    class RecordModel:
        def predict(self, X):
            captured.append(X.copy())
            return np.zeros(len(X))

    model = RecordModel()
    grouped_permutation_importance(model, features, seed=DEFAULT_SEED, n_repeats=1)
    perturbed = captured[-1]
    original_sensor = features["sensor_2"].to_numpy()
    perm = np.array([int(list(original_sensor).index(value)) for value in perturbed["sensor_2"].to_numpy()])
    for name in ("sensor_2_mean_5", "sensor_2_std_5"):
        expected = features[name].to_numpy()[perm]
        np.testing.assert_array_equal(perturbed[name].to_numpy(), expected)
