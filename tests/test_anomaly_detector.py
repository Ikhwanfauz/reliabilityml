"""Focused tests for the IsolationForest anomaly detector.

No training data downloads, no champion modification, no fault labels.
"""

import numpy as np
import pandas as pd
import pytest

from reliabilityml.anomaly_detector import (
    CONTRACT,
    DEFAULT_SEED,
    build_training_frame,
    flag_anomalies,
    fit_detector,
    select_early_life,
    select_threshold,
    anomaly_score,
    validate_feature_frame,
)
from reliabilityml.features import SENSORS, build_std_features


def make_history(n_engines=4, cycles=40):
    rows = []
    for engine in range(1, n_engines + 1):
        for cycle in range(1, cycles + 1):
            row = {"engine_id": engine, "cycle": cycle, "setting_1": 0.1, "setting_2": 0.2}
            for sensor in SENSORS:
                row[sensor] = float(engine + cycle) / 100.0
            rows.append(row)
    return pd.DataFrame(rows)


def test_contract_columns():
    expected = (
        ["cycle", "setting_1", "setting_2"]
        + SENSORS
        + [f"{sensor}_mean_5" for sensor in SENSORS]
        + [f"{sensor}_std_5" for sensor in SENSORS]
    )
    assert CONTRACT == expected
    assert len(CONTRACT) == 48


def test_validate_feature_frame_rejects_bad_input():
    good = pd.DataFrame({name: [0.0] for name in CONTRACT})
    validate_feature_frame(good)
    with pytest.raises(ValueError):
        validate_feature_frame(pd.DataFrame({name: [] for name in CONTRACT}))
    bad = pd.DataFrame({name: [0.0] for name in CONTRACT})
    bad = bad.drop(columns=["cycle"])
    with pytest.raises(ValueError):
        validate_feature_frame(bad)
    extra = pd.DataFrame({**{name: [0.0] for name in CONTRACT}, "rul": [1.0]})
    with pytest.raises(ValueError):
        validate_feature_frame(extra)
    nan = pd.DataFrame({name: [0.0] for name in CONTRACT})
    nan.loc[0, "sensor_2"] = np.nan
    with pytest.raises(ValueError):
        validate_feature_frame(nan)


def test_build_training_frame_contract_and_early_life():
    history = make_history(n_engines=3, cycles=40)
    frame = build_training_frame(history, max_cycle=10)
    assert list(frame.columns) == CONTRACT
    assert len(frame) == 3 * 10
    assert frame["cycle"].max() <= 10


def test_fit_detector_reproducible_and_score_direction():
    history = make_history(n_engines=5, cycles=40)
    train = build_training_frame(history, max_cycle=20)
    detector = fit_detector(train, seed=DEFAULT_SEED)
    scores = anomaly_score(detector, train)
    assert scores.shape == (len(train),)
    assert np.isfinite(scores).all()
    # Lower score = more anomalous: an extreme outlier should score lower.
    normal = train.copy()
    extreme = train.copy()
    extreme.loc[:, "sensor_2"] = 1e6
    extreme.loc[:, "sensor_2_mean_5"] = 1e6
    extreme.loc[:, "sensor_2_std_5"] = 1e6
    normal_scores = anomaly_score(detector, normal)
    extreme_scores = anomaly_score(detector, extreme)
    assert float(np.median(extreme_scores)) < float(np.median(normal_scores))


def test_threshold_is_bottom_contamination():
    scores = np.arange(100, dtype=float)
    threshold = select_threshold(scores, contamination=0.05)
    flags = flag_anomalies(scores, threshold)
    assert int(flags.sum()) == 5
    assert threshold <= 5.0
    with pytest.raises(ValueError):
        select_threshold(scores, contamination=1.5)
    with pytest.raises(ValueError):
        select_threshold(np.array([]))


def test_fit_reproducible_same_seed():
    history = make_history(n_engines=4, cycles=40)
    train = build_training_frame(history, max_cycle=20)
    d1 = fit_detector(train, seed=DEFAULT_SEED)
    d2 = fit_detector(train, seed=DEFAULT_SEED)
    s1 = anomaly_score(d1, train)
    s2 = anomaly_score(d2, train)
    np.testing.assert_array_equal(s1, s2)


def test_select_early_life_rejects_missing_columns():
    bad = pd.DataFrame({"engine_id": [1], "cycle": [1]})
    with pytest.raises(ValueError):
        select_early_life(bad)
