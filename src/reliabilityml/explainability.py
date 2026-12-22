"""Bounded, fixed-seed grouped permutation importance for the FD001 champion.

Descriptive only: perturb the model's own endpoint predictions. No labels,
no retraining, no SHAP, no new frameworks. Sensor raw and rolling features
are grouped per sensor so correlated readings move together.
"""

from contextlib import contextmanager

import numpy as np
import pandas as pd

from reliabilityml.features import SENSORS

NON_SENSOR_FEATURES = ("cycle", "setting_1", "setting_2")
DEFAULT_SEED = 42
DEFAULT_REPEATS = 1
CPU_THREADS = 4


def feature_groups(columns) -> list:
    """Return ordered, non-overlapping groups covering every feature column.

    cycle, setting_1 and setting_2 are separate singleton groups. Each
    sensor's raw reading plus its rolling mean and rolling standard
    deviation form one group.
    """
    columns = list(columns)
    missing = [name for name in NON_SENSOR_FEATURES if name not in columns]
    if missing:
        raise ValueError(f"Missing non-sensor columns: {missing}")
    groups = [[name] for name in NON_SENSOR_FEATURES if name in columns]
    for sensor in SENSORS:
        present = [name for name in (sensor, f"{sensor}_mean_5", f"{sensor}_std_5") if name in columns]
        if present:
            groups.append(present)
    used = [name for group in groups for name in group]
    leftover = [name for name in columns if name not in used]
    if leftover:
        raise ValueError(f"Ungrouped columns: {leftover}")
    return groups


@contextmanager
def _cpu_limit(threads: int = CPU_THREADS):
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=threads):
            yield
    except ImportError:
        yield


def grouped_permutation_importance(model, features, keys=None, *, seed=DEFAULT_SEED, n_repeats=DEFAULT_REPEATS, score_func=None):
    """Bounded grouped permutation importance.

    Returns (baseline_score, importances, groups). importances maps group
    index to mean prediction degradation. Fixed seed; n_repeats bounded;
    predictions run under a four-thread CPU limit. No labels, no fitting.
    """
    if not callable(getattr(model, "predict", None)):
        raise ValueError("Model must expose predict")
    columns = list(features.columns)
    groups = feature_groups(columns)
    n = len(features)
    if n == 0:
        raise ValueError("Features cannot be empty")
    if keys is not None and len(keys) != n:
        raise ValueError("Keys must match feature rows")

    def predict(frame):
        with _cpu_limit():
            return np.asarray(model.predict(frame[columns]), dtype=float)

    baseline_pred = predict(features)
    if score_func is None:
        reference = baseline_pred

        def score_func(pred):
            return float(np.mean(np.abs(reference - np.asarray(pred, dtype=float))))

    baseline_score = float(score_func(baseline_pred))

    rng = np.random.default_rng(seed)
    importances = {}
    for index, group in enumerate(groups):
        degradations = []
        for _ in range(int(n_repeats)):
            perm = rng.permutation(n)
            perturbed = features.copy()
            for name in group:
                perturbed[name] = features[name].to_numpy()[perm]
            pred = predict(perturbed)
            degradations.append(float(score_func(pred)))
        importances[index] = float(sum(degradations) / len(degradations)) - baseline_score
    return baseline_score, importances, groups
