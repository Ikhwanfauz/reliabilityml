"""Exploratory IsolationForest anomaly detector on the FD001 48-feature contract.

Unsupervised, engine-disjoint, CPU-bounded. No fault labels; scores are
descriptive out-of-distribution measures, not validated fault detection.
The RF RUL champion is never modified.
"""

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from reliabilityml.features import SENSORS, build_std_features

CONTRACT = (
    ["cycle", "setting_1", "setting_2"]
    + SENSORS
    + [f"{sensor}_mean_5" for sensor in SENSORS]
    + [f"{sensor}_std_5" for sensor in SENSORS]
)
DEFAULT_SEED = 42
DEFAULT_CONTAMINATION = 0.05
CPU_THREADS = 4


def contract_columns() -> list:
    return list(CONTRACT)


def validate_feature_frame(features: pd.DataFrame) -> None:
    if not isinstance(features, pd.DataFrame):
        raise ValueError("Features must be a pandas DataFrame")
    if features.empty:
        raise ValueError("Feature frame cannot be empty")
    missing = [name for name in CONTRACT if name not in features.columns]
    if missing:
        raise ValueError(f"Missing contract columns: {missing}")
    extra = [name for name in features.columns if name not in CONTRACT]
    if extra:
        raise ValueError(f"Unexpected columns: {extra}")
    values = features.loc[:, CONTRACT].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Feature values must be finite")


def select_early_life(history: pd.DataFrame, max_cycle: int = 30) -> pd.DataFrame:
    """Return early-life cycles (1..max_cycle) as the normal reference population.

    Limitation: assumes early-life rows are the healthy baseline; FD001 has no
    fault labels, so this is an unverified proxy.
    """
    required = ["engine_id", "cycle", *SENSORS, "setting_1", "setting_2"]
    missing = [name for name in required if name not in history.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    clean = history.loc[:, required].copy()
    clean = clean.loc[clean["cycle"] <= max_cycle]
    if clean.empty:
        raise ValueError("No early-life rows available")
    return clean


def build_training_frame(history: pd.DataFrame, max_cycle: int = 30) -> pd.DataFrame:
    early = select_early_life(history, max_cycle)
    features = build_std_features(early)
    validate_feature_frame(features)
    return features.loc[:, CONTRACT]


def fit_detector(features: pd.DataFrame, *, seed=DEFAULT_SEED):
    """Fit IsolationForest on training features only (engine-disjoint from validation)."""
    validate_feature_frame(features)
    X = features.loc[:, CONTRACT].to_numpy(dtype=float)
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=CPU_THREADS):
            detector = IsolationForest(
                n_estimators=100,
                max_samples="auto",
                contamination="auto",
                random_state=seed,
                n_jobs=1,
            )
            detector.fit(X)
    except ImportError:
        detector = IsolationForest(
            n_estimators=100,
            max_samples="auto",
            contamination="auto",
            random_state=seed,
            n_jobs=1,
        )
        detector.fit(X)
    return detector


def anomaly_score(detector, features: pd.DataFrame) -> np.ndarray:
    """Lower score = more anomalous (sklearn decision_function convention)."""
    validate_feature_frame(features)
    X = features.loc[:, CONTRACT].to_numpy(dtype=float)
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=CPU_THREADS):
            return np.asarray(detector.decision_function(X), dtype=float)
    except ImportError:
        return np.asarray(detector.decision_function(X), dtype=float)


def select_threshold(scores: np.ndarray, contamination=DEFAULT_CONTAMINATION) -> float:
    """Bottom `contamination` fraction of scores defines the threshold (policy, not accuracy)."""
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        raise ValueError("Scores cannot be empty")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    if not 0.0 < contamination < 1.0:
        raise ValueError("Contamination must be in (0, 1)")
    return float(np.quantile(scores, contamination))


def flag_anomalies(scores: np.ndarray, threshold: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    return scores <= float(threshold)
