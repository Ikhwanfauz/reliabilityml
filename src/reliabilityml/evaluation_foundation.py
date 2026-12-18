"""Reproduce the V1 FD001 protocol without training or loading any model.

Train/test engine IDs occupy separate namespaces. Endpoint selection may use
complete training lengths offline; only truncated, whitelisted observations
are passed to feature builders. Labels remain separate from model inputs.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from reliabilityml.baseline import split_engine_ids
from reliabilityml.data import HISTORY_COLUMNS, load_history, load_test_rul
from reliabilityml.evaluation import select_observation_rows
from reliabilityml.features import BASE_FEATURES, build_features


V1_COMMIT = "3f333d351e4ef201846b589eb54107d86f762cf6"
SEED = 42
WINDOW_SIZE = 30
EXPECTED_FILES = {
    "train_FD001.txt": {
        "sha256": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
        "rows": 20631, "columns": 26, "engines": 100,
    },
    "test_FD001.txt": {
        "sha256": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
        "rows": 13096, "columns": 26, "engines": 100,
    },
    "RUL_FD001.txt": {
        "sha256": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
        "rows": 100, "columns": 1, "engines": 100,
    },
}


def canonical_sha256(value) -> str:
    """SHA-256 of sorted-key, compact ASCII JSON, no trailing newline."""
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_fd001(raw_dir: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Read local files only; fail closed on byte/schema/count mismatches."""
    raw_dir = Path(raw_dir)
    for filename, expected in EXPECTED_FILES.items():
        if file_sha256(raw_dir / filename) != expected["sha256"]:
            raise ValueError(f"FD001 checksum mismatch: {filename}")
    histories = {}
    summaries = {}
    for filename in ("train_FD001.txt", "test_FD001.txt"):
        history = load_history(raw_dir / filename).rename(columns={"unit_id": "engine_id"})
        if len(history) != EXPECTED_FILES[filename]["rows"]:
            raise ValueError(f"FD001 row count mismatch: {filename}")
        if sorted(history["engine_id"].unique().tolist()) != list(range(1, 101)):
            raise ValueError(f"FD001 engine IDs mismatch: {filename}")
        lengths = history.groupby("engine_id").size()
        summaries[filename] = {
            **EXPECTED_FILES[filename],
            "minimum_engine_cycles": int(lengths.min()),
            "maximum_engine_cycles": int(lengths.max()),
        }
        histories[filename] = history
    answers = load_test_rul(raw_dir / "RUL_FD001.txt")
    if len(answers) != 100:
        raise ValueError("FD001 answer count mismatch")
    # Detect modifications during reading; raw data are never written.
    for filename, expected in EXPECTED_FILES.items():
        if file_sha256(raw_dir / filename) != expected["sha256"]:
            raise ValueError(f"FD001 changed during verification: {filename}")
    manifest = {
        "schema_version": 1,
        "dataset": "NASA C-MAPSS FD001",
        "source": "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data",
        "source_verification": (
            "NASA catalog description checked for M02-A Batch 1. Local bytes match "
            "V1 data/README.md hashes; original archive download chain is not authenticated."
        ),
        "files": {**summaries, "RUL_FD001.txt": EXPECTED_FILES["RUL_FD001.txt"]},
        "history_columns": HISTORY_COLUMNS,
        "internal_engine_column": "unit_id renamed to engine_id",
        "schema_checks": [
            "headerless whitespace-delimited numeric columns", "all values finite",
            "engine IDs 1..100 in each separate namespace",
            "positive integral cycles, unique and consecutive from 1 per engine",
            "100 finite nonnegative integral official endpoint answers in engine ID order",
        ],
        "target": {
            "units": "operating cycles", "cap": None,
            "training": "engine final recorded cycle minus observed cycle",
            "official_test": "RUL_FD001.txt row i labels test engine i at its last observed cycle",
            "earlier_test_cycles": "not scored by this protocol",
            "features_exclude": ["rul", "actual_rul", "failure_cycle", "final_cycle", "future observations"],
        },
        "exposure": (
            "The 20 validation engines and official 100-engine test have already been "
            "assessed in V1. Feature/model comparisons examined official test results. "
            "These are reused descriptive assessments, not untouched holdouts. "
            "The registered champion was subsequently trained on all 100 training engines; "
            "it is not an out-of-fold estimator for the reused training/validation partitions."
        ),
    }
    return manifest, histories["train_FD001.txt"], histories["test_FD001.txt"]


def observation_inputs(history: pd.DataFrame) -> pd.DataFrame:
    """Whitelist observations and canonicalize complete per-engine prefixes."""
    columns = ["engine_id", *BASE_FEATURES]
    missing = set(columns) - set(history.columns)
    if missing or history.empty:
        raise ValueError("Expected nonempty observation histories with required columns")
    clean = history.loc[:, columns].sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    values = clean.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Observations must be finite")
    for column in ("engine_id", "cycle"):
        if (clean[column] < 1).any() or (clean[column] % 1 != 0).any():
            raise ValueError("Engine IDs and cycles must be positive integers")
        clean[column] = clean[column].astype(int)
    for _, rows in clean.groupby("engine_id", sort=True):
        if rows["cycle"].tolist() != list(range(1, len(rows) + 1)):
            raise ValueError("Each engine needs unique consecutive cycles from 1")
    return clean


def endpoint_eligibility(history: pd.DataFrame, endpoints: pd.DataFrame) -> pd.DataFrame:
    """One frozen engine/cycle key per engine; never silently drop failures."""
    clean = observation_inputs(history)
    keys = endpoints.loc[:, ["engine_id", "cycle"]].copy()
    if keys.empty or keys["engine_id"].duplicated().any():
        raise ValueError("Expected exactly one endpoint per evaluated engine")
    if not np.isfinite(keys.to_numpy(dtype=float)).all():
        raise ValueError("Endpoint keys must be finite")
    if (keys < 1).any().any() or (keys % 1 != 0).any().any():
        raise ValueError("Endpoint keys must be positive integers")
    available = set(zip(clean["engine_id"], clean["cycle"]))
    if any(key not in available for key in keys.itertuples(index=False, name=None)):
        raise ValueError("Endpoint is absent from observations")
    keys = keys.astype(int).sort_values("engine_id").reset_index(drop=True)
    keys["eligible_30_cycle_window"] = keys["cycle"] >= WINDOW_SIZE
    return keys


def truncate_at_endpoints(history: pd.DataFrame, endpoints: pd.DataFrame) -> pd.DataFrame:
    """Remove labels, other engines and every observation after each endpoint."""
    clean = observation_inputs(history)
    keys = endpoint_eligibility(clean, endpoints)
    limits = keys.set_index("engine_id")["cycle"]
    return clean.loc[clean["cycle"] <= clean["engine_id"].map(limits)].copy()


def preprocess_partitions(preprocessor, training, evaluation, feature_builder=build_features):
    """Fit preprocessing statistics only on a disjoint training partition.

    No predictive model is fitted. Callers must first truncate evaluation
    histories to the frozen endpoints. Existing training scripts are unchanged.
    """
    training = observation_inputs(training)
    evaluation = observation_inputs(evaluation)
    if not set(training["engine_id"]).isdisjoint(evaluation["engine_id"]):
        raise ValueError("Training and evaluation engines overlap")
    x_train = feature_builder(training)
    x_evaluation = feature_builder(evaluation)
    preprocessor.fit(x_train)
    return preprocessor.transform(x_train), preprocessor.transform(x_evaluation)


def align_endpoint_results(endpoints, results):
    """Require exact keys before comparing/scoring models in a single context.

    Apply the frozen common subset to ALL models first. Length equality alone
    is insufficient; model-specific filtering and duplicate rows are rejected.
    """
    columns = ["engine_id", "cycle"]
    expected = pd.MultiIndex.from_frame(endpoints[columns])
    actual = pd.MultiIndex.from_frame(results[columns])
    if expected.empty or not expected.is_unique or not actual.is_unique:
        raise ValueError("Endpoint keys must be nonempty and unique")
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise ValueError("Model results do not match frozen endpoint keys")
    return results.set_index(columns).loc[expected].reset_index()


def freeze_splits_and_endpoints(train, test) -> tuple[dict, dict]:
    """Replay V1's split, GroupKFold and context-specific RNG calls exactly."""
    train_ids, validation_ids = split_engine_ids(train["engine_id"], seed=SEED)
    training = train.loc[train["engine_id"].isin(train_ids)]
    validation = train.loc[train["engine_id"].isin(validation_ids)]
    splits = {
        "schema_version": 1, "seed": SEED,
        "algorithm": "V1 split_engine_ids: sorted unique IDs; default_rng(42).permutation; first ceil(0.20*N) validation, remainder training; preserve permutation order",
        "rng": "numpy.random.default_rng / PCG64",
        "namespace": "FD001 train file only; test IDs are separate engines",
        "training_ids": train_ids.tolist(), "validation_ids": validation_ids.tolist(),
        "membership_sha256": canonical_sha256({"training": train_ids.tolist(), "validation": validation_ids.tolist()}),
        "fold_algorithm": "sklearn.model_selection.GroupKFold(n_splits=3, shuffle=False) on outer training rows in original file order, groups=engine_id; balances row counts",
        "folds": [],
    }
    contexts = {}

    def add_context(name, history, observations, fit_history=None, namespace="train"):
        keys = endpoint_eligibility(history, observations)
        records = keys.to_dict(orient="records")
        common = keys.loc[keys["eligible_30_cycle_window"], ["engine_id", "cycle"]]
        context = {
            "dataset_partition": namespace, "count": len(keys),
            "common_30_cycle_count": len(common),
            "endpoints": records, "endpoints_sha256": canonical_sha256(records),
            "common_30_cycle_keys_sha256": canonical_sha256(common.to_dict(orient="records")),
        }
        if fit_history is not None:
            fit_keys = fit_history.loc[fit_history["cycle"] >= WINDOW_SIZE, ["engine_id", "cycle"]]
            fit_records = fit_keys.sort_values(["engine_id", "cycle"]).astype(int).to_dict(orient="records")
            context["common_training_window_rows"] = len(fit_records)
            context["common_training_window_keys_sha256"] = canonical_sha256(fit_records)
        contexts[name] = context

    add_context("outer_validation", validation, select_observation_rows(validation, seed=SEED), training)
    for number, (fit_rows, check_rows) in enumerate(
        GroupKFold(n_splits=3).split(training, groups=training["engine_id"]), 1
    ):
        fit = training.iloc[fit_rows]
        check = training.iloc[check_rows]
        membership = {
            "fold": number,
            "fit_ids": sorted(fit["engine_id"].unique().tolist()),
            "check_ids": sorted(check["engine_id"].unique().tolist()),
            "fit_rows": len(fit), "check_rows": len(check),
        }
        splits["folds"].append({**membership, "sha256": canonical_sha256(membership)})
        add_context(f"cv_fold_{number}", check, select_observation_rows(check, seed=SEED), fit)
    observed = test.groupby("engine_id", sort=True).tail(1)
    add_context("official_test", test, observed, train, namespace="test")
    endpoints = {
        "schema_version": 1, "seed": SEED, "minimum_simulated_cycle": 31,
        "simulated_algorithm": "V1 select_observation_rows: restart default_rng(42) per context; visit engines sorted; choose one row index from 31 <= cycle < final_cycle in original row order",
        "context_rule": "Freeze engine/cycle keys per context, not per model. V1 RNG consumption depends on context membership; do not reuse a different context's endpoints.",
        "official_algorithm": "Last observed cycle of each test engine; no simulated sampling",
        "common_30_cycle_rule": "Same frozen evaluation keys with a complete contiguous same-engine window [cycle-29, cycle]; never resample. For window-vs-tabular training comparisons BOTH use only training rows cycle >= 30, including terminal rows.",
        "feature_rule": "Whitelist engine_id + BASE_FEATURES; truncate each engine at frozen cycle before feature/window building. Labels are scored separately.",
        "prediction_postprocessing": "V1 comparison scripts clip predictions at zero before scoring. Metrics score supplied predictions without implicit clipping; replay runners must apply identical documented postprocessing. API inference is unchanged.",
        "contexts": contexts,
    }
    return splits, endpoints
