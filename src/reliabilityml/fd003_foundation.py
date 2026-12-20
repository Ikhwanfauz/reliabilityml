"""FD003 data verification, frozen CV metadata and leakage-safe fold preparation.

This module is intentionally separate from the frozen FD001 feature/evaluation
modules. It never imports TensorFlow and never writes to the supplied archive
or raw directory. Heavy numerical imports are deferred until data functions run.
"""

import hashlib
import io
import json
from pathlib import Path
import platform
import zipfile


ROOT = Path(__file__).resolve().parents[2]
FROZEN_DIR = ROOT / "configs/evaluation/fd003-v1"
SEED = 42
WINDOW_SIZE = 30
MINIMUM_TRAINING_CYCLE = 30
FOLD_COUNT = 3
INNER_STOPPING_FRACTION = 0.2

ARCHIVE_SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"
ARCHIVE_LABEL = "CMAPSSData.zip"

EXPECTED_FILES = {
    "train_FD003.txt": {
        "sha256": "2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2",
        "rows": 24720,
        "columns": 26,
        "engines": 100,
        "minimum_engine_cycles": 145,
        "maximum_engine_cycles": 525,
    },
    "test_FD003.txt": {
        "sha256": "299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790",
        "rows": 16596,
        "columns": 26,
        "engines": 100,
        "minimum_engine_cycles": 38,
        "maximum_engine_cycles": 475,
    },
    "RUL_FD003.txt": {
        "sha256": "df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb",
        "rows": 100,
        "columns": 1,
        "engines": 100,
    },
}

HISTORY_COLUMNS = (
    ["unit_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)
CANDIDATE_SETTINGS = ["setting_1", "setting_2", "setting_3"]
CANDIDATE_SENSORS = [f"sensor_{i}" for i in range(1, 22)]
CANDIDATE_CHANNELS = ["cycle", *CANDIDATE_SETTINGS, *CANDIDATE_SENSORS]
OBSERVATION_COLUMNS = ["engine_id", *CANDIDATE_CHANNELS]
FEATURE_SELECTION_RULE = (
    "Each outer training fold independently selects candidate channels from fit-fold "
    "observations only: retain finite numeric channels with max-min > 1e-12; drop "
    "fold-constant channels. RF tabular columns are the selected channels plus trailing "
    "five-cycle mean and std per selected sensor. Check-fold data and outer labels are "
    "never consulted."
)


def canonical_sha256(value) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def text_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode()).hexdigest()


def byte_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_kind(source: Path) -> str:
    source = Path(source)
    if source.is_dir():
        return "directory"
    if source.is_file() and source.suffix.lower() == ".zip":
        return "zip"
    raise ValueError("FD003 source must be a read-only directory or CMAPSS zip archive")


def _verify_archive(path: Path, archive_sha256):
    if archive_sha256 is not None and byte_hash(path) != archive_sha256:
        raise ValueError("FD003 archive checksum mismatch")


def _read_member(source: Path, filename: str, archive_sha256=None) -> bytes:
    source = Path(source)
    kind = _source_kind(source)
    if kind == "zip":
        _verify_archive(source, archive_sha256)
        with zipfile.ZipFile(source, "r") as archive:
            try:
                info = archive.getinfo(filename)
            except KeyError as error:
                raise ValueError(f"Missing FD003 archive member: {filename}") from error
            if info.is_dir() or Path(info.filename).name != filename:
                raise ValueError(f"Unsafe FD003 archive member: {filename}")
            data = archive.read(info)
        _verify_archive(source, archive_sha256)
        return data
    path = source / filename
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(source.resolve()):
        raise ValueError(f"Missing or unsafe FD003 raw file: {filename}")
    data = path.read_bytes()
    # Detect changes during read; local dataset bytes are never written.
    if path.read_bytes() != data:
        raise ValueError(f"FD003 source changed while reading: {filename}")
    return data


def source_fingerprint(source: Path, archive_sha256=None) -> dict:
    source = Path(source)
    kind = _source_kind(source)
    if kind == "zip":
        digest = byte_hash(source)
        if archive_sha256 is not None and digest != archive_sha256:
            raise ValueError("FD003 archive checksum mismatch")
        return {"kind": "zip", "sha256": digest}
    return {
        "kind": "directory",
        "files": {
            name: byte_hash(source / name)
            for name in sorted(EXPECTED_FILES)
            if (source / name).is_file() and not (source / name).is_symlink()
        },
    }


def _parse_history_bytes(data: bytes, filename: str, expected: dict):
    import numpy as np
    import pandas as pd

    try:
        frame = pd.read_csv(io.BytesIO(data), sep=r"\s+", header=None)
    except Exception as error:
        raise ValueError(f"Unreadable FD003 history: {filename}") from error
    if frame.empty or frame.shape != (expected["rows"], expected["columns"]):
        raise ValueError(f"FD003 shape mismatch: {filename}")
    frame.columns = HISTORY_COLUMNS
    frame = frame.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError(f"FD003 non-finite value: {filename}")
    for column in ("unit_id", "cycle"):
        values = frame[column]
        if (values < 1).any() or (values % 1 != 0).any():
            raise ValueError(f"FD003 {column} must be positive integers: {filename}")
        frame[column] = values.astype("int64")
    if frame.duplicated(["unit_id", "cycle"]).any():
        raise ValueError(f"FD003 duplicate engine/cycle: {filename}")
    ids = sorted(frame["unit_id"].unique().tolist())
    if ids != list(range(1, expected["engines"] + 1)):
        raise ValueError(f"FD003 engine IDs mismatch: {filename}")
    lengths = frame.groupby("unit_id", sort=True).size()
    minimum = int(lengths.min())
    maximum = int(lengths.max())
    if "minimum_engine_cycles" in expected and minimum != expected["minimum_engine_cycles"]:
        raise ValueError(f"FD003 minimum cycles mismatch: {filename}")
    if "maximum_engine_cycles" in expected and maximum != expected["maximum_engine_cycles"]:
        raise ValueError(f"FD003 maximum cycles mismatch: {filename}")
    for engine_id, rows in frame.groupby("unit_id", sort=True):
        expected_cycles = np.arange(1, len(rows) + 1)
        if not np.array_equal(rows["cycle"].to_numpy(), expected_cycles):
            raise ValueError(f"FD003 missing/unordered cycles for engine {engine_id}: {filename}")
    return frame.rename(columns={"unit_id": "engine_id"})


def _parse_rul_bytes(data: bytes, expected: dict):
    import numpy as np
    import pandas as pd

    try:
        frame = pd.read_csv(io.BytesIO(data), sep=r"\s+", header=None)
    except Exception as error:
        raise ValueError("Unreadable FD003 RUL file") from error
    if frame.empty or frame.shape != (expected["rows"], expected["columns"]):
        raise ValueError("FD003 RUL shape mismatch")
    values = pd.to_numeric(frame.iloc[:, 0], errors="raise")
    array = values.to_numpy(dtype=float)
    if not np.isfinite(array).all() or (array < 0).any() or (array % 1 != 0).any():
        raise ValueError("FD003 RUL must be finite nonnegative integers")
    return pd.Series(array.astype("int64"), index=range(1, len(array) + 1), name="rul")


def verify_fd003(source: Path, expected_files=None, archive_sha256=None):
    """Read local source only; fail closed on byte/schema/count mismatches."""
    source = Path(source)
    expected_files = EXPECTED_FILES if expected_files is None else expected_files
    archive_sha256 = ARCHIVE_SHA256 if archive_sha256 is None else archive_sha256
    before = source_fingerprint(source, archive_sha256 if _source_kind(source) == "zip" else None)
    histories = {}
    summaries = {}
    for filename in ("train_FD003.txt", "test_FD003.txt"):
        expected = expected_files[filename]
        data = _read_member(source, filename, archive_sha256)
        if file_sha256_bytes(data) != expected["sha256"]:
            raise ValueError(f"FD003 checksum mismatch: {filename}")
        history = _parse_history_bytes(data, filename, expected)
        lengths = history.groupby("engine_id").size()
        summaries[filename] = {
            **{key: expected[key] for key in ("sha256", "rows", "columns", "engines")},
            "minimum_engine_cycles": int(lengths.min()),
            "maximum_engine_cycles": int(lengths.max()),
        }
        histories[filename] = history
    rul_expected = expected_files["RUL_FD003.txt"]
    rul_data = _read_member(source, "RUL_FD003.txt", archive_sha256)
    if file_sha256_bytes(rul_data) != rul_expected["sha256"]:
        raise ValueError("FD003 checksum mismatch: RUL_FD003.txt")
    answers = _parse_rul_bytes(rul_data, rul_expected)
    if len(answers) != rul_expected["engines"]:
        raise ValueError("FD003 answer count mismatch")
    after = source_fingerprint(source, archive_sha256 if _source_kind(source) == "zip" else None)
    if after != before:
        raise ValueError("FD003 source changed during verification")
    manifest = {
        "schema_version": 1,
        "dataset": "NASA C-MAPSS FD003",
        "source": "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data",
        "source_verification": (
            "Local CMAPSSData.zip verified read-only by whole-archive SHA-256 and "
            "FD003 member SHA-256; archive download chain is not authenticated. "
            "The original datasets were never modified."
        ),
        "source_artifact": {
            "label": ARCHIVE_LABEL,
            "sha256": ARCHIVE_SHA256,
            "provenance": "Local archive read-only; original download chain not authenticated.",
        },
        "files": {**summaries, "RUL_FD003.txt": {key: rul_expected[key] for key in ("sha256", "rows", "columns", "engines")}},
        "history_columns": HISTORY_COLUMNS,
        "internal_engine_column": "unit_id renamed to engine_id",
        "schema_checks": [
            "headerless whitespace-delimited numeric columns",
            "all values finite",
            "engine IDs 1..100 in each separate namespace",
            "positive integral cycles, unique and consecutive from 1 per engine",
            "100 finite nonnegative integral official endpoint answers in engine ID order",
        ],
        "target": {
            "units": "operating cycles",
            "cap": None,
            "training": "engine final recorded cycle minus observed cycle",
            "official_test": "RUL_FD003.txt row i labels test engine i at its last observed cycle",
            "earlier_test_cycles": "not scored by this protocol",
            "features_exclude": ["rul", "actual_rul", "failure_cycle", "final_cycle", "future observations"],
        },
        "feature_protocol": {
            "candidate_channels": CANDIDATE_CHANNELS,
            "selection": FEATURE_SELECTION_RULE,
            "fd001_difference": (
                "FD003 must not reuse the FD001 48-feature whitelist: FD001 omitted "
                "sensor_1, sensor_5, sensor_10, sensor_16, sensor_18 and sensor_19, while "
                "FD003 has variable sensor_1, sensor_5 and sensor_10 and constant "
                "sensor_16, sensor_18, sensor_19 plus constant setting_3. Each fold "
                "selects channels from its own fit observations only."
            ),
        },
        "exposure": (
            "FD003 is used here only for protocol design, schema/hash verification and "
            "future within-FD003 engine-grouped CV. Official-test labels are not used to "
            "select features or tune models; cross-dataset transfer is a separate future "
            "protocol, not part of this evaluation."
        ),
    }
    return manifest, histories["train_FD003.txt"], histories["test_FD003.txt"]


def observation_inputs(history):
    """Whitelist FD003 observations, canonicalize engine prefixes and reject labels."""
    import numpy as np
    import pandas as pd

    missing = set(OBSERVATION_COLUMNS) - set(history.columns)
    if missing or history.empty:
        raise ValueError("Expected nonempty FD003 observations with required columns")
    clean = history.loc[:, OBSERVATION_COLUMNS].sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    values = clean.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("FD003 observations must be finite")
    for column in ("engine_id", "cycle"):
        values = clean[column]
        if (values < 1).any() or (values % 1 != 0).any():
            raise ValueError("Engine IDs and cycles must be positive integers")
        clean[column] = values.astype("int64")
    for _, rows in clean.groupby("engine_id", sort=True):
        if rows["cycle"].tolist() != list(range(1, len(rows) + 1)):
            raise ValueError("Each engine needs unique consecutive cycles from 1")
    return clean


def select_feature_spec(fit_history) -> dict:
    """Select channels/features from one fit fold only; never inspect check data."""
    clean = observation_inputs(fit_history)
    if len(clean) < 2:
        raise ValueError("Feature selection requires fit-fold observations")
    selected, dropped = [], []
    for column in CANDIDATE_CHANNELS:
        values = clean[column].to_numpy(dtype=float)
        span = float(values.max() - values.min())
        if span > 1e-12:
            selected.append(column)
        else:
            dropped.append(column)
    if "cycle" not in selected:
        raise ValueError("Fit fold has no varying cycle channel")
    sensors = [column for column in selected if column.startswith("sensor_")]
    if not sensors:
        raise ValueError("Fit fold has no variable sensor channel")
    rf_features = (
        list(selected)
        + [f"{sensor}_mean_5" for sensor in sensors]
        + [f"{sensor}_std_5" for sensor in sensors]
    )
    return {
        "selection": "fit_fold_nonconstant_v1",
        "channels": selected,
        "sensors": sensors,
        "dropped_channels": dropped,
        "rf_features": rf_features,
    }


def build_selected_windows(history, channels, window_size=WINDOW_SIZE):
    """Causal same-engine windows over selected channels only."""
    import numpy as np
    import pandas as pd

    if window_size < 1:
        raise ValueError("window_size must be positive")
    channels = list(channels)
    if not channels or len(set(channels)) != len(channels):
        raise ValueError("Selected channels must be nonempty and unique")
    missing = {"engine_id", "cycle", *channels} - set(history.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    windows, endpoint_indices = [], []
    for _, rows in history.groupby("engine_id", sort=False):
        rows = rows.sort_values("cycle")
        cycles = rows["cycle"].to_numpy()
        if len(cycles) > 1 and not np.all(np.diff(cycles) == 1):
            raise ValueError("Cycles must be contiguous per engine")
        values = rows[channels].to_numpy(dtype=np.float32)
        for end in range(window_size - 1, len(rows)):
            windows.append(values[end - window_size + 1:end + 1])
            endpoint_indices.append(rows.index[end])
    if not windows:
        raise ValueError("No complete windows available")
    return np.stack(windows), pd.Index(endpoint_indices)


def build_selected_tabular(history, spec):
    """Causal tabular features for the selected channels and sensors."""
    import pandas as pd

    channels, sensors = list(spec["channels"]), list(spec["sensors"])
    required = {"engine_id", "cycle", *channels, *sensors}
    missing = required - set(history.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    ordered = history.sort_values(["engine_id", "cycle"]).copy()
    features = ordered.loc[:, channels].copy()
    grouped = ordered.groupby("engine_id", sort=False)
    for sensor in sensors:
        features[f"{sensor}_mean_5"] = grouped[sensor].transform(
            lambda values: values.rolling(window=5, min_periods=1).mean()
        )
        features[f"{sensor}_std_5"] = grouped[sensor].transform(
            lambda values: values.rolling(window=5, min_periods=2).std().fillna(0.0)
        )
    return features.loc[:, list(spec["rf_features"])]


def inner_membership(membership) -> dict:
    """Engine-disjoint inner stopping set within one outer fit fold."""
    import numpy as np
    import math

    ids = np.random.default_rng(int(membership["fold"]) + SEED).permutation(
        sorted(membership["fit_ids"])
    ).tolist()
    count = math.ceil(len(ids) * INNER_STOPPING_FRACTION)
    if not 0 < count < len(ids):
        raise ValueError("Fold has insufficient engines for inner stopping validation")
    return {
        "training_ids": sorted(ids[count:]),
        "stopping_ids": sorted(ids[:count]),
    }


def _fold_assignments(train):
    import numpy as np

    ids = sorted(train["engine_id"].unique().tolist())
    if len(ids) < FOLD_COUNT:
        raise ValueError("At least three engines are required for grouped CV")
    permutation = np.random.default_rng(SEED).permutation(ids).tolist()
    base, remainder = divmod(len(ids), FOLD_COUNT)
    folds, start = [], 0
    for fold in range(1, FOLD_COUNT + 1):
        size = base + (1 if fold <= remainder else 0)
        check_ids = sorted(permutation[start:start + size])
        fit_ids = sorted(set(ids) - set(check_ids))
        start += size
        fits = train.loc[train["engine_id"].isin(fit_ids)]
        checks = train.loc[train["engine_id"].isin(check_ids)]
        membership = {
            "fold": fold,
            "fit_ids": fit_ids,
            "check_ids": check_ids,
            "fit_rows": int(len(fits)),
            "check_rows": int(len(checks)),
        }
        folds.append({**membership, "sha256": canonical_sha256(membership)})
    if sorted(engine for fold in folds for engine in fold["check_ids"]) != ids:
        raise ValueError("Folds failed to cover training engines once")
    return folds


def _train_split_metadata(train):
    folds = _fold_assignments(train)
    splits = {
        "schema_version": 1,
        "dataset": "FD003",
        "seed": SEED,
        "algorithm": (
            "numpy.random.default_rng(42).permutation(sorted unique training engine IDs); "
            "balanced contiguous slices become frozen check folds 1..3; remaining engines "
            "form each fit fold. All folds are engine-disjoint and cover every training engine once."
        ),
        "namespace": "FD003 train file only; official-test engines use a separate namespace",
        "folds": folds,
    }
    contexts = {}
    for fold in folds:
        check = train.loc[train["engine_id"].isin(fold["check_ids"])]
        fit = train.loc[train["engine_id"].isin(fold["fit_ids"])]
        keys = _select_endpoints(check, seed=SEED, minimum_cycle=WINDOW_SIZE, label="cv_fold")
        keys = keys.astype(int).sort_values("engine_id").reset_index(drop=True)
        records = [
            {**row, "eligible_30_cycle_window": bool(row["cycle"] >= WINDOW_SIZE)}
            for row in keys[["engine_id", "cycle"]].to_dict(orient="records")
        ]
        if not all(row["eligible_30_cycle_window"] for row in records):
            raise ValueError("Frozen CV endpoint lacks a complete 30-cycle window")
        fit_keys = fit.loc[fit["cycle"] >= WINDOW_SIZE, ["engine_id", "cycle"]].copy()
        fit_keys = fit_keys.astype(int).sort_values(["engine_id", "cycle"])
        fit_records = fit_keys.to_dict(orient="records")
        contexts[f"cv_fold_{fold['fold']}"] = {
            "dataset_partition": "train",
            "count": len(records),
            "common_30_cycle_count": len(records),
            "endpoints": records,
            "endpoints_sha256": canonical_sha256(records),
            "common_30_cycle_keys_sha256": canonical_sha256(keys[["engine_id", "cycle"]].to_dict(orient="records")),
            "common_training_window_rows": len(fit_records),
            "common_training_window_keys_sha256": canonical_sha256(fit_records),
        }
    return splits, contexts


def _select_endpoints(history, *, seed, minimum_cycle, label):
    from reliabilityml.evaluation import select_observation_rows

    selected = select_observation_rows(history, seed=seed, minimum_cycle=minimum_cycle)
    keys = selected[["engine_id", "cycle"]].copy()
    if keys["engine_id"].duplicated().any() or keys.empty:
        raise ValueError(f"Invalid frozen {label} endpoints")
    return keys


def freeze_splits_and_endpoints(train, test):
    """Deterministically freeze FD003 grouped CV folds, endpoints and official endpoints."""
    train = observation_inputs(train)
    test = observation_inputs(test)
    splits, contexts = _train_split_metadata(train)
    observed = test.sort_values(["engine_id", "cycle"]).groupby("engine_id", sort=True).tail(1)
    keys = observed[["engine_id", "cycle"]].astype(int).sort_values("engine_id").reset_index(drop=True)
    records = [
        {**row, "eligible_30_cycle_window": bool(row["cycle"] >= WINDOW_SIZE)}
        for row in keys.to_dict(orient="records")
    ]
    if not all(row["eligible_30_cycle_window"] for row in records):
        raise ValueError("Official test endpoint lacks a complete 30-cycle window")
    contexts["official_test"] = {
        "dataset_partition": "test",
        "count": len(records),
        "common_30_cycle_count": len(records),
        "endpoints": records,
        "endpoints_sha256": canonical_sha256(records),
        "common_30_cycle_keys_sha256": canonical_sha256(keys.to_dict(orient="records")),
    }
    endpoints = {
        "schema_version": 1,
        "dataset": "FD003",
        "seed": SEED,
        "minimum_simulated_cycle": WINDOW_SIZE,
        "simulated_algorithm": (
            "select_observation_rows(seed=42, minimum_cycle=30) applied per frozen fold "
            "check-engine set; one deterministic endpoint per check engine. Official test "
            "uses the final observed cycle per test engine; no test labels are embedded."
        ),
        "context_rule": (
            "Identical frozen engine/cycle endpoints are shared by RF and both neural "
            "families within each fold; no model-specific filtering or resampling."
        ),
        "common_30_cycle_rule": (
            "All endpoints have complete causal same-engine windows [cycle-29, cycle]. "
            "All training representations use only rows with cycle >= 30, including "
            "terminal training rows."
        ),
        "feature_rule": FEATURE_SELECTION_RULE,
        "prediction_postprocessing": (
            "Report raw metrics and zero-clipped metrics (clip predictions at zero) for "
            "the identical frozen endpoints; metrics never clip implicitly."
        ),
        "contexts": contexts,
    }
    return splits, endpoints


def load_frozen(expected_checksums_sha256, frozen_dir=None):
    """Validate frozen FD003 checksum anchor, artifacts, provenance sources and runtime."""
    from importlib.metadata import version

    frozen = Path(FROZEN_DIR if frozen_dir is None else frozen_dir)
    checksums_path = frozen / "checksums.json"
    if not isinstance(expected_checksums_sha256, str) or len(expected_checksums_sha256) != 64:
        raise ValueError("Invalid FD003 frozen checksum anchor")
    if checksums_path.is_symlink() or text_hash(checksums_path) != expected_checksums_sha256:
        raise ValueError("FD003 frozen checksum anchor changed")
    checksums = json.loads(checksums_path.read_text())
    if set(checksums.get("files", {})) != {"dataset.json", "splits.json", "endpoints.json"}:
        raise ValueError("Unexpected FD003 frozen artifact set")
    values = {}
    for name, expected in checksums["files"].items():
        path = frozen / name
        if path.is_symlink() or text_hash(path) != expected:
            raise ValueError("FD003 frozen artifact changed")
        values[name] = json.loads(path.read_text())
    dataset = values["dataset.json"]
    runtime = {
        "python": platform.python_version(),
        **{name: version(name) for name in ("numpy", "pandas", "scikit-learn")},
    }
    provenance = dataset.get("provenance", {})
    if runtime != provenance.get("runtime"):
        raise ValueError("FD003 frozen runtime mismatch")
    for name, expected in provenance.get("source_sha256", {}).items():
        path = (ROOT / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(ROOT) or text_hash(path) != expected:
            raise ValueError("FD003 frozen source mismatch")
    return values


def load_training_protocol(source, frozen, expected_files=None, archive_sha256=None):
    """Training file ONLY; never parse test_FD003 or RUL_FD003 during training."""
    source = Path(source)
    expected_files = EXPECTED_FILES if expected_files is None else expected_files
    archive_sha256 = ARCHIVE_SHA256 if archive_sha256 is None else archive_sha256
    dataset, splits, endpoints = frozen["dataset.json"], frozen["splits.json"], frozen["endpoints.json"]
    train_expected = expected_files["train_FD003.txt"]
    before = source_fingerprint(source, archive_sha256 if _source_kind(source) == "zip" else None)
    data = _read_member(source, "train_FD003.txt", archive_sha256)
    if file_sha256_bytes(data) != train_expected["sha256"]:
        raise ValueError("Training dataset hash mismatch")
    history = _parse_history_bytes(data, "train_FD003.txt", train_expected)
    if dataset["files"]["train_FD003.txt"]["sha256"] != train_expected["sha256"]:
        raise ValueError("Frozen training dataset receipt mismatch")
    target = dataset["target"]
    if (
        target["cap"] is not None
        or target["training"] != "engine final recorded cycle minus observed cycle"
        or target["units"] != "operating cycles"
    ):
        raise ValueError("Target definition mismatch")
    recomputed_splits, recomputed_contexts = _train_split_metadata(history)
    if splits != recomputed_splits:
        raise ValueError("Frozen FD003 folds do not replay")
    for name, context in recomputed_contexts.items():
        if endpoints["contexts"].get(name) != context:
            raise ValueError("Frozen FD003 endpoint context mismatch")
    after = source_fingerprint(source, archive_sha256 if _source_kind(source) == "zip" else None)
    if after != before:
        raise ValueError("FD003 source changed while reading training protocol")
    return history, frozen


def verify_training_source_unchanged(source, frozen, expected_files=None, archive_sha256=None):
    source = Path(source)
    expected_files = EXPECTED_FILES if expected_files is None else expected_files
    archive_sha256 = ARCHIVE_SHA256 if archive_sha256 is None else archive_sha256
    before = source_fingerprint(source, archive_sha256 if _source_kind(source) == "zip" else None)
    data = _read_member(source, "train_FD003.txt", archive_sha256)
    if file_sha256_bytes(data) != expected_files["train_FD003.txt"]["sha256"]:
        raise ValueError("Training dataset changed")
    after = source_fingerprint(source, archive_sha256 if _source_kind(source) == "zip" else None)
    if before != after:
        raise ValueError("FD003 source changed during case")
    return expected_files["train_FD003.txt"]["sha256"]


def prepare_fold(history, membership, context, expected_inner=None):
    """Build one leakage-safe FD003 fold; outer labels are never features or selectors."""
    import numpy as np
    import pandas as pd

    from reliabilityml.evaluation import select_observation_rows

    clean = observation_inputs(history)
    if context.get("dataset_partition") != "train":
        raise ValueError("Expected training-fold context")
    if set(membership["fit_ids"]) & set(membership["check_ids"]):
        raise ValueError("Overlapping outer fit/check engines")
    if canonical_sha256(context.get("endpoints")) != context.get("endpoints_sha256"):
        raise ValueError("Frozen endpoint records changed")

    fit = clean.loc[clean["engine_id"].isin(membership["fit_ids"])].copy()
    if (
        len(fit) != membership["fit_rows"]
        or sorted(fit["engine_id"].unique().tolist()) != sorted(membership["fit_ids"])
    ):
        raise ValueError("Outer training eligibility mismatch")

    keys = pd.DataFrame(context["endpoints"])[["engine_id", "cycle"]].astype(int)
    if len(keys) != context.get("count") or keys["engine_id"].duplicated().any():
        raise ValueError("Invalid frozen outer endpoints")
    if set(keys["engine_id"]) != set(membership["check_ids"]):
        raise ValueError("Incomplete outer endpoints")
    if (keys["cycle"] < WINDOW_SIZE).any():
        raise ValueError("Frozen endpoint lacks a complete 30-cycle window")
    keys = keys.sort_values("engine_id").reset_index(drop=True)
    key_records = keys.to_dict(orient="records")
    if (
        len(keys) != context.get("common_30_cycle_count")
        or canonical_sha256(key_records) != context.get("common_30_cycle_keys_sha256")
    ):
        raise ValueError("Frozen common evaluation endpoints changed")

    check_ids = set(membership["check_ids"])
    check_full = clean.loc[clean["engine_id"].isin(check_ids)].copy()
    limits = keys.set_index("engine_id")["cycle"]
    check = check_full.loc[check_full["cycle"] <= check_full["engine_id"].map(limits)].copy()
    if set(check["engine_id"]) != check_ids:
        raise ValueError("Missing check engine observations")
    endpoint_max = check.groupby("engine_id")["cycle"].max().to_dict()
    if endpoint_max != limits.to_dict():
        raise ValueError("Frozen endpoint absent from check engine prefix")

    # Dataset-specific selection uses only canonical fit-fold observations.
    spec = select_feature_spec(fit)
    channels = list(spec["channels"])
    train_x, ends = build_selected_windows(fit, channels, WINDOW_SIZE)
    training_keys = fit.loc[ends, ["engine_id", "cycle"]].astype(int)
    if (training_keys["cycle"] < MINIMUM_TRAINING_CYCLE).any():
        raise ValueError("Training window before cycle 30")
    train_records = training_keys.to_dict(orient="records")
    if (
        len(train_records) != context.get("common_training_window_rows")
        or canonical_sha256(train_records) != context.get("common_training_window_keys_sha256")
    ):
        raise ValueError("Frozen common training-window keys changed")
    if not 0 < len(ends) < 20000:
        raise ValueError("Training window count outside safe bounds")

    final_cycle = clean.groupby("engine_id")["cycle"].max()
    y = (
        fit.loc[ends, "engine_id"].map(final_cycle).to_numpy(dtype=np.int64)
        - fit.loc[ends, "cycle"].to_numpy(dtype=np.int64)
    ).astype(np.float32)
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Invalid training RUL")

    inner = inner_membership(membership)
    if expected_inner is not None and inner != expected_inner:
        raise ValueError("Inner engine memberships changed")
    stopping = fit.loc[fit["engine_id"].isin(inner["stopping_ids"])].copy()
    stop_keys = select_observation_rows(
        stopping, seed=SEED + int(membership["fold"]), minimum_cycle=WINDOW_SIZE
    )[["engine_id", "cycle"]].astype(int)
    stop_keys = stop_keys.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    lookup = {
        (int(engine), int(cycle)): index
        for index, (engine, cycle) in enumerate(training_keys.itertuples(index=False, name=None))
    }
    try:
        stop_positions = np.asarray(
            [lookup[(int(e), int(c))] for e, c in stop_keys.itertuples(index=False, name=None)],
            dtype=np.int64,
        )
    except KeyError as error:
        raise ValueError("Inner stopping endpoint absent from fit windows") from error
    inner_positions = np.flatnonzero(
        training_keys["engine_id"].isin(inner["training_ids"]).to_numpy()
    ).astype(np.int64)
    if not 0 < len(inner_positions) < len(training_keys) or not 0 < len(stop_positions) < 20:
        raise ValueError("Invalid inner stopping counts")

    check_x, check_ends = build_selected_windows(check, channels, WINDOW_SIZE)
    check_rows = check.loc[check_ends, ["engine_id", "cycle"]].astype(int)
    check_lookup = {
        (int(engine), int(cycle)): index
        for index, (engine, cycle) in enumerate(check_rows.itertuples(index=False, name=None))
    }
    try:
        positions = [check_lookup[(int(e), int(c))] for e, c in keys.itertuples(index=False, name=None)]
    except KeyError as error:
        raise ValueError("Frozen evaluation endpoint missing from check windows") from error
    eval_x = np.ascontiguousarray(check_x[positions]).astype(np.float32)
    targets = (
        keys["engine_id"].map(final_cycle).to_numpy(dtype=np.int64)
        - keys["cycle"].to_numpy(dtype=np.int64)
    ).astype(np.float64)
    if not np.isfinite(targets).all() or (targets < 0).any():
        raise ValueError("Invalid endpoint RUL")

    fit_tabular = build_selected_tabular(fit, spec)
    rf_x = np.ascontiguousarray(fit_tabular.loc[ends].to_numpy(dtype=np.float32))
    check_tabular = build_selected_tabular(check, spec)
    check_tabular_windows = check_tabular.loc[check_ends].to_numpy(dtype=np.float32)
    rf_eval_x = np.ascontiguousarray(check_tabular_windows[positions]).astype(np.float32)

    identity = {
        "training_keys_sha256": canonical_sha256(train_records),
        "endpoint_keys_sha256": canonical_sha256(key_records),
        "fit_rows": int(len(ends)),
        "fit_history_rows": int(len(fit)),
        "sample_count": int(len(keys)),
        "check_engine_ids": keys["engine_id"].astype(int).tolist(),
        "inner_membership_sha256": canonical_sha256(inner),
        "inner_training_rows": int(len(inner_positions)),
        "inner_endpoint_keys_sha256": canonical_sha256(stop_keys.to_dict(orient="records")),
        "channels": channels,
        "channels_sha256": canonical_sha256(channels),
        "rf_features": list(spec["rf_features"]),
        "rf_features_sha256": canonical_sha256(spec["rf_features"]),
        "selected_sensors": list(spec["sensors"]),
        "dropped_channels": list(spec["dropped_channels"]),
        "feature_selection": spec["selection"],
    }
    arrays = {
        "train_x": np.ascontiguousarray(train_x).astype(np.float32),
        "train_y": y,
        "inner_indices": inner_positions,
        "stop_x": np.ascontiguousarray(train_x[stop_positions]).astype(np.float32),
        "stop_y": y[stop_positions],
        "eval_x": eval_x,
        "rf_x": rf_x,
        "rf_eval_x": rf_eval_x,
    }
    for name, value in arrays.items():
        expected_dtype = np.int64 if name == "inner_indices" else np.float32
        if value.dtype != expected_dtype or not np.isfinite(value).all():
            raise ValueError(f"Invalid prepared array: {name}")
    return arrays, targets, identity
