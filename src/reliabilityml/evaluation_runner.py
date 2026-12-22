"""Fail-closed, prediction-only evaluation of the pinned FD001 RF export."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time


ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "configs/evaluation/fd001-v1"
TRUST = ROOT / "configs/evaluation/fd001-champion-export.json"
MODEL_SHA256 = "437d2c985cfb9abaac766f9090c5edda622efedf542ce5efb82b8effd2faf661"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_hash(path):
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def validate_export(directory, trust=None):
    """Verify every export byte before deserialization; reject alternate models."""
    trust = json.loads(TRUST.read_text()) if trust is None else trust
    if trust.get("schema_version") != 1 or trust["files"].get("model.skops") != MODEL_SHA256:
        raise ValueError("Unapproved model identity")
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Expected a regular local model export directory")
    if {path.name for path in directory.iterdir()} != set(trust["files"]):
        raise ValueError("Model export file set mismatch")
    for name, expected in trust["files"].items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or sha256(path) != expected:
            raise ValueError("Model export checksum mismatch")
    return trust


def validate_protocol(raw_dir, frozen=FROZEN):
    """Replay all frozen IDs/endpoints/targets and source hashes before loading."""
    from reliabilityml.evaluation_foundation import verify_fd001, freeze_splits_and_endpoints
    frozen = Path(frozen)
    checksums = json.loads((frozen / "checksums.json").read_text())
    if checksums.get("schema_version") != 1 or set(checksums["files"]) != {"dataset.json", "splits.json", "endpoints.json"}:
        raise ValueError("Unrecognized frozen manifest set")
    for name, expected in checksums["files"].items():
        if text_hash(frozen / name) != expected:
            raise ValueError("Frozen manifest checksum mismatch")
    dataset = json.loads((frozen / "dataset.json").read_text())
    splits = json.loads((frozen / "splits.json").read_text())
    endpoints = json.loads((frozen / "endpoints.json").read_text())
    if any(item.get("schema_version") != 1 for item in (dataset, splits, endpoints)):
        raise ValueError("Unrecognized protocol version")
    provenance = dataset["provenance"]
    for name, expected in provenance["source_sha256"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or text_hash(path) != expected:
            raise ValueError("Frozen source provenance mismatch")
    runtime = {"python": platform.python_version(), **{name: version(name) for name in ("numpy", "pandas", "scikit-learn")}}
    if runtime != provenance["runtime"]:
        raise ValueError("Frozen runtime mismatch")
    actual_dataset, train, test = verify_fd001(Path(raw_dir))
    if actual_dataset != {key: value for key, value in dataset.items() if key != "provenance"}:
        raise ValueError("Dataset schema, counts or target definition mismatch")
    actual_splits, actual_endpoints = freeze_splits_and_endpoints(train, test)
    if splits != actual_splits or endpoints != actual_endpoints:
        raise ValueError("Frozen split or endpoint protocol mismatch")
    return test, endpoints["contexts"]["official_test"], {
        "schema_versions": {"dataset": 1, "splits": 1, "endpoints": 1},
        "manifest_text_sha256": {name: text_hash(frozen / name) for name in (*checksums["files"], "checksums.json")},
        "raw_file_sha256": {name: value["sha256"] for name, value in dataset["files"].items()},
        "runtime": runtime,
    }


def endpoint_features(history, context):
    """Use only frozen, observed prefixes; labels cannot enter these columns."""
    import pandas as pd
    from reliabilityml.evaluation_foundation import truncate_at_endpoints, align_endpoint_results
    from reliabilityml.features import build_std_features
    keys = pd.DataFrame(context["endpoints"])[["engine_id", "cycle"]]
    if context["dataset_partition"] != "test" or context["count"] != 100 or len(keys) != 100:
        raise ValueError("Only the 100 official test endpoints are eligible")
    if keys["engine_id"].tolist() != list(range(1, 101)):
        raise ValueError("Official endpoint engine IDs mismatch")
    truncated = truncate_at_endpoints(history, keys)
    features = build_std_features(truncated)
    keyed = features.assign(engine_id=truncated["engine_id"])
    wanted = pd.MultiIndex.from_frame(keys)
    selected = keyed.set_index(["engine_id", "cycle"]).loc[wanted].reset_index()
    selected = align_endpoint_results(keys, selected)
    # Restore precisely the existing 48-column order, including cycle.
    return keys, selected.loc[:, features.columns]


def validate_model_schema(model, columns):
    from sklearn.ensemble import RandomForestRegressor
    if type(model) is not RandomForestRegressor:
        raise ValueError("Expected the pinned RandomForestRegressor")
    if getattr(model, "n_features_in_", None) != 48 or list(getattr(model, "feature_names_in_", [])) != list(columns):
        raise ValueError("Model feature schema mismatch")


def score_official(model, features, keys, answer_loader):
    """Predict before opening scoring labels; never fit or preprocess labels."""
    import numpy as np
    from reliabilityml.evaluation_metrics import endpoint_metrics
    predictions = np.asarray(model.predict(features), dtype=float)
    if predictions.shape != (100,) or not np.isfinite(predictions).all():
        raise ValueError("Invalid official predictions")
    predictions = np.maximum(predictions, 0)  # Recorded V1 evaluation convention.
    answers = answer_loader()
    if list(answers.index) != keys["engine_id"].tolist():
        raise ValueError("Scoring-label engine alignment mismatch")
    return endpoint_metrics(answers.to_numpy(), predictions), predictions


def load_trusted_model(model_dir):
    """Load only the pinned RF48 export after byte, metadata and type checks."""
    trust = validate_export(model_dir)
    from reliabilityml.features import BASE_FEATURES, SENSORS
    columns = BASE_FEATURES + [f"{s}_mean_5" for s in SENSORS] + [f"{s}_std_5" for s in SENSORS]
    import skops.io as sio
    import yaml
    metadata = yaml.safe_load((Path(model_dir) / "MLmodel").read_text())
    registered = yaml.safe_load((Path(model_dir) / "registered_model_meta").read_text())
    flavor = metadata["flavors"]["sklearn"]
    if (metadata["model_id"] != trust["model_id"] or metadata["run_id"] != trust["run_id"]
            or registered != {"model_name": trust["model_name"], "model_version": trust["model_version"]}
            or flavor["serialization_format"] != "skops" or flavor["code"] is not None
            or flavor["sklearn_version"] != trust["sklearn_version"]
            or flavor["pickled_model"] != "model.skops"
            or flavor["skops_trusted_types"] != trust["trusted_types"]):
        raise ValueError("Trusted export metadata mismatch")
    signature = json.loads(metadata["signature"]["inputs"])
    if [column["name"] for column in signature] != columns:
        raise ValueError("Export signature mismatch before model loading")
    model_path = Path(model_dir) / "model.skops"
    model_bytes = model_path.read_bytes()
    if hashlib.sha256(model_bytes).hexdigest() != MODEL_SHA256:
        raise ValueError("Model export checksum mismatch")
    if set(sio.get_untrusted_types(data=model_bytes)) != set(trust["trusted_types"]):
        raise ValueError("Unexpected serialized types")
    validate_export(model_dir)
    model = sio.loads(model_bytes, trusted=trust["trusted_types"])
    validate_model_schema(model, columns)
    validate_export(model_dir)
    return model


def evaluate(raw_dir, model_dir):
    """Called only within the bounded worker, never through the API runtime."""
    start = time.monotonic()
    test, context, provenance = validate_protocol(raw_dir)
    trust = validate_export(model_dir)
    keys, features = endpoint_features(test, context)
    model = load_trusted_model(model_dir)
    # Runtime concurrency only: no fitting or learned-parameter modification.
    model.n_jobs = 4
    from threadpoolctl import threadpool_limits, threadpool_info
    from reliabilityml.data import load_test_rul
    from reliabilityml.evaluation_supervisor import process_affinity
    with threadpool_limits(limits=4):
        pools = [{key: pool.get(key) for key in ("internal_api", "prefix", "num_threads")} for pool in threadpool_info()]
        if any(pool["num_threads"] > 4 for pool in pools) or process_affinity().bit_count() > 4:
            raise ValueError("CPU controls not applied")
        metrics, predictions = score_official(model, features, keys, lambda: load_test_rul(Path(raw_dir) / "RUL_FD001.txt"))
    # Verify mutable external inputs again after prediction; no registry is opened.
    validate_export(model_dir)
    from reliabilityml.evaluation_foundation import EXPECTED_FILES
    if any(sha256(Path(raw_dir) / name) != item["sha256"] for name, item in EXPECTED_FILES.items()):
        raise ValueError("Dataset changed during evaluation")
    return {
        "schema_version": 1, "status": "PASS", "assessment": "previously examined/descriptive",
        "dataset_partition": "official_test", "engine_count": 100, "sample_count": 100,
        "metrics": metrics,
        "historical_comparison": {
            "mae": 20.58, "rmse": 28.96,
            "mae_delta": metrics["mae"] - 20.58, "rmse_delta": metrics["rmse"] - 28.96,
            "matches_historical_to_2dp": round(metrics["mae"], 2) == 20.58 and round(metrics["rmse"], 2) == 28.96,
        },
        "engine_1_cycle_31_predicted_rul": round(float(predictions[0]), 2),
        "development_assessment": {"status": "unavailable", "engine_count": 20, "reason": "Champion trained on all 100 training engines; no eligible held-out model supplied"},
        "model": {key: trust[key] for key in ("model_name", "model_version", "model_id", "run_id", "files")},
        "trust_manifest_sha256": text_hash(TRUST), "protocol": provenance,
        "endpoint_keys_sha256": context["endpoints_sha256"],
        "feature_names": features.columns.tolist(), "prediction_postprocessing": "maximum(prediction, 0), identical to V1 evaluation scripts",
        "threadpools": pools, "worker_wall_seconds": time.monotonic() - start,
        "runtime": {**provenance["runtime"], **{name: version(name) for name in ("skops", "threadpoolctl", "PyYAML")}},
        "operating_system": {"system": platform.system(), "release": platform.release(), "version": platform.version()},
        "limitations": [
            "Official test previously examined; descriptive reproduction, not independent validation",
            "No development/OOF scoring with an all-100-engine-trained model",
            "Memory monitored as peak committed job bytes; no memory cap enforced",
            "Resource/process containment is not a sandbox for untrusted code",
            "No new generalization, statistical significance or production claims",
            "Parallel forest reduction order can cause floating-point roundoff; historical comparison uses two decimal places",
        ],
    }
