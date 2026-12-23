"""Targeted tests for M08 demo data: schema, public-field allowlist, model identity, and monitoring replay.

Verifies only safe public fields are exported and no secrets, host paths,
or private records leak into the showcase data.
"""

import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "site" / "data" / "demo_data.json"
SUMMARY = ROOT / "site" / "data" / "demo_summary.json"
MONITORING = ROOT / "site" / "data" / "monitoring_replay.json"

# Safe public field allowlist for each example
EXAMPLE_ALLOWLIST = {
    "engine_id", "through_cycle", "observed_cycles", "predicted_rul_cycles",
    "sensors", "model_identity", "model_artifact_sha256", "source_dataset",
    "source_partition", "source_file", "feature_count",
}
SENSOR_KEY_ALLOWLIST = {
    "sensor_2", "sensor_3", "sensor_4", "sensor_6", "sensor_7", "sensor_8",
    "sensor_9", "sensor_11", "sensor_12", "sensor_13", "sensor_14", "sensor_15",
    "sensor_17", "sensor_20", "sensor_21",
}
MODEL_IDENTITY_KEYS = {"model_name", "model_version", "model_id", "run_id", "sha256"}


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_demo_data_exists():
    assert DATA.is_file()


def test_demo_data_schema_version():
    data = _load(DATA)
    assert data.get("schema_version") == 1


def test_demo_data_model_identity_matches_champion():
    data = _load(DATA)
    identity = data["model_identity"]
    assert identity["model_name"] == "ReliabilityML-FD001-RUL"
    assert identity["model_version"] == "2"
    assert identity["model_id"] == "m-a1b25acf5e3b414c87b28db2e7d068d7"
    assert identity["run_id"] == "76f8cec63df847fd9dd0889f2253f5c2"
    assert identity["sha256"] == "437d2c985cfb9abaac766f9090c5edda622efedf542ce5efb82b8effd2faf661"
    assert data["model_artifact_sha256"] == identity["sha256"]


def test_demo_data_examples_only_public_fields():
    data = _load(DATA)
    assert isinstance(data["examples"], list)
    assert len(data["examples"]) >= 1
    for ex in data["examples"]:
        assert set(ex.keys()) <= EXAMPLE_ALLOWLIST, f"Unexpected keys: {set(ex) - EXAMPLE_ALLOWLIST}"
        assert isinstance(ex["engine_id"], int) and ex["engine_id"] > 0
        assert isinstance(ex["through_cycle"], int) and ex["through_cycle"] >= 1
        assert isinstance(ex["predicted_rul_cycles"], (int, float))
        assert ex["predicted_rul_cycles"] >= 0
        assert isinstance(ex["sensors"], dict)
        assert set(ex["sensors"].keys()) <= SENSOR_KEY_ALLOWLIST
        for s, v in ex["sensors"].items():
            assert isinstance(v, (int, float))
        assert set(ex["model_identity"].keys()) <= MODEL_IDENTITY_KEYS


def test_demo_data_no_secrets_or_paths():
    text = DATA.read_text(encoding="utf-8")
    assert "RELIABILITYML_API_KEY" not in text
    assert "sk-" not in text
    assert "C:\\" not in text
    assert "/Users/" not in text
    assert "/var/" not in text
    assert "local_models" not in text
    assert "mlflow.db" not in text
    assert "events.sqlite3" not in text


def test_demo_summary_consistent_with_data():
    data = _load(DATA)
    summary = _load(SUMMARY)
    assert summary["model_identity"] == data["model_identity"]
    assert summary["model_artifact_sha256"] == data["model_artifact_sha256"]
    data_ids = {(e["engine_id"], e["through_cycle"]) for e in data["examples"]}
    summary_ids = {(e["engine_id"], e["through_cycle"]) for e in summary["examples"]}
    assert data_ids == summary_ids


def test_demo_summary_cv_reference_metrics_match_m02():
    summary = _load(SUMMARY)
    cv = summary["cv_reference"]
    assert cv["endpoint_count"] == 80
    assert abs(cv["pooled_mae"] - 24.043822720202854) < 1e-9
    assert abs(cv["pooled_rmse"] - 33.69290936747111) < 1e-9
    assert abs(cv["pooled_mean_signed_error"] - 7.48456863261457) < 1e-9
    assert "m02-b-batch2-v2-full/verification.json" in cv["source"]
    assert "NOT mean squared error" in cv["metric_definitions"]["pooled_mean_signed_error"]


def test_demo_summary_no_mse_labeling():
    summary = _load(SUMMARY)
    text = json.dumps(summary)
    assert "mean_squared_error" not in text
    assert '"MSE"' not in text
    assert '"MSE :' not in text


def test_site_html_files_exist():
    for name in ("index.html", "explore.html", "engineering.html", "style.css", "app.js"):
        assert (ROOT / "site" / name).is_file(), f"Missing site/{name}"


def test_index_includes_app_js():
    """Overview page must load app.js so metrics and identity cards render."""
    text = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    assert '<script src="app.js"></script>' in text


def test_index_has_metric_and_identity_elements():
    """Overview page must have DOM targets for eval-summary and model-identity."""
    text = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    assert 'id="eval-summary"' in text
    assert 'id="model-identity"' in text


def test_app_js_has_render_functions():
    """app.js must define renderEvalSummary and renderModelIdentity."""
    text = (ROOT / "site" / "app.js").read_text(encoding="utf-8")
    assert "function renderEvalSummary" in text
    assert "function renderModelIdentity" in text


def test_champion_metrics_are_headline():
    summary = _load(SUMMARY)
    c = summary["champion_evaluation"]
    assert c["dataset"] == "FD001"
    assert c["partition"] == "official_test"
    assert c["endpoint_count"] == 100
    assert abs(c["mae"] - 20.581004155788474) < 1e-9
    assert abs(c["rmse"] - 28.95797029459798) < 1e-9
    assert abs(c["mean_signed_error"] - 11.078248738947694) < 1e-9
    assert "m02-a-batch2/evaluation.json" in c["source"]
    assert c["metric_definitions"]["mean_signed_error"].endswith("NOT mean squared error.")
    assert "pooled_mse" not in json.dumps(c)
    assert "pooled_mean_squared_error" not in json.dumps(c)


def test_demo_data_has_model_identity_and_examples():
    """demo_data.json must provide model_identity and examples for Overview cards."""
    data = _load(DATA)
    assert "model_identity" in data
    assert data["model_identity"]["model_name"] == "ReliabilityML-FD001-RUL"
    assert data["model_identity"]["model_version"] == "2"
    assert data["model_identity"]["sha256"] == "437d2c985cfb9abaac766f9090c5edda622efedf542ce5efb82b8effd2faf661"
    assert isinstance(data["examples"], list)
    assert len(data["examples"]) >= 1
    for ex in data["examples"]:
        assert "engine_id" in ex and "through_cycle" in ex and "predicted_rul_cycles" in ex
        assert "sensors" in ex and isinstance(ex["sensors"], dict)


def test_demo_summary_has_champion_and_cv():
    """demo_summary.json must provide champion_evaluation and cv_reference for Overview metrics."""
    summary = _load(SUMMARY)
    assert "champion_evaluation" in summary
    assert "cv_reference" in summary
    c = summary["champion_evaluation"]
    assert c["partition"] == "official_test"
    assert c["endpoint_count"] == 100
    assert abs(c["mae"] - 20.581004155788474) < 1e-9
    assert abs(c["rmse"] - 28.95797029459798) < 1e-9
    assert abs(c["mean_signed_error"] - 11.078248738947694) < 1e-9
    cv = summary["cv_reference"]
    assert cv["endpoint_count"] == 80
    assert abs(cv["pooled_mae"] - 24.043822720202854) < 1e-9
    assert abs(cv["pooled_rmse"] - 33.69290936747111) < 1e-9
    assert abs(cv["pooled_mean_signed_error"] - 7.48456863261457) < 1e-9


def test_app_js_loads_both_json_files():
    """app.js must fetch both demo_data.json and demo_summary.json."""
    text = (ROOT / "site" / "app.js").read_text(encoding="utf-8")
    assert 'fetch("data/demo_data.json")' in text
    assert 'fetch("data/demo_summary.json")' in text


def test_app_js_binds_metrics_to_demo_summary():
    """renderEvalSummary must read from demoSummary, not demoData."""
    text = (ROOT / "site" / "app.js").read_text(encoding="utf-8")
    assert "const c = demoSummary.champion_evaluation;" in text
    assert "const cv = demoSummary.cv_reference;" in text
    assert "demoData.champion_evaluation" not in text
    assert "demoData.cv_reference" not in text


def test_no_model_binaries_in_site():
    site_files = list((ROOT / "site").rglob("*"))
    for f in site_files:
        if f.is_file():
            assert f.suffix.lower() not in (".skops", ".pkl", ".bin", ".db", ".sqlite", ".sqlite3"), f"Binary in site: {f}"


def test_monitoring_data_exists():
    assert MONITORING.is_file()


def test_monitoring_data_schema():
    m = _load(MONITORING)
    assert m.get("schema_version") == 1
    assert "disclaimer" in m
    assert "Simulated" in m["disclaimer"]
    assert "not real telemetry" in m["disclaimer"]


def test_monitoring_normal_zero_alerts():
    m = _load(MONITORING)
    n = m["normal"]
    assert n["alert_count"] == 0
    assert n["total_columns"] == 18
    assert n["state"] == "no_alert"
    assert not any(item["alert"] for item in n["items"])


def test_monitoring_controlled_shift_one_alert():
    m = _load(MONITORING)
    s = m["controlled_shift"]
    assert s["alert_count"] == 1
    assert s["total_columns"] == 18
    assert s["state"] == "alert"
    assert s["alert_column"] == "sensor_2"
    assert s["sensor_2_alert"] is True
    assert s["sensor_2_shift_in_reference_std"] >= 1.0
    # Exactly one column (sensor_2) should alert
    alert_columns = [item["column"] for item in s["items"] if item["alert"]]
    assert alert_columns == ["sensor_2"]


def test_monitoring_no_secrets():
    text = MONITORING.read_text(encoding="utf-8")
    assert "RELIABILITYML_API_KEY" not in text
    assert "sk-" not in text
    assert "C:\\" not in text
    assert "/Users/" not in text
    assert "/var/" not in text
    assert "local_models" not in text
    assert "mlflow.db" not in text
    assert "events.sqlite3" not in text
