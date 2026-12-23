"""Generate verified monitoring replay data for M08 showcase.

Computes Normal vs Controlled Shift using the monitoring contract on real
FD001 test data. No invented telemetry — computed once and exported as static
JSON for the client-side showcase. Explicit simulated-shift disclaimer included.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
os.environ["RELIABILITYML_MODEL_URI"] = r"C:\Users\ikhwa\ReliabilityML\local_models\v2"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from reliabilityml.data import load_history
from reliabilityml.features import build_std_features, SENSORS, BASE_FEATURES
from reliabilityml.evaluation_runner import TRUST, MODEL_SHA256, load_trusted_model
from reliabilityml.monitoring_contract import (
    COLUMNS, reference_contract, evaluate_reference, approved_identity,
)

MODEL_DIR = Path(os.environ["RELIABILITYML_MODEL_URI"])
TEST_DATA = Path(r"C:\Users\ikhwa\ReliabilityML\data\raw\test_FD001.txt")
OUT_DIR = Path(__file__).resolve().parents[1] / "site" / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Verify model artifact
model_bytes = (MODEL_DIR / "model.skops").read_bytes()
model_hash = hashlib.sha256(model_bytes).hexdigest()
assert model_hash == MODEL_SHA256, f"Model hash mismatch: {model_hash}"

# Load model and data
trust = json.loads(TRUST.read_text())
model = load_trusted_model(str(MODEL_DIR))
identity = approved_identity()

history = load_history(str(TEST_DATA)).rename(columns={"unit_id": "engine_id"})
columns = BASE_FEATURES + [f"{s}_mean_5" for s in SENSORS] + [f"{s}_std_5" for s in SENSORS]

# Reference cohort: engines 31-60, last observed cycle (matching replay script)
reference_ids = list(range(31, 61))
current_ids = list(range(1, 31))

ref_hist = history.loc[history.engine_id.isin(reference_ids)]
ref_endpoints = ref_hist.groupby("engine_id", sort=True).tail(1)
ref_features = build_std_features(ref_hist).loc[ref_endpoints.index]
ref_frame = ref_endpoints[["engine_id", *COLUMNS[:-1]]].copy()
ref_frame["predicted_rul_cycles"] = [round(float(v), 2) for v in model.predict(ref_features)]
ref_frame = ref_frame[["engine_id", *COLUMNS]]

# Build reference contract
normal_run = "m08-showcase"

reference = reference_contract(
    ref_frame,
    run_id=normal_run,
    source_sha256=hashlib.sha256(TEST_DATA.read_bytes()).hexdigest(),
    selection="last observed endpoint; engines31..60 reference; current1..30; simulated shift demo",
)

# Normal cohort: engines 1-30, last cycle, no sensor shift
cur_hist = history.loc[history.engine_id.isin(current_ids)]
cur_endpoints = cur_hist.groupby("engine_id", sort=True).tail(1)
cur_features = build_std_features(cur_hist).loc[cur_endpoints.index]
normal_frame = cur_endpoints[["engine_id", *COLUMNS[:-1]]].copy()
normal_frame["predicted_rul_cycles"] = [round(float(v), 2) for v in model.predict(cur_features)]
normal_frame = normal_frame[["engine_id", *COLUMNS]]

# Controlled shift cohort: engines 1-30, sensor_2 shifted by 5*ref std
ref_sensor2_std = float(ref_frame["sensor_2"].std())
offset = 5.0 * ref_sensor2_std
shift_frame = normal_frame.copy()
shift_frame["sensor_2"] = shift_frame["sensor_2"] + offset

# Run monitoring evaluation (same run_id as reference, matching replay script pattern)
showcase_run = normal_run
normal_report = evaluate_reference(reference, normal_frame, monitoring_run_id=showcase_run)
shift_report = evaluate_reference(reference, shift_frame, monitoring_run_id=showcase_run)

# Count alerts
normal_alerts = sum(item["alert"] for item in normal_report["items"])
shift_alerts = sum(item["alert"] for item in shift_report["items"])

# Build sensor_2 shift info
sensor2_shift_item = next(
    item for item in shift_report["items"] if item["column"] == "sensor_2"
)

result = {
    "schema_version": 1,
    "disclaimer": "Simulated shift demonstration — not real telemetry, not fault evidence, not real-time inference. Sensor_2 offset applied to a static snapshot of engines 1-30 for illustrative purposes only.",
    "model_identity": identity,
    "model_artifact_sha256": model_hash,
    "source": {
        "dataset": "FD001",
        "partition": "official_test",
        "file": "test_FD001.txt",
        "sha256": hashlib.sha256(TEST_DATA.read_bytes()).hexdigest(),
    },
    "reference": {
        "engine_ids": reference_ids,
        "count": len(reference_ids),
        "selection": "last observed endpoint; engines 31-60",
    },
    "normal": {
        "engine_ids": current_ids,
        "count": len(current_ids),
        "sensor_2_offset": 0.0,
        "monitoring_run_id": showcase_run,
        "alert_count": normal_alerts,
        "total_columns": len(normal_report["items"]),
        "state": normal_report["state"],
        "items": normal_report["items"],
    },
    "controlled_shift": {
        "engine_ids": current_ids,
        "count": len(current_ids),
        "sensor_2_offset": round(offset, 4),
        "sensor_2_offset_in_reference_std": round(offset / ref_sensor2_std, 4),
        "monitoring_run_id": showcase_run,
        "alert_column": "sensor_2",
        "alert_count": shift_alerts,
        "total_columns": len(shift_report["items"]),
        "state": shift_report["state"],
        "sensor_2_shift_in_reference_std": round(sensor2_shift_item["shift_in_reference_std"], 4),
        "sensor_2_alert": sensor2_shift_item["alert"],
        "items": shift_report["items"],
    },
}

OUT_DIR.joinpath("monitoring_replay.json").write_text(json.dumps(result, indent=2))

print(json.dumps({
    "status": "ok",
    "normal_alerts": normal_alerts,
    "shift_alerts": shift_alerts,
    "sensor_2_offset": round(offset, 4),
    "sensor_2_shift_std": round(sensor2_shift_item["shift_in_reference_std"], 4),
    "output_dir": str(OUT_DIR),
}, indent=2))
