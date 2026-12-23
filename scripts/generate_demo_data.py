"""Generate verified demo data for the M08 static showcase.

Exports safe public fields only: engine/cycle identifiers, selected sensor
readings, recorded RF48 predictions, model identity and evidence metadata.
No API keys, host paths, SQLite contents or private records.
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
import skops.io as sio
import yaml

from reliabilityml.data import load_history
from reliabilityml.features import build_std_features, SENSORS, BASE_FEATURES
from reliabilityml.evaluation_runner import TRUST, MODEL_SHA256, load_trusted_model
from reliabilityml.monitoring_contract import approved_identity

MODEL_DIR = Path(os.environ["RELIABILITYML_MODEL_URI"])
TEST_DATA = Path(r"C:\Users\ikhwa\ReliabilityML\data\raw\test_FD001.txt")
OUT_DIR = Path(__file__).resolve().parents[1] / "site" / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Select engines across RUL ranges: early (high RUL), mid, late (low RUL)
# Use known endpoint cycles where we can verify against the official test endpoints
DEMO_SELECTIONS = [
    {"engine_id": 1,  "through_cycle": 31},
    {"engine_id": 5,  "through_cycle": 100},
    {"engine_id": 10, "through_cycle": 200},
    {"engine_id": 20, "through_cycle": 250},
    {"engine_id": 50, "through_cycle": 150},
]

# Load model
trust = json.loads(TRUST.read_text())
model = load_trusted_model(str(MODEL_DIR))
identity = approved_identity()

# Load test history
history = load_history(str(TEST_DATA)).rename(columns={"unit_id": "engine_id"})

# Verify model artifact hash
model_bytes = (MODEL_DIR / "model.skops").read_bytes()
model_hash = hashlib.sha256(model_bytes).hexdigest()
assert model_hash == MODEL_SHA256, f"Model hash mismatch: {model_hash}"

columns = BASE_FEATURES + [f"{s}_mean_5" for s in SENSORS] + [f"{s}_std_5" for s in SENSORS]

results = []
for sel in DEMO_SELECTIONS:
    engine_id = sel["engine_id"]
    through_cycle = sel["through_cycle"]
    eng = history[history["engine_id"] == engine_id]
    prefix = eng[eng["cycle"] <= through_cycle]
    if prefix.empty:
        continue
    features = build_std_features(prefix)
    row = features.iloc[[-1]]
    pred = float(model.predict(row)[0])
    pred = max(pred, 0.0)
    # Extract selected safe public sensor readings
    last_row = prefix.iloc[-1]
    sensors = {s: float(last_row[s]) for s in SENSORS}
    results.append({
        "engine_id": int(engine_id),
        "through_cycle": int(through_cycle),
        "observed_cycles": int(eng["cycle"].max()),
        "predicted_rul_cycles": round(pred, 2),
        "sensors": sensors,
        "model_identity": identity,
        "model_artifact_sha256": model_hash,
        "source_dataset": "FD001",
        "source_partition": "official_test",
        "source_file": "test_FD001.txt",
        "feature_count": len(columns),
    })

demo = {
    "schema_version": 1,
    "model_identity": identity,
    "model_artifact_sha256": model_hash,
    "source": {
        "dataset": "FD001",
        "partition": "official_test",
        "file": "test_FD001.txt",
        "sha256": hashlib.sha256(TEST_DATA.read_bytes()).hexdigest(),
    },
    "feature_count": len(columns),
    "examples": results,
}
OUT_DIR.joinpath("demo_data.json").write_text(json.dumps(demo, indent=2))

# Also export a summary for the Overview page
summary = {
    "schema_version": 1,
    "model_identity": identity,
    "model_artifact_sha256": model_hash,
    "evaluation": {
        "pooled_mae": 24.043822720202854,
        "pooled_rmse": 33.69290936747111,
        "pooled_mean_signed_error": 7.48456863261457,
        "engine_count": 80,
        "source": "M02 Batch 2 verified evaluation (evidence/m02-b-batch2-v2-full/verification.json)",
    },
    "examples": [
        {
            "engine_id": r["engine_id"],
            "through_cycle": r["through_cycle"],
            "predicted_rul_cycles": r["predicted_rul_cycles"],
        }
        for r in results
    ],
}
OUT_DIR.joinpath("demo_summary.json").write_text(json.dumps(summary, indent=2))

print(json.dumps({
    "status": "ok",
    "examples": len(results),
    "model_hash": model_hash,
    "output_dir": str(OUT_DIR),
}, indent=2))
