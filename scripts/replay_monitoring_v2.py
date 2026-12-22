"""One disposable, bounded FD001 monitoring replay; no training or live DB use."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

from reliabilityml.evaluation_supervisor import bounded_environment, supervise


def worker(model_dir, raw_dir, result_path):
    from contextlib import closing
    import os
    import sqlite3
    import time
    import uuid
    from unittest.mock import patch
    import numpy as np
    import pandas as pd
    from fastapi.testclient import TestClient
    from threadpoolctl import threadpool_limits
    from reliabilityml import api, model_runtime, monitoring
    from reliabilityml.dashboard_data import _observed_source
    from reliabilityml.evaluation_runner import sha256, validate_export
    from reliabilityml.evaluation_foundation import EXPECTED_FILES
    from reliabilityml.features import build_std_features, SENSORS
    from reliabilityml.monitoring_contract import COLUMNS, reference_contract, evaluate_reference, validate_event_provenance

    start = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    fixed = [model_dir / name for name in validate_export(model_dir)["files"]]
    fixed += [raw_dir / name for name in EXPECTED_FILES]
    registry = model_dir.resolve().parents[1] / "mlflow.db"
    fixed += [registry, *[Path(str(registry) + suffix) for suffix in ("-wal", "-shm")]]

    def fingerprints():
        return {str(path): sha256(path) if path.is_file() else None
                for path in fixed + sorted((root / "evidence").rglob("*"))}

    before = fingerprints()
    for name, expected in EXPECTED_FILES.items():
        if before[str(raw_dir / name)] != expected["sha256"]:
            raise ValueError("Original dataset checksum mismatch")
    run = "m06-" + uuid.uuid4().hex
    attempts = []
    try:
        with tempfile.TemporaryDirectory(prefix="m06-monitoring-") as temporary, threadpool_limits(limits=4):
            database = Path(temporary) / "events.sqlite3"
            key = "synthetic-local-monitoring-replay-00000000"
            with patch.dict(os.environ, {
                "RELIABILITYML_MODEL_URI": str(model_dir), "RELIABILITYML_API_KEY": key,
                "RELIABILITYML_V2_DB": str(database), "RELIABILITYML_FD001_TEST_PATH": str(raw_dir / "test_FD001.txt"),
                "RELIABILITYML_MONITORING_SOURCE_SHA256": EXPECTED_FILES["test_FD001.txt"]["sha256"],
                "RELIABILITYML_MONITORING_RUN_ID": run,
            }):
                history, source, _ = _observed_source()
                history = history.rename(columns={"unit_id": "engine_id"})
                model_runtime.get_model.cache_clear()
                model = model_runtime.get_model()
                model.n_jobs = 1
                reference_ids, current_ids = list(range(31, 61)), list(range(1, 31))
                reference_history = history.loc[history.engine_id.isin(reference_ids)]
                endpoints = reference_history.groupby("engine_id", sort=True).tail(1)
                features = build_std_features(reference_history).loc[endpoints.index]
                reference_frame = endpoints[["engine_id", *COLUMNS[:-1]]].copy()
                reference_frame["predicted_rul_cycles"] = [round(float(value), 2) for value in model.predict(features)]
                reference_frame = reference_frame[["engine_id", *COLUMNS]]
                reference = reference_contract(reference_frame, run_id=run, source_sha256=source["sha256"],
                                               selection="last observed endpoint; engines31..60; current1..30; no healthy designation")
                reference_file = Path(temporary) / "reference.json"
                reference_file.write_text(json.dumps(reference, sort_keys=True, allow_nan=False))
                reference = json.loads(reference_file.read_text())
                offset = 5 * float(np.std(reference_frame["sensor_2"].to_numpy()))
                monitoring.initialize_storage(database)

                def payload(engine, delta=0):
                    prefix = history.loc[history.engine_id == engine]
                    records = []
                    for _, row in prefix.iterrows():
                        records.append({"cycle": int(row.cycle), "setting_1": float(row.setting_1),
                                        "setting_2": float(row.setting_2),
                                        "sensors": {sensor: float(row[sensor]) + (delta if sensor == "sensor_2" else 0)
                                                    for sensor in SENSORS}})
                    return {"engine_id": engine, "history": records}

                reports = {}
                with TestClient(api.app, headers={"X-API-Key": key}) as client:
                    for label, delta in (("normal", 0), ("shift", offset)):
                        os.environ["RELIABILITYML_MONITORING_RUN_ID"] = run + "-" + label
                        expected_inputs = {}
                        for engine in current_ids:
                            body = payload(engine, delta)
                            response = client.post("/predict", json=body)
                            attempts.append(response.status_code)
                            assert response.status_code == 200
                            expected_inputs[engine] = {"setting_1": body["history"][-1]["setting_1"],
                                                      "setting_2": body["history"][-1]["setting_2"],
                                                      **body["history"][-1]["sensors"]}
                        with closing(sqlite3.connect(database)) as connection:
                            stored = connection.execute(
                                "SELECT engine_id,predicted_rul_cycles,endpoint_inputs_json,provenance_json FROM prediction_events"
                            ).fetchall()
                        cohort = []
                        for engine, prediction, raw_inputs, raw_provenance in stored:
                            provenance = validate_event_provenance(json.loads(raw_provenance))
                            if provenance["monitoring_run_id"] != run + "-" + label:
                                continue
                            inputs = json.loads(raw_inputs)
                            assert inputs == expected_inputs[engine]
                            cohort.append({"engine_id": engine, **inputs, "predicted_rul_cycles": prediction})
                        current = pd.DataFrame(cohort, columns=["engine_id", *COLUMNS])
                        report = evaluate_reference(reference, current, monitoring_run_id=run)
                        oracle_difference = 0.0
                        for item in report["items"]:
                            values = reference_frame[item["column"]].to_numpy()
                            std = float(np.std(values))
                            oracle = abs(float(current[item["column"]].mean()) - float(values.mean())) / std if std else None
                            if oracle is not None:
                                oracle_difference = max(oracle_difference, abs(oracle - item["shift_in_reference_std"]))
                        assert oracle_difference <= 1e-10
                        report.update(run_id=run + "-" + label, oracle_max_abs_difference=oracle_difference,
                                      alert_count=sum(item["alert"] for item in report["items"]))
                        reports[label] = report
                    response = client.post("/predict", json=payload(1), headers={"X-API-Key": "wrong-key-for-negative-test-00000000"})
                    attempts.append(response.status_code)
                    assert response.status_code == 401
                    response = client.post("/predict", json={"engine_id": 1, "history": []})
                    attempts.append(response.status_code)
                    assert response.status_code == 422
                    for target, error, expected in (("get_model", RuntimeError("negative model load"), 503),
                                                     ("predict_endpoint_rul", ValueError("negative inference"), 500),
                                                     ("record_prediction", sqlite3.OperationalError("negative persistence"), 503)):
                        with patch.object(api, target, side_effect=error):
                            response = client.post("/predict", json=payload(1))
                        attempts.append(response.status_code)
                        assert response.status_code == expected
                    readiness = client.get("/dashboard/monitoring").json()
                    assert readiness["current"]["eligible_distinct_engines"] == 30
                with closing(sqlite3.connect(database)) as connection:
                    committed = connection.execute("SELECT count(*) FROM prediction_events").fetchone()[0]
                assert committed == sum(code == 200 for code in attempts) == 60
                assert len(attempts) == 65
                result = {"status": "PASS", "run_id": run, "reference": reference["metadata"],
                          "reference_sha256": reference["sha256"], "sensor_2_offset": offset,
                          "normal": reports["normal"], "shift": reports["shift"],
                          "attempts": len(attempts), "committed": committed,
                          "failures_by_status": {str(code): attempts.count(code) for code in (401, 422, 500, 503)},
                          "monitoring_readiness": readiness, "wall_seconds": time.monotonic() - start,
                          "limits": "Disjoint engines within examined FD001 test data; neither healthy nor independent source; simulated offsets not faults or accuracy evidence"}
    finally:
        model_runtime.get_model.cache_clear()
        if fingerprints() != before:
            raise RuntimeError("Original assets, registry or historical evidence changed")
    result["original_integrity_unchanged"] = True
    result_path.write_text(json.dumps(result, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--execute-authorized", action="store_true")
    args = parser.parse_args()
    if not args.execute_authorized:
        parser.error("Separate replay authorization required")
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="m06-job-") as temporary:
        scratch = Path(temporary)
        result_path = scratch / "result.json"
        code = ("import sys;from pathlib import Path;from scripts.replay_monitoring_v2 import worker;"
                "worker(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))")
        resources = supervise([sys.executable, "-B", "-c", code, str(args.model_dir.resolve()),
                               str(args.raw_dir.resolve()), str(result_path)], cwd=root,
                              environment=bounded_environment(root, scratch, threads=4), timeout=120, threads=4)
        if resources["exit_code"] != 0 or resources["timed_out"] or not result_path.is_file():
            raise RuntimeError(f"Replay failed: {resources}")
        result = json.loads(result_path.read_text())
        result["resources"] = resources
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
