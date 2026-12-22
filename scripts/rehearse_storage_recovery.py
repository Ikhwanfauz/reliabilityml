"""Bounded disposable M04 rehearsal; never operate on a real service database."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

from reliabilityml.evaluation_supervisor import bounded_environment, supervise


def _worker(model_dir, raw_dir, result_path):
    import os
    import sqlite3
    import time
    from contextlib import closing
    from unittest.mock import patch
    from fastapi.testclient import TestClient
    from reliabilityml import api, model_runtime
    from reliabilityml.evaluation_foundation import EXPECTED_FILES
    from reliabilityml.evaluation_runner import sha256, validate_export
    from reliabilityml.features import SENSORS
    from reliabilityml.storage_recovery import backup_database, restore_database, _validate_snapshot

    start = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    export = validate_export(model_dir)
    registry = model_dir.resolve().parents[1] / "mlflow.db"
    if not registry.is_file():
        raise FileNotFoundError("Original registry is required for read-only integrity comparison")
    fixed = [model_dir / name for name in export["files"]]
    fixed += [raw_dir / name for name in EXPECTED_FILES]
    fixed += [registry, *[Path(str(registry) + suffix) for suffix in ("-wal", "-shm")]]

    def fingerprints():
        paths = fixed + sorted((root / "evidence").rglob("*"))
        return {str(path): sha256(path) if path.is_file() else None for path in paths}

    before = fingerprints()
    for name, expected in EXPECTED_FILES.items():
        if before[str(raw_dir / name)] != expected["sha256"]:
            raise ValueError("Original FD001 hash mismatch")

    def rows(path):
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
            _validate_snapshot(connection)
            return connection.execute("SELECT * FROM prediction_events ORDER BY id").fetchall()

    class SyntheticModel:
        def predict(self, features):
            return [17.5] * len(features)

    def payload(engine):
        return {"engine_id": engine, "history": [{
            "cycle": cycle, "setting_1": 0.0, "setting_2": 0.0,
            "sensors": {sensor: float(cycle) for sensor in SENSORS},
        } for cycle in (1, 2)]}

    key = "synthetic-recovery-rehearsal-key-00000000"
    try:
        with tempfile.TemporaryDirectory(prefix="reliabilityml-recovery-store-") as temporary:
            store = Path(temporary)
            live, backup, restored = [store / name for name in ("live.db", "snapshot.db", "recovered.db")]
            with patch.dict(os.environ, {
                "RELIABILITYML_API_KEY": key, "RELIABILITYML_V2_DB": str(live),
                "RELIABILITYML_MODEL_URI": "models:/ReliabilityML-FD001-RUL/2",
            }), patch.object(api, "get_model", return_value=SyntheticModel()):
                with TestClient(api.app) as client:
                    assert client.post("/predict", json=payload(1)).status_code == 401
                    assert not live.exists()
                    client.headers["X-API-Key"] = key
                    for engine in (1, 2):
                        assert client.post("/predict", json=payload(engine)).status_code == 200
                committed = rows(live)
                assert len(committed) == 2
                model_runtime.get_model.cache_clear()
                with TestClient(api.app, headers={"X-API-Key": key}) as restarted:
                    assert restarted.get("/ready").status_code == 200
                    assert rows(live) == committed
                    assert restarted.post("/predict", json=payload(3)).status_code == 200
                receipt = backup_database(live, backup)
                assert receipt["record_count"] == 3
                snapshot_rows = rows(backup)
                assert snapshot_rows == rows(live)
                with TestClient(api.app, headers={"X-API-Key": key}) as client:
                    assert client.post("/predict", json=payload(4)).status_code == 200
                live_before_restore = sha256(live)
                restored_receipt = restore_database(backup, restored, expected_sha256=receipt["sha256"])
                assert restored_receipt["record_count"] == 3
                assert rows(restored) == snapshot_rows
                assert sha256(live) == live_before_restore
                os.environ["RELIABILITYML_V2_DB"] = str(restored)
                with TestClient(api.app, headers={"X-API-Key": key}) as recovered:
                    assert recovered.get("/ready").status_code == 200
                    assert recovered.post("/predict", json=payload(5)).status_code == 200
                assert len(rows(restored)) == 4
                assert len(rows(live)) == 4
                assert len(rows(backup)) == 3
                assert sha256(live) == live_before_restore
                result = {
                    "status": "PASS", "synthetic_prediction_model_only": True,
                    "restart_committed_events_preserved": 2, "snapshot_events": 3,
                    "live_events_after_later_commit": 4, "restored_events_before_append": 3,
                    "restored_events_after_authenticated_append": 4,
                    "snapshot_rows_equal_restored_rows": True,
                    "original_live_store_not_overwritten": True,
                    "backup": receipt, "restore": restored_receipt,
                    "registry_sha256": before[str(registry)],
                    "historical_evidence_files_checked": sum(path.is_file() for path in (root / "evidence").rglob("*")),
                }
        result["temporary_stores_deleted"] = not store.exists()
    finally:
        model_runtime.get_model.cache_clear()
        if fingerprints() != before:
            raise RuntimeError("Original model, data, registry or evidence changed")
    result["original_integrity_unchanged"] = True
    result["wall_seconds"] = time.monotonic() - start
    result_path.write_text(json.dumps(result), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--execute-authorized", action="store_true")
    args = parser.parse_args()
    if not args.execute_authorized:
        parser.error("Separate operator authorization is required")
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="reliabilityml-recovery-job-") as temporary:
        scratch = Path(temporary)
        result_path = scratch / "result.json"
        code = (
            "import sys; from pathlib import Path; "
            "from scripts.rehearse_storage_recovery import _worker; "
            "_worker(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))"
        )
        resources = supervise(
            [sys.executable, "-B", "-c", code, str(args.model_dir.resolve()), str(args.raw_dir.resolve()), str(result_path)],
            cwd=root, environment=bounded_environment(root, scratch, threads=4), timeout=120, threads=4,
        )
        if resources["timed_out"] or resources["exit_code"] != 0 or not result_path.is_file():
            raise RuntimeError(f"Disposable recovery rehearsal failed: {resources}")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        result["resources"] = resources
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
