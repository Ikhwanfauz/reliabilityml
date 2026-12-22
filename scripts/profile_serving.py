"""Bounded sequential localhost profiling; never use a production database."""

import argparse
import ctypes
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time


class MemoryCounters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
        (name, ctypes.c_size_t) for name in (
            "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
            "peak_nonpaged_pool", "nonpaged_pool", "pagefile_commit", "peak_pagefile_commit", "private_commit",
        )
    ]


def memory_snapshot():
    if os.name != "nt":
        raise RuntimeError("Windows process memory accounting is required")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(MemoryCounters), ctypes.c_uint32]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    counters = MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {name + "_bytes": int(getattr(counters, name)) for name in (
        "working_set", "private_commit", "peak_working_set", "peak_pagefile_commit",
    )}


def statistics(values):
    values = sorted(values)
    if not values or any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Finite nonnegative timing samples required")

    def quantile(fraction):
        position = (len(values) - 1) * fraction
        low, high = math.floor(position), math.ceil(position)
        return values[low] + (values[high] - values[low]) * (position - low)

    return {"count": len(values), "p50": quantile(0.5), "p95": quantile(0.95), "max": values[-1]}


def summarize(trials):
    results = []
    if len(trials) != 9 or len({trial["pid"] for trial in trials}) != 9:
        raise ValueError("Exactly nine fresh worker processes required")
    for length in sorted({trial["history_length"] for trial in trials}):
        group = [trial for trial in trials if trial["history_length"] == length]
        warm = [sample for trial in group for sample in trial["warm"]]
        cold = [trial["cold"] for trial in group]
        if len(group) != 3 or len(warm) != 30 or len({trial["payload_sha256"] for trial in group}) != 1:
            raise ValueError("Workload mismatch or incorrect trial/request count")
        if any(trial["committed_events"] != trial["successful_requests"] for trial in group):
            raise ValueError("Persistence reconciliation failed")
        predictions = [sample["prediction"] for sample in cold + warm if sample["status"] == 200]
        if predictions and max(predictions) != min(predictions):
            raise ValueError("Rounded prediction parity failed")
        warmed = next(trial for trial in group if trial["warm"])
        memory = warmed["memory"]
        results.append({
            "history_length": length, "engine_id": group[0]["engine_id"],
            "payload_sha256": group[0]["payload_sha256"],
            "cold_request_ms": statistics([sample["latency_ms"] for sample in cold]),
            "cold_setup_to_first_response_ms": statistics([trial["setup_to_first_response_ms"] for trial in group]),
            "warm_request_ms": statistics([sample["latency_ms"] for sample in warm]),
            "cold_model_load_ms": statistics([trial["cold"]["stages_ms"].get("model_load", 0) for trial in group]),
            "warm_stages_ms": {name: statistics([sample["stages_ms"].get(name, 0) for sample in warm])
                               for name in ("features", "model_predict", "persistence")},
            "failures": sum(sample["status"] != 200 for sample in cold + warm),
            "committed_events": sum(trial["committed_events"] for trial in group),
            "prediction_cycles": predictions[0] if predictions else None,
            "max_raw_parity_abs_difference": max(trial["raw_parity_max_abs_difference"] for trial in group),
            "memory": memory,
            "peak_job_commit_bytes": max(trial["resources"]["peak_job_commit_bytes"] for trial in group),
            "warm_private_commit_growth_bytes": memory["post_warm"]["private_commit_bytes"] - memory["post_cold"]["private_commit_bytes"],
            "warm_working_set_growth_bytes": memory["post_warm"]["working_set_bytes"] - memory["post_cold"]["working_set_bytes"],
            "private_commit_growth_requests_10_to_30_bytes": memory["warm_samples"][-1]["private_commit_bytes"] - memory["warm_samples"][9]["private_commit_bytes"],
            "process_peak_working_set_bytes": max(trial["memory"]["final"]["peak_working_set_bytes"] for trial in group),
            "process_peak_pagefile_commit_bytes": max(trial["memory"]["final"]["peak_pagefile_commit_bytes"] for trial in group),
        })
    if len(results) != 3:
        raise ValueError("Exactly three fixed history lengths required")
    return results


def worker(workload_path, model_dir, directory, result_path, warm_count):
    setup_start = time.perf_counter()
    workload = json.loads(workload_path.read_text())
    payload = workload["payload"]
    payload_digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    key = __import__("secrets").token_urlsafe(32)
    database = directory / "events.sqlite3"
    os.environ.update({
        "RELIABILITYML_API_KEY": key, "RELIABILITYML_V2_DB": str(database),
        "RELIABILITYML_MODEL_URI": str(model_dir), "LOKY_MAX_CPU_COUNT": "4",
        "RELIABILITYML_MONITORING_RUN_ID": "profile-" + str(os.getpid()),
        "RELIABILITYML_MONITORING_SOURCE_SHA256": workload["source_sha256"],
    })
    memory = {"baseline": memory_snapshot()}
    import gc
    import platform
    import socket
    import sqlite3
    import threading
    import httpx
    import joblib
    import pandas as pd
    import sklearn
    import uvicorn
    from threadpoolctl import threadpool_limits
    from reliabilityml import api, config, inference, model_runtime
    from reliabilityml.evaluation_supervisor import process_affinity
    from reliabilityml.features import build_std_features
    from reliabilityml.monitoring_contract import validate_event_provenance

    memory["post_import"] = memory_snapshot()
    current_stages = {}
    raw_predictions = []
    original_predict = None
    load_count = 0

    def timed(name, function):
        def wrapped(*args, **kwargs):
            start = time.perf_counter()
            try:
                result = function(*args, **kwargs)
                if name == "model_predict":
                    raw_predictions.append(float(result[0]))
                return result
            finally:
                current_stages[name] = current_stages.get(name, 0) + (time.perf_counter() - start) * 1000
        return wrapped

    original_load = model_runtime.load_trusted_model

    def load(*args, **kwargs):
        nonlocal load_count, original_predict
        model = original_load(*args, **kwargs)
        load_count += 1
        original_predict = model.predict
        model.predict = timed("model_predict", model.predict)
        return model

    model_runtime.load_trusted_model = timed("model_load", load)
    inference.build_features = timed("features", inference.build_features)
    inference.build_std_features = timed("features", inference.build_std_features)
    api.record_prediction = timed("persistence", api.record_prediction)
    model_runtime.get_model.cache_clear()
    server = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=0, access_log=False, log_level="error"))
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    port = sock.getsockname()[1]
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
    started = time.perf_counter()
    thread.start()
    samples = []
    try:
        deadline = time.monotonic() + 15
        while not server.started:
            if not thread.is_alive() or time.monotonic() >= deadline:
                raise RuntimeError("Loopback serving startup failed")
            time.sleep(0.005)
        startup_ms = (time.perf_counter() - started) * 1000
        memory["pre_request"] = memory_snapshot()
        memory["warm_samples"] = []
        with threadpool_limits(limits=4), httpx.Client(
            base_url=f"http://127.0.0.1:{port}", headers={"X-API-Key": key}, timeout=10, trust_env=False,
        ) as client:
            for index in range(warm_count + 1):
                current_stages = {}
                begin = time.perf_counter()
                response = client.post("/predict", json=payload)
                elapsed = (time.perf_counter() - begin) * 1000
                sample = {"latency_ms": elapsed, "status": response.status_code,
                          "prediction": response.json().get("predicted_rul_cycles"), "stages_ms": dict(current_stages)}
                samples.append(sample)
                if index == 0:
                    first_response_ms = (time.perf_counter() - setup_start) * 1000
                    memory["post_cold"] = memory_snapshot()
                else:
                    memory["warm_samples"].append(memory_snapshot())
        memory["post_warm"] = memory_snapshot()
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        sock.close()
        if thread.is_alive():
            raise RuntimeError("Serving thread cleanup failed")
    memory["post_shutdown"] = memory_snapshot()
    model = model_runtime.get_model()
    observations = [{"engine_id": payload["engine_id"], "cycle": row["cycle"],
                     "setting_1": row["setting_1"], "setting_2": row["setting_2"], **row["sensors"]}
                    for row in payload["history"]]
    expected = float(original_predict(build_std_features(pd.DataFrame(observations)).tail(1))[0])
    parity = max(abs(value - expected) for value in raw_predictions)
    if parity > 1e-10 or any(sample["prediction"] != round(expected, 2) for sample in samples if sample["status"] == 200):
        raise ValueError("Direct/HTTP prediction parity failed")
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
        stored = connection.execute("SELECT provenance_json FROM prediction_events").fetchall()
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        journal = connection.execute("PRAGMA journal_mode").fetchone()[0]
    for row in stored:
        assert validate_event_provenance(json.loads(row[0]))["model_identity"] == model_runtime.loaded_model_identity(model)
    successes = sum(sample["status"] == 200 for sample in samples)
    if len(stored) != successes or load_count != 1:
        raise ValueError("Persistence or cached loading reconciliation failed")
    gc.collect()
    memory["final"] = memory_snapshot()
    result = {
        "pid": os.getpid(), "engine_id": payload["engine_id"], "history_length": len(payload["history"]),
        "payload_sha256": payload_digest, "cold": samples[0], "warm": samples[1:], "startup_ms": startup_ms,
        "setup_to_first_response_ms": first_response_ms, "memory": memory,
        "committed_events": len(stored), "successful_requests": successes, "model_load_count": load_count,
        "raw_parity_max_abs_difference": parity,
        "environment": {"os": platform.platform(), "python": sys.version, "sklearn": sklearn.__version__,
                        "affinity_mask": process_affinity(), "logical_cpu_limit": 4, "native_thread_limit": 4,
                        "rf_n_jobs": model.n_jobs, "effective_joblib_cpus": joblib.cpu_count(),
                        "storage_schema": version, "journal_mode": journal, "writer_synchronous": "FULL",
                        "model_identity": model_runtime.loaded_model_identity(model)},
    }
    result_path.write_text(json.dumps(result, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--execute-authorized", action="store_true")
    args = parser.parse_args()
    if not args.execute_authorized:
        parser.error("Separate profiling authorization required")
    from unittest.mock import patch
    from reliabilityml.dashboard_data import _observed_source
    from reliabilityml.features import SENSORS
    from reliabilityml.evaluation_foundation import EXPECTED_FILES
    from reliabilityml.evaluation_runner import sha256, validate_export
    from reliabilityml.evaluation_supervisor import bounded_environment, supervise

    root = Path(__file__).resolve().parents[1]
    args.model_dir, args.raw_dir = args.model_dir.resolve(), args.raw_dir.resolve()
    fixed = [args.model_dir / name for name in validate_export(args.model_dir)["files"]]
    fixed += [args.raw_dir / name for name in EXPECTED_FILES]
    registry = args.model_dir.parents[1] / "mlflow.db"
    fixed += [registry, *[Path(str(registry) + suffix) for suffix in ("-wal", "-shm")]]

    def fingerprints():
        return {str(path): sha256(path) if path.is_file() else None
                for path in fixed + sorted((root / "evidence").rglob("*"))}

    before = fingerprints()
    for name, expected in EXPECTED_FILES.items():
        if before[str(args.raw_dir / name)] != expected["sha256"]:
            raise ValueError("Source data checksum mismatch")
    trials = []
    try:
        with tempfile.TemporaryDirectory(prefix="m06-profile-") as temporary:
            scratch = Path(temporary)
            with patch.dict(os.environ, {"RELIABILITYML_FD001_TEST_PATH": str(args.raw_dir / "test_FD001.txt")}):
                history, source, _ = _observed_source()
            counts = history.groupby("unit_id").size()
            engine = int(counts.idxmax())
            observed = history.loc[history.unit_id == engine]
            lengths = (1, 31, int(counts.max()))
            for length in lengths:
                payload = {"engine_id": engine, "history": [
                    {"cycle": int(row.cycle), "setting_1": float(row.setting_1), "setting_2": float(row.setting_2),
                     "sensors": {sensor: float(row[sensor]) for sensor in SENSORS}}
                    for _, row in observed.head(length).iterrows()
                ]}
                workload = scratch / f"workload-{length}.json"
                workload.write_text(json.dumps({"payload": payload, "source_sha256": source["sha256"]}, sort_keys=True))
                for trial in range(3):
                    directory = scratch / f"length-{length}-trial-{trial}"
                    directory.mkdir()
                    result_path = directory / "result.json"
                    code = ("from pathlib import Path;import sys;from scripts.profile_serving import worker;"
                            "worker(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]),int(sys.argv[5]))")
                    environment = bounded_environment(root, directory, threads=4)
                    environment["LOKY_MAX_CPU_COUNT"] = "4"
                    resources = supervise([sys.executable, "-B", "-c", code, str(workload), str(args.model_dir),
                                           str(directory), str(result_path), "30" if trial == 0 else "0"],
                                          cwd=root, environment=environment, timeout=60, threads=4)
                    if resources["timed_out"] or resources["exit_code"] != 0 or not result_path.is_file():
                        raise RuntimeError(f"Profiling trial failed: length={length} trial={trial} resources={resources}")
                    result = json.loads(result_path.read_text())
                    result["resources"] = resources
                    trials.append(result)
    finally:
        if fingerprints() != before:
            raise RuntimeError("Original model, data, registry or historical evidence changed")
    summary = summarize(trials)
    report = {
        "status": "PASS" if not any(item["failures"] for item in summary) else "PARTIAL",
        "environment": trials[0]["environment"], "source": source,
        "boundaries": {"requests": "Sequential loopback HTTP client.post to fully buffered response; includes JSON encoding, auth, inference and commit; excludes client response.json checks",
                       "cold": "Fresh process/model cache; first authenticated request; OS filesystem caches not flushed",
                       "cold_setup": "Worker setup/imports plus app lifespan startup plus first response; excludes interpreter launch",
                       "warm": "30 requests per length in first trial only; first cold request is excluded warm-up; HTTP keep-alive",
                       "memory": "Colocated driver plus serving process, Windows working set (resident) and private committed bytes; process peak counters include setup and parity verification; job committed peak is separate",
                       "statistics": "Linear interpolation at (n-1)*q; 3 cold samples do not establish tail SLO",
                       "deadlines": "60 seconds per isolated worker, 10 seconds per HTTP request; nine sequential workers"},
        "summary": summary, "trials": trials,
        "total_committed_events": sum(trial["committed_events"] for trial in trials),
        "original_integrity_unchanged": True, "optimization": "None; profiling only, no production implementation changed",
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
