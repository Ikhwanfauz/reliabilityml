"""CPU ablation with explicit execution opt-in; imports alone never fit models."""

import argparse
import ctypes
from ctypes import wintypes as w
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/evaluation/fd001-ablation-v1.json"
FROZEN = ROOT / "configs/evaluation/fd001-v1"
EVIDENCE = ROOT / "evidence/m02-b-batch1"
ANCHOR = "b70ac0193be71a6ee00052787c38d8e01a4bc5ef8f0c7598ecc4a07849f2beeb"
CASES = ("rf33", "rf48", "rf93", "ridge33")


def text_hash(path):
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode()).hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_config():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    required = {
        "schema_version": 1, "baseline": "d61f956ded50c1e6794c633eae82c444a241e58b",
        "frozen_checksums_sha256": ANCHOR, "device": "cpu", "seed": 42,
        "training_eligibility": "all_training_cycles", "evaluation_eligibility": "frozen_cv_endpoints_only",
        "cases": list(CASES), "pilot_folds": [1], "full_folds": [1, 2, 3],
        "rf": {"n_estimators": 120, "max_depth": 12, "min_samples_leaf": 3, "random_state": 42, "n_jobs": 4},
        "pilot_rf_trees": 12, "ridge_alpha": 10.0, "threads": 4,
        "pilot_seconds": 60, "full_seconds": 240, "cleanup_seconds": 5, "batch_seconds": 3600,
        "minimum_available_ram_bytes": 2 * 1024**3, "maximum_memory_load_percent": 90,
        "maximum_cpu_busy_percent": 95, "ram_enforcement": "monitoring-only",
        "evidence_directory": "evidence/m02-b-batch1",
        "pilot_use": "engineering_capacity_only_not_model_selection",
        "assessment": "reused_previously_examined_development_CV_not_independent_validation",
    }
    if config != required:
        raise ValueError("Unapproved ablation configuration")
    return config


def _hardware():
    """Read OS counters/registry only; never import CUDA or initialize a GPU."""
    if os.name != "nt":
        raise RuntimeError("Verified Windows controls are required")
    from reliabilityml.evaluation_supervisor import process_affinity
    class Memory(ctypes.Structure):
        _fields_ = [("length", w.DWORD), ("load", w.DWORD)] + [
            (name, ctypes.c_uint64) for name in ("total", "available", "page_total", "page_available", "virtual_total", "virtual_available", "extended")
        ]
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(Memory)]
    api.GlobalMemoryStatusEx.restype = w.BOOL
    memory = Memory()
    memory.length = ctypes.sizeof(memory)
    if not api.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise ctypes.WinError(ctypes.get_last_error())
    api.GetSystemTimes.argtypes = [ctypes.POINTER(w.FILETIME)] * 3
    api.GetSystemTimes.restype = w.BOOL
    def times():
        values = [w.FILETIME() for _ in range(3)]
        if not api.GetSystemTimes(*(ctypes.byref(value) for value in values)):
            raise ctypes.WinError(ctypes.get_last_error())
        return [(value.dwHighDateTime << 32) | value.dwLowDateTime for value in values]
    first = times()
    time.sleep(0.1)
    second = times()
    idle, kernel, user = [b - a for a, b in zip(first, second)]
    total = kernel + user
    busy = 100 * (1 - idle / total) if total > 0 else None
    adapters = set()
    gpu_status = "unknown"
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Video") as video:
            count = winreg.QueryInfoKey(video)[0]
            for index in range(count):
                name = winreg.EnumKey(video, index)
                try:
                    with winreg.OpenKey(video, name + r"\0000") as adapter:
                        desc, _ = winreg.QueryValueEx(adapter, "DriverDesc")
                        if isinstance(desc, str):
                            adapters.add(desc[:160])
                except OSError:
                    continue
            gpu_status = "registry_visible" if adapters else "no_adapter_description_found"
    except OSError:
        pass
    return {
        "os": platform.system(), "logical_cpus": os.cpu_count(),
        "available_logical_cpus": process_affinity().bit_count(),
        "total_ram_bytes": memory.total, "available_ram_bytes": memory.available,
        "memory_load_percent": memory.load, "cpu_busy_percent": busy,
        "gpu_visibility": gpu_status, "gpu_adapters": sorted(adapters), "gpu_used": False,
    }


def preflight(config=None):
    config = load_config() if config is None else config
    try:
        report = _hardware()
        cpu = report["cpu_busy_percent"]
        reasons = []
        if not report["available_logical_cpus"]:
            reasons.append("no_available_cpu")
        if report["available_ram_bytes"] < config["minimum_available_ram_bytes"]:
            reasons.append("low_available_ram")
        if report["memory_load_percent"] >= config["maximum_memory_load_percent"]:
            reasons.append("memory_pressure")
        if cpu is None or not math.isfinite(cpu) or cpu >= config["maximum_cpu_busy_percent"]:
            reasons.append("cpu_pressure_or_unknown")
        return {**report, "execution_ready": not reasons, "stop_reasons": reasons, "ram_enforcement": "monitoring-only"}
    except (OSError, RuntimeError):
        return {"execution_ready": False, "stop_reasons": ["hardware_controls_unavailable"], "gpu_used": False, "ram_enforcement": "monitoring-only"}


def atomic_json(path, value):
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Evidence targets must not be symlinks")
    temporary = path.with_suffix(path.suffix + ".pending")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        # A pending file from a killed process is deliberately not auto-cleared.
        pass


class BatchBudget:
    """Exclusive OS lock + atomic ledger; reservations are never refunded.

    Both a first-start absolute one-hour deadline (idle time included) and
    cumulative reservations apply. Clock rollback, corruption, changed binding
    or an interrupted case blocks continuation rather than resetting budget.
    """
    def __init__(self, directory, binding, *, clock=time.time, monotonic=time.monotonic):
        self.root, self.binding = Path(directory), binding
        self.clock, self.monotonic = clock, monotonic
        self.lock = None

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        lock_path = self.root / "batch.lock"
        if lock_path.is_symlink():
            raise ValueError("Unsafe lock path")
        self.lock = lock_path.open("a+b")
        try:
            if self.lock.tell() == 0:
                self.lock.write(b"0")
                self.lock.flush()
            self.lock.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if list(self.root.glob("*.pending")):
                raise RuntimeError("Incomplete ledger/evidence write requires review")
            path = self.root / "budget.json"
            if path.is_symlink():
                raise ValueError("Unsafe budget path")
            if path.exists():
                self.data = json.loads(path.read_text())
                if self.data["version"] != 1 or self.data["binding"] != self.binding:
                    raise ValueError("Changed batch binding")
            else:
                if list(self.root.glob("*.json")):
                    raise RuntimeError("Missing budget with existing evidence")
                now = self.clock()
                self.data = {"version": 1, "binding": self.binding, "started": now, "last_seen": now, "reserved_seconds": 0, "cases": {}}
            self._validate()
            if any(item["status"] != "PASS" for item in self.data["cases"].values()):
                raise RuntimeError("Failed/interrupted case blocks automatic restart")
            self.initial_elapsed = self.clock() - self.data["started"]
            self.mono_start = self.monotonic()
            self.checkpoint()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _validate(self):
        data = self.data
        numbers = [data["started"], data["last_seen"], data["reserved_seconds"], self.clock()]
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in numbers):
            raise ValueError("Invalid ledger numbers")
        if not 0 <= data["reserved_seconds"] <= 3600 or data["started"] > data["last_seen"] or self.clock() < data["last_seen"]:
            raise RuntimeError("Invalid budget or clock rollback")
        reserved = sum(item["reserved_seconds"] for item in data["cases"].values())
        if reserved != data["reserved_seconds"]:
            raise ValueError("Ledger reservation mismatch")
        for key, item in data["cases"].items():
            if key not in {case_key(phase, case, fold) for phase in ("pilot", "full") for case in CASES for fold in ([1] if phase == "pilot" else [1, 2, 3])}:
                raise ValueError("Unknown ledger case")
            expected = 65 if key.startswith("pilot-") else 245
            if item["reserved_seconds"] != expected or item["status"] not in ("RUNNING", "PASS", "FAIL"):
                raise ValueError("Invalid case reservation/status")

    def wall_remaining(self):
        self._validate()
        elapsed = max(self.clock() - self.data["started"], self.initial_elapsed + self.monotonic() - self.mono_start)
        return 3600 - elapsed

    def checkpoint(self):
        self._validate()
        self.data["last_seen"] = self.clock()
        atomic_json(self.root / "budget.json", self.data)

    def begin(self, key, seconds):
        allowed = {case_key(phase, case, fold): (60 if phase == "pilot" else 240) for phase in ("pilot", "full") for case in CASES for fold in ([1] if phase == "pilot" else [1, 2, 3])}
        if key in self.data["cases"] or type(seconds) is not int or key not in allowed or seconds != allowed[key]:
            raise ValueError("Invalid or already reserved case")
        reserve = seconds + 5
        if reserve > min(3600 - self.data["reserved_seconds"], self.wall_remaining()):
            raise RuntimeError("Batch budget exhausted")
        self.data["reserved_seconds"] += reserve
        self.data["cases"][key] = {"status": "RUNNING", "reserved_seconds": reserve}
        self.checkpoint()

    def finish(self, key, status, result_hash):
        item = self.data["cases"][key]
        if item["status"] != "RUNNING" or status not in ("PASS", "FAIL") or len(result_hash) != 64 or any(character not in "0123456789abcdef" for character in result_hash):
            raise ValueError("Invalid case transition")
        item.update(status=status, result_sha256=result_hash)
        self.checkpoint()
        if self.wall_remaining() <= 0:
            raise RuntimeError("Batch wall deadline exhausted")

    def __exit__(self, *args):
        if self.lock is not None:
            # Closing the OS handle releases the lock even after exceptions.
            self.lock.close()
            self.lock = None


def _frozen():
    if text_hash(FROZEN / "checksums.json") != ANCHOR:
        raise ValueError("Frozen checksum anchor changed")
    checksums = json.loads((FROZEN / "checksums.json").read_text())
    values = {}
    for name, expected in checksums["files"].items():
        if text_hash(FROZEN / name) != expected:
            raise ValueError("Frozen artifact changed")
        values[name] = json.loads((FROZEN / name).read_text())
    dataset = values["dataset.json"]
    runtime = {"python": platform.python_version(), **{name: version(name) for name in ("numpy", "pandas", "scikit-learn")}}
    if runtime != dataset["provenance"]["runtime"]:
        raise ValueError("Frozen runtime mismatch")
    for name, expected in dataset["provenance"]["source_sha256"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or text_hash(path) != expected:
            raise ValueError("Frozen source mismatch")
    return values


def load_training_protocol(raw_dir):
    """Training file ONLY; never open test_FD001 or RUL_FD001."""
    frozen = _frozen()
    from reliabilityml.data import load_history
    from reliabilityml.baseline import split_engine_ids
    from reliabilityml.evaluation import select_observation_rows
    from reliabilityml.evaluation_foundation import EXPECTED_FILES, endpoint_eligibility
    from sklearn.model_selection import GroupKFold
    path = Path(raw_dir) / "train_FD001.txt"
    expected = EXPECTED_FILES[path.name]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected["sha256"]:
        raise ValueError("Training dataset hash mismatch")
    history = load_history(path).rename(columns={"unit_id": "engine_id"})
    if len(history) != expected["rows"] or sorted(history["engine_id"].unique().tolist()) != list(range(1, 101)):
        raise ValueError("Training count/engine mismatch")
    target = frozen["dataset.json"]["target"]
    if target["cap"] is not None or target["training"] != "engine final recorded cycle minus observed cycle" or target["units"] != "operating cycles":
        raise ValueError("Target definition mismatch")
    splits = frozen["splits.json"]
    training_ids, validation_ids = split_engine_ids(history["engine_id"], seed=42)
    if splits["training_ids"] != training_ids.tolist() or splits["validation_ids"] != validation_ids.tolist():
        raise ValueError("Frozen outer IDs mismatch")
    training = history.loc[history["engine_id"].isin(training_ids)]
    for index, (fit_rows, check_rows) in enumerate(GroupKFold(n_splits=3).split(training, groups=training["engine_id"]), 1):
        fit, check = training.iloc[fit_rows], training.iloc[check_rows]
        membership = {"fold": index, "fit_ids": sorted(fit["engine_id"].unique().tolist()), "check_ids": sorted(check["engine_id"].unique().tolist()), "fit_rows": len(fit), "check_rows": len(check)}
        if splits["folds"][index-1] != {**membership, "sha256": canonical_hash(membership)}:
            raise ValueError("Frozen fold mismatch")
        observations = select_observation_rows(check, seed=42)
        records = endpoint_eligibility(check, observations).to_dict(orient="records")
        context = frozen["endpoints.json"]["contexts"][f"cv_fold_{index}"]
        if context["dataset_partition"] != "train" or context["endpoints"] != records or context["endpoints_sha256"] != canonical_hash(records) or context["count"] != len(records):
            raise ValueError("Frozen endpoint mismatch")
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Training file changed while reading")
    return history, frozen


def prepare_fold(history, membership, context, feature_count):
    import pandas as pd
    from reliabilityml.evaluation_foundation import observation_inputs, truncate_at_endpoints, align_endpoint_results
    from reliabilityml.features import build_features, build_std_features, build_sequence_features
    builders = {33: build_features, 48: build_std_features, 93: build_sequence_features}
    if feature_count not in builders or context["dataset_partition"] != "train" or set(membership["fit_ids"]) & set(membership["check_ids"]):
        raise ValueError("Invalid feature set or overlapping engines")
    fit = observation_inputs(history.loc[history["engine_id"].isin(membership["fit_ids"])])
    check = history.loc[history["engine_id"].isin(membership["check_ids"])]
    if set(fit["engine_id"]) != set(membership["fit_ids"]) or len(fit) != membership["fit_rows"]:
        raise ValueError("Training eligibility mismatch")
    keys = pd.DataFrame(context["endpoints"])[["engine_id", "cycle"]]
    if set(keys["engine_id"]) != set(membership["check_ids"]):
        raise ValueError("Incomplete endpoint eligibility")
    prefix = truncate_at_endpoints(check, keys)
    build = builders[feature_count]
    x_fit, all_check = build(fit), build(prefix)
    keyed = all_check.assign(engine_id=prefix["engine_id"]).set_index(["engine_id", "cycle"])
    selected = keyed.loc[pd.MultiIndex.from_frame(keys)].reset_index()
    selected = align_endpoint_results(keys, selected)
    final_cycles = history.groupby("engine_id")["cycle"].max()
    y_fit = fit["engine_id"].map(final_cycles).to_numpy() - fit["cycle"].to_numpy()
    y_check = keys["engine_id"].map(final_cycles).to_numpy() - keys["cycle"].to_numpy()
    identity = {
        "training_keys_sha256": canonical_hash(fit[["engine_id", "cycle"]].to_dict(orient="records")),
        "endpoint_keys_sha256": canonical_hash(keys.to_dict(orient="records")),
        "fit_rows": len(fit), "sample_count": len(keys), "check_engine_ids": keys["engine_id"].tolist(),
    }
    return x_fit, y_fit, selected.loc[:, x_fit.columns], y_check, identity


def make_model(case, phase, config):
    if case not in CASES or phase not in ("pilot", "full"):
        raise ValueError("Unapproved matrix case")
    if case.startswith("rf"):
        from sklearn.ensemble import RandomForestRegressor
        parameters = dict(config["rf"])
        if phase == "pilot":
            parameters["n_estimators"] = config["pilot_rf_trees"]
        return RandomForestRegressor(**parameters)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    return make_pipeline(StandardScaler(), Ridge(alpha=config["ridge_alpha"]))


def execute_case(raw_dir, phase, case, fold, *, execute_authorized=False):
    if not execute_authorized:
        raise PermissionError("Explicit execution authorization is required")
    config = load_config()
    if phase not in ("pilot", "full") or case not in CASES or fold not in config[f"{phase}_folds"]:
        raise ValueError("Case outside approved matrix")
    start = time.monotonic()
    history, frozen = load_training_protocol(raw_dir)
    features = int(case[2:]) if case.startswith("rf") else 33
    x_fit, y_fit, x_check, y_check, identity = prepare_fold(history, frozen["splits.json"]["folds"][fold-1], frozen["endpoints.json"]["contexts"][f"cv_fold_{fold}"], features)
    from reliabilityml.evaluation_supervisor import process_affinity
    from threadpoolctl import threadpool_limits, threadpool_info
    import numpy as np
    from reliabilityml.evaluation_metrics import endpoint_metrics
    model = make_model(case, phase, config)
    with threadpool_limits(limits=4):
        pools = [{key: value.get(key) for key in ("internal_api", "num_threads")} for value in threadpool_info()]
        if process_affinity().bit_count() > 4 or any(pool["num_threads"] > 4 for pool in pools):
            raise RuntimeError("CPU controls unavailable")
        fit_start = time.monotonic()
        model.fit(x_fit, y_fit)
        fit_seconds = time.monotonic() - fit_start
        predictions = np.asarray(model.predict(x_check), dtype=float)
    if predictions.shape != y_check.shape or not np.isfinite(predictions).all():
        raise ValueError("Invalid predictions")
    clipped = np.maximum(predictions, 0)
    path = Path(raw_dir) / "train_FD001.txt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != frozen["dataset.json"]["files"]["train_FD001.txt"]["sha256"]:
        raise ValueError("Training file changed during case")
    return {
        "status": "PASS", "phase": phase, "case": case, "fold": fold, **identity,
        "feature_names": x_fit.columns.tolist(), "feature_names_sha256": canonical_hash(x_fit.columns.tolist()),
        "raw": endpoint_metrics(y_check, predictions), "zero_clipped": endpoint_metrics(y_check, clipped),
        "clipping": {"changed_count": int((predictions < 0).sum()), "raw_minimum": float(predictions.min()), "maximum_adjustment": float((clipped - predictions).max())},
        "fit_seconds": fit_seconds, "worker_wall_seconds": time.monotonic() - start,
        "threadpools": pools, "device": "cpu", "gpu_used": False,
        "assessment": config["pilot_use"] if phase == "pilot" else config["assessment"],
        "training_data_sha256": frozen["dataset.json"]["files"]["train_FD001.txt"]["sha256"],
    }


def case_key(phase, case, fold):
    return f"{phase}-{case}-f{fold}"


def bindings():
    return {
        "config_sha256": text_hash(CONFIG), "frozen_checksums_sha256": ANCHOR,
        "source_sha256": {
            "src/reliabilityml/ablation_runner.py": text_hash(Path(__file__)),
            "scripts/run_fd001_ablation.py": text_hash(ROOT / "scripts/run_fd001_ablation.py"),
            "src/reliabilityml/evaluation_supervisor.py": text_hash(ROOT / "src/reliabilityml/evaluation_supervisor.py"),
        },
        "runtime": {"python": platform.python_version(), **{name: version(name) for name in ("numpy", "pandas", "scikit-learn")}},
    }


def run_worker(raw_dir, phase, case, fold, output, timeout, binding, *, execute_authorized=False):
    if not execute_authorized:
        raise PermissionError("Explicit worker execution authorization required")
    config = load_config()
    if phase not in ("pilot", "full") or case not in CASES or fold not in config[f"{phase}_folds"]:
        raise ValueError("Worker outside approved matrix")
    if not math.isfinite(timeout) or not 0 < timeout <= config[f"{phase}_seconds"]:
        raise ValueError("Worker exceeds case deadline")
    from reliabilityml.evaluation_supervisor import bounded_environment, supervise
    with tempfile.TemporaryDirectory(prefix="scratch-", dir=output) as temporary:
        scratch = Path(temporary)
        spec = {"raw_dir": str(Path(raw_dir).resolve()), "phase": phase, "case": case, "fold": fold, "binding": binding, "execute_authorized": True}
        atomic_json(scratch / "spec.json", spec)
        environment = bounded_environment(ROOT, scratch, threads=4)
        environment.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1")
        command = [sys.executable, "-B", "-m", "reliabilityml.ablation_runner", "--worker-spec", str(scratch / "spec.json"), "--execute-authorized"]
        resources = supervise(command, cwd=scratch, environment=environment, timeout=timeout, threads=4)
        if resources["active_processes_after_cleanup"] != 0 or resources["peak_job_commit_bytes"] <= 0:
            raise RuntimeError("Unverified resource accounting or cleanup")
        path = scratch / "worker.json"
        if resources["timed_out"] or resources["exit_code"] != 0 or not path.is_file():
            result = {"status": "FAIL", "error_category": "timeout" if resources["timed_out"] else "worker_failed"}
        else:
            result = json.loads(path.read_text())
        return {**result, "resources": resources}


def _compatible(records, result):
    if result["status"] != "PASS":
        return
    identity = ("training_keys_sha256", "endpoint_keys_sha256", "fit_rows", "sample_count", "check_engine_ids")
    for previous in records:
        if previous.get("phase") == result["phase"] and previous.get("fold") == result["fold"]:
            if any(previous[key] != result[key] for key in identity):
                raise ValueError("Models used different eligible rows/endpoints")


def summarize(records, phase):
    import numpy as np
    selected = [record for record in records if record.get("phase") == phase]
    expected = {(case, fold) for case in CASES for fold in ([1] if phase == "pilot" else [1, 2, 3])}
    if {(record["case"], record["fold"]) for record in selected} != expected or len(selected) != len(expected):
        raise ValueError("Incomplete matrix: no model comparison is published")
    for record in selected:
        _compatible([other for other in selected if other is not record], record)
    if phase == "pilot":
        return {"phase": phase, "use": "engineering_capacity_only_not_model_selection", "case_count": 4, "ranking": None}
    output = {"phase": phase, "assessment": "reused_development_CV_descriptive", "ranking": None, "models": {}}
    def pool(scores):
        count = sum(score["count"] for score in scores)
        if not count:
            return {"count": 0, "mae": None, "rmse": None, "mean_signed_error": None}
        return {
            "count": count,
            "mae": sum(score["mae"] * score["count"] for score in scores if score["count"]) / count,
            "rmse": math.sqrt(sum(score["rmse"]**2 * score["count"] for score in scores if score["count"]) / count),
            "mean_signed_error": sum(score["mean_signed_error"] * score["count"] for score in scores if score["count"]) / count,
        }
    for case in CASES:
        rows = sorted([record for record in selected if record["case"] == case], key=lambda item: item["fold"])
        ids = [engine for row in rows for engine in row["check_engine_ids"]]
        if len(ids) != 80 or len(set(ids)) != 80:
            raise ValueError("Pooled folds must contain 80 distinct engines")
        model_summary = {}
        for mode in ("raw", "zero_clipped"):
            scores = [row[mode] for row in rows]
            model_summary[mode] = {
                "pooled": {**pool(scores), "by_actual_rul": {band: pool([score["by_actual_rul"][band] for score in scores]) for band in ("0-30", "31-100", ">100")}},
                "fold_variation": {metric: {"mean": float(np.mean([score[metric] for score in scores])), "sample_sd": float(np.std([score[metric] for score in scores], ddof=1))} for metric in ("mae", "rmse", "mean_signed_error")},
            }
        model_summary["wall_seconds"] = sum(row["resources"]["wall_seconds"] for row in rows)
        model_summary["peak_job_commit_bytes"] = max(row["resources"]["peak_job_commit_bytes"] for row in rows)
        output["models"][case] = model_summary
    return output


def run_batch(raw_dir, phase="pilot", *, execute_authorized=False):
    if not execute_authorized:
        raise PermissionError("Separate CEO execution approval and explicit flag are required")
    config = load_config()
    if phase not in ("pilot", "full"):
        raise ValueError("Unknown phase")
    output = EVIDENCE.resolve()
    if output != EVIDENCE or not output.is_relative_to(ROOT):
        raise ValueError("Evidence must stay inside designated V2 location")
    raw = Path(raw_dir).resolve()
    if not raw.is_dir() or raw == output or raw.is_relative_to(output) or output.is_relative_to(raw):
        raise ValueError("Separate approved read-only raw directory required")
    binding = bindings()
    with BatchBudget(output, binding) as budget:
        records = []
        for key, state in budget.data["cases"].items():
            path = output / (key + ".json")
            if not path.is_file() or text_hash(path) != state["result_sha256"]:
                raise ValueError("Completed evidence missing or changed")
            records.append(json.loads(path.read_text()))
        if phase == "full":
            summarize(records, "pilot")  # No gate based on pilot accuracy/ranking.
        for fold in config[f"{phase}_folds"]:
            for case in CASES:
                key = case_key(phase, case, fold)
                if key in budget.data["cases"]:
                    continue
                hardware = preflight(config)
                if not hardware["execution_ready"]:
                    raise RuntimeError("Resource pressure or unknown controls: execution stopped")
                cap = config[f"{phase}_seconds"]
                budget.begin(key, cap)
                try:
                    timeout = min(cap, budget.wall_remaining() - 5)
                    if timeout <= 0:
                        raise RuntimeError("Batch deadline reached")
                    result = run_worker(raw, phase, case, fold, output, timeout, binding, execute_authorized=True)
                    if result.get("status") == "PASS":
                        if (result.get("phase"), result.get("case"), result.get("fold")) != (phase, case, fold):
                            raise ValueError("Worker case identity mismatch")
                        _compatible(records, result)
                except Exception:
                    result = {"status": "FAIL", "error_category": "worker_or_protocol_failure"}
                result.update(preflight=hardware, reproducibility=binding)
                path = output / (key + ".json")
                if path.exists():
                    raise ValueError("Refusing to overwrite case evidence")
                atomic_json(path, result)
                budget.finish(key, result["status"], text_hash(path))
                if result["status"] != "PASS":
                    raise RuntimeError("Case failed; no automatic retry or partial selection")
                records.append(result)
        summary = summarize(records, phase)
        summary.update(reproducibility=binding, reserved_seconds=budget.data["reserved_seconds"], wall_seconds_remaining=budget.wall_remaining(), limitations=["RAM monitored, not OS-capped", "CPU affinity/pools limited to four; OS helper threads may exceed four", "Historical development exposure; no official-test selection or champion changes", "Pilot scores are not final model-selection evidence"])
        atomic_json(output / (phase + "-summary.json"), summary)
        budget.checkpoint()
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--execute-authorized", action="store_true", help="Requires separate CEO execution approval")
    parser.add_argument("--worker-spec", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker_spec is not None:
        if not args.execute_authorized or args.worker_spec.resolve().parent != Path.cwd().resolve():
            parser.error("Authorized supervised worker specification required")
        spec = json.loads(args.worker_spec.read_text())
        if spec.get("execute_authorized") is not True or spec["binding"] != bindings():
            parser.error("Worker binding/authorization mismatch")
        try:
            result = execute_case(spec["raw_dir"], spec["phase"], spec["case"], spec["fold"], execute_authorized=True)
        except Exception as error:
            result = {"status": "FAIL", "error_category": "case_failed", "error_type": type(error).__name__}
        atomic_json(Path.cwd() / "worker.json", result)
        return 0 if result["status"] == "PASS" else 1
    config = load_config()
    if not args.execute_authorized:
        print(json.dumps({"mode": "preflight_only", "training_executed": False, "cases": config["cases"], "pilot_folds": [1], "full_folds": [1, 2, 3], "hardware": preflight(config)}, allow_nan=False))
        return 0
    if args.raw_dir is None:
        parser.error("--raw-dir required for explicitly authorized execution")
    result = run_batch(args.raw_dir, args.phase, execute_authorized=True)
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
