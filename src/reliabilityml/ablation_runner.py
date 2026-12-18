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
import shutil
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/evaluation/fd001-ablation-v1.json"
FROZEN = ROOT / "configs/evaluation/fd001-v1"
EVIDENCE = ROOT / "evidence/m02-b-batch1"
ANCHOR = "b70ac0193be71a6ee00052787c38d8e01a4bc5ef8f0c7598ecc4a07849f2beeb"
CASES = ("rf33", "rf48", "rf93", "ridge33")
B2_CONFIG = ROOT / "configs/evaluation/fd001-optimization-v1.json"
B2_BUDGET_CONFIG = ROOT / "configs/evaluation/fd001-optimization-budgets-v2.json"
B2_CASES = ("rf48-l8", "rf48-d10", "rf48-mf07", "xgb48")
B1_VERIFICATION_SHA256 = "cad36032ce32a0903865b14420f4d0393f64741209f6e67010a412eaf0fab0af"
B1_REFERENCE_SHA256 = "93fbd0da7684349b8c8a65e594bd4ecf8831dd2ea9e0be900682009eadcc48b1"
PILOT_ANCHORS = {
    "budget.json": "6f9e845400504e8823f16d05e556fafe669db7bf87dcb0a2c6dd983b0933dd4a",
    "pilot-rf33-f1.json": "23c97f9c8d57e688ac3c026e8db5d7e0362742b1c914d36e022dc6d2cf58c255",
    "pilot-rf48-f1.json": "e37a4e7426d2e8512e295c573d6f89c152e8927197a60f53246b6327b5611ef1",
    "pilot-rf93-f1.json": "8e713fee6039983622383a52413a4f7f9cba02a9aa85738485c38768468cc423",
    "pilot-ridge33-f1.json": "5dbfac111ea0c59efeb3a115b0353064063da753260f8c4f0a2977e2f57508ec",
    "pilot-summary.json": "2defbdaedcd5a819f85664363a92f9cadd5bb35da1c0661022a1010cc7db3738",
}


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


def load_batch2_config():
    config = json.loads(B2_CONFIG.read_text())
    required = {
        "schema_version": 1, "batch_id": "batch-2", "baseline": "f7714f5c1d077c8394550167bd40f7c40efff0e3",
        "cases": list(B2_CASES), "pilot_cases": ["xgb48"], "pilot_folds": [1], "full_folds": [1, 2, 3],
        "rf": {**load_config()["rf"], "max_features": 1.0, "bootstrap": True, "criterion": "squared_error", "min_samples_split": 2},
        "rf_overrides": {"rf48-l8": {"min_samples_leaf": 8}, "rf48-d10": {"max_depth": 10}, "rf48-mf07": {"max_features": 0.7}},
        "xgb": {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05, "min_child_weight": 5, "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 1, "reg_alpha": 0, "gamma": 0, "max_bin": 256, "tree_method": "hist", "device": "cpu", "random_state": 42, "n_jobs": 4, "objective": "reg:squarederror", "booster": "gbtree", "early_stopping_rounds": None, "eval_metric": "rmse"},
        "xgboost_cpu_version": "3.2.0", "threads": 4, "pilot_seconds": 120, "full_seconds": 120, "cleanup_seconds": 5, "batch_seconds": 1800,
        "minimum_available_ram_bytes": 2*1024**3, "maximum_memory_load_percent": 90, "maximum_cpu_busy_percent": 95, "minimum_disk_free_bytes": 512*1024**2,
        "device": "cpu", "ram_enforcement": "monitoring-only", "features": 48, "training_eligibility": "all_training_cycles",
        "pilot_use": "engineering_capacity_only_not_model_selection", "assessment": "reused_previously_examined_development_CV_not_independent_validation",
    }
    reference = config.get("reference_sha256", {})
    expected_names = {f"evidence/m02-b-batch1-attempt-2/full-{case}-f{fold}.json" for case in CASES for fold in (1, 2, 3)} | {"evidence/m02-b-batch1-attempt-2/full-summary.json", "evidence/m02-b-batch1-attempt-2/verification.json", "evidence/m02-b-batch1-attempt-2.claim.json"}
    if {key: value for key, value in config.items() if key != "reference_sha256"} != required or set(reference) != expected_names or canonical_hash(reference) != B1_REFERENCE_SHA256 or reference["evidence/m02-b-batch1-attempt-2/verification.json"] != B1_VERIFICATION_SHA256:
        raise ValueError("Unapproved Batch 2 configuration/reference")
    return config


def xgb_compatibility():
    """Metadata/native import checks only; no Booster construction, fit or GPU."""
    if version("xgboost-cpu") != "3.2.0":
        raise RuntimeError("Pinned xgboost-cpu 3.2.0 required")
    import xgboost
    info = xgboost.build_info()
    if xgboost.__version__ != "3.2.0" or info.get("USE_CUDA") is not False or info.get("USE_OPENMP") is not True:
        raise RuntimeError("CPU-only XGBoost compatibility not verified")
    return {"version": xgboost.__version__, "use_cuda": False, "use_openmp": True, "training_tested": False}


def load_batch2_budget_config():
    required = {
        "schema_version": 2, "batch_id": "batch-2",
        "experiment_configuration": "configs/evaluation/fd001-optimization-v1.json",
        "pilot_budget_seconds": 180, "full_budget_seconds": 1620, "combined_budget_seconds": 1800,
        "worker_seconds": 120, "cleanup_seconds": 5, "threads": 4,
        "pilot_namespace": "m02-b-batch2-v2-pilot", "full_namespace": "m02-b-batch2-v2-full",
        "full_requires_finalized_pilot_and_explicit_resource_review": True,
        "legacy_state_policy": "reject_without_migration", "review_time": "between_allocations_before_full_claim",
    }
    config = json.loads(B2_BUDGET_CONFIG.read_text())
    if config != required or byte_hash(B2_CONFIG) != "30b1b8eaf08bc30fa187b8fa898cb138aab3dd6bdc9f124ff4360674d92709ca":
        raise ValueError("Unapproved budget protocol or changed original experiment configuration")
    return config


def verify_batch1_reference():
    config = load_batch2_config()
    for name, expected in config["reference_sha256"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or path.is_symlink() or byte_hash(path) != expected:
            raise ValueError("Batch 1 reference byte integrity mismatch")
    verification = json.loads((ROOT / "evidence/m02-b-batch1-attempt-2/verification.json").read_text())
    summary = json.loads((ROOT / "evidence/m02-b-batch1-attempt-2/full-summary.json").read_text())
    if verification["status"] != "PASS" or summary["attempt_id"] != "attempt-2" or summary["models"]["rf48"]["zero_clipped"]["pooled"]["count"] != 80:
        raise ValueError("Invalid completed RF48 reference")
    if byte_hash(ROOT / "evidence/m02-b-batch1-attempt-2/full-summary.json") != verification["full_summary_sha256"]:
        raise ValueError("Reference summary/verification mismatch")
    return {"checkpoint": config["baseline"], "file_sha256": config["reference_sha256"]}


def batch2_bindings():
    return {**bindings(), "batch_id": "batch-2", "batch2_config_sha256": text_hash(B2_CONFIG), "batch1_reference": verify_batch1_reference(), "xgboost": xgb_compatibility()}


def batch2_preflight(raw_dir=None, phase="pilot", pilot_resource_review=None):
    """Read-only until operator approval; no lock, claim or budget writes."""
    config = load_batch2_config()
    budgets = load_batch2_budget_config()
    if phase not in ("pilot", "full"):
        raise ValueError("Unknown Batch 2 phase")
    hardware = preflight(config)
    reasons = list(hardware["stop_reasons"])
    free = shutil.disk_usage(ROOT).free
    if free < config["minimum_disk_free_bytes"]:
        reasons.append("low_disk_space")
    checks = {}
    for name, operation in (("references", verify_batch1_reference), ("original_pilot", verify_pilot_reference), ("frozen_sources", _frozen), ("xgboost", xgb_compatibility)):
        try:
            operation()
            checks[name] = "PASS"
        except (OSError, RuntimeError, ValueError, KeyError, ImportError):
            reasons.append(name + "_unverified")
            checks[name] = "BLOCKED"
    if raw_dir is None:
        reasons.append("training_dataset_not_supplied")
    else:
        try:
            load_training_protocol(raw_dir)
            checks["training_dataset"] = "PASS"
        except (OSError, RuntimeError, ValueError, KeyError):
            reasons.append("training_dataset_unverified")
    limit = budgets[phase + "_budget_seconds"]
    required = 125 if phase == "pilot" else 1500
    budget_status = {"state": "unclaimed", "remaining_seconds": limit, "required_seconds": required}
    try:
        output, claim, _ = batch2_paths(phase)
        base = batch2_phase_binding(phase, pilot_resource_review)
        if output.exists() or claim.exists():
            read_batch2(base, phase=phase)
            ledger = json.loads((output / "budget.json").read_text())
            remaining = min(limit - (time.time() - ledger["started"]), limit - ledger["reserved_seconds"])
            required = sum(125 for key in BatchBudget(output, ledger["binding"])._allowed_cases() if key not in ledger["cases"])
            budget_status = {"state": "claimed", "remaining_seconds": remaining, "required_seconds": required}
            if remaining < required:
                reasons.append("insufficient_remaining_batch_budget")
    except (OSError, RuntimeError, ValueError, KeyError, ImportError):
        reasons.append("batch2_state_unverified_or_consumed")
        budget_status = {"state": "blocked"}
    return {**hardware, "disk_free_bytes": free, "checks": checks, "stop_reasons": reasons, "execution_ready": not reasons, "budget_seconds": limit, "combined_budget_seconds": 1800, "phase": phase, "budget": budget_status, "gpu_used": False}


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


class ExecutionLock:
    """OS byte lock held for an entire execution, never bypassed on contention."""
    def __init__(self, path):
        self.path, self.stream = Path(path), None
        self.held = False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise ValueError("Unsafe execution lock")
        self.stream = self.path.open("a+b")
        try:
            if self.stream.tell() == 0:
                self.stream.write(b"0")
                self.stream.flush()
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.held = True
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        self.held = False
        if self.stream is not None:
            self.stream.close()
            self.stream = None


class BatchBudget:
    """Exclusive OS lock + atomic ledger; reservations are never refunded.

    Both a first-start absolute deadline (idle time included) and
    cumulative reservations apply. Clock rollback, corruption, changed binding
    or an interrupted case blocks continuation rather than resetting budget.
    """
    def __init__(self, directory, binding, *, clock=None, monotonic=None, execution_lock=None, require_existing=False):
        self.root, self.binding = Path(directory), binding
        self.clock = time.time if clock is None else clock
        self.monotonic = time.monotonic if monotonic is None else monotonic
        self.lock = None
        self.execution_lock = execution_lock
        self.require_existing = require_existing

    def __enter__(self):
        if self.require_existing and not self.root.is_dir():
            raise RuntimeError("Missing attempt directory; never recreate it")
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            if self.execution_lock is None:
                self.lock = ExecutionLock(self.root / "batch.lock")
                self.lock.__enter__()
            else:
                if not isinstance(self.execution_lock, ExecutionLock) or not self.execution_lock.held or self.execution_lock.stream is None or self.execution_lock.stream.closed:
                    raise RuntimeError("A held execution lock is required")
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
                if self.require_existing:
                    raise RuntimeError("Missing attempt budget; never recreate it")
                if list(self.root.glob("*.json")):
                    raise RuntimeError("Missing budget with existing evidence")
                now = self.clock()
                self.data = {"version": 1, "binding": self.binding, "started": now, "last_seen": now, "reserved_seconds": 0, "cases": {}}
            self._validate()
            if any(item["status"] != "PASS" for item in self.data["cases"].values()):
                raise RuntimeError("Failed/interrupted case blocks automatic restart")
            self.initial_elapsed = self.clock() - self.data["started"]
            self.mono_start = self.monotonic()
            if self.require_existing and self.wall_remaining() <= 0:
                raise RuntimeError("Attempt budget expired")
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
        if not 0 <= data["reserved_seconds"] <= self.limit() or data["started"] > data["last_seen"] or self.clock() < data["last_seen"]:
            raise RuntimeError("Invalid budget or clock rollback")
        reserved = sum(item["reserved_seconds"] for item in data["cases"].values())
        if reserved != data["reserved_seconds"]:
            raise ValueError("Ledger reservation mismatch")
        for key, item in data["cases"].items():
            if key not in self._allowed_cases():
                raise ValueError("Unknown ledger case")
            expected = self._allowed_cases()[key] + 5
            if item["reserved_seconds"] != expected or item["status"] not in ("RUNNING", "PASS", "FAIL"):
                raise ValueError("Invalid case reservation/status")

    def _allowed_cases(self):
        if self.binding.get("batch_id") == "batch-2":
            if self.binding.get("budget_version") == 2:
                phase = self.binding.get("budget_phase")
                if phase not in ("pilot", "full"):
                    raise ValueError("Unknown budget phase")
                return {case_key(phase, case, fold): 120 for case in (["xgb48"] if phase == "pilot" else B2_CASES) for fold in ([1] if phase == "pilot" else [1, 2, 3])}
            return {case_key("pilot", "xgb48", 1): 120, **{case_key("full", case, fold): 120 for case in B2_CASES for fold in (1, 2, 3)}}
        phases = ("full",) if self.binding.get("attempt_id") == "attempt-2" else ("pilot", "full")
        return {case_key(phase, case, fold): (60 if phase == "pilot" else 240) for phase in phases for case in CASES for fold in ([1] if phase == "pilot" else [1, 2, 3])}

    def limit(self):
        if self.binding.get("batch_id") == "batch-2" and self.binding.get("budget_version") == 2:
            phase = self.binding.get("budget_phase")
            if phase not in ("pilot", "full"):
                raise ValueError("Unknown budget phase")
            return 180 if phase == "pilot" else 1620
        return 1800 if self.binding.get("batch_id") == "batch-2" else 3600

    def wall_remaining(self):
        self._validate()
        elapsed = max(self.clock() - self.data["started"], self.initial_elapsed + self.monotonic() - self.mono_start)
        return self.limit() - elapsed

    def checkpoint(self):
        self._validate()
        self.data["last_seen"] = self.clock()
        atomic_json(self.root / "budget.json", self.data)

    def begin(self, key, seconds):
        allowed = self._allowed_cases()
        if key in self.data["cases"] or type(seconds) is not int or key not in allowed or seconds != allowed[key]:
            raise ValueError("Invalid or already reserved case")
        reserve = seconds + 5
        if reserve > min(self.limit() - self.data["reserved_seconds"], self.wall_remaining()):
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
            self.lock.__exit__(None, None, None)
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
    if config.get("batch_id") == "batch-2":
        if case not in B2_CASES or phase not in ("pilot", "full") or (phase == "pilot" and case != "xgb48"):
            raise ValueError("Unapproved Batch 2 matrix case")
        if case == "xgb48":
            xgb_compatibility()
            from xgboost import XGBRegressor
            return XGBRegressor(**config["xgb"])
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**{**config["rf"], **config["rf_overrides"][case]})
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


def execute_case(raw_dir, phase, case, fold, *, execute_authorized=False, batch_id="batch-1"):
    if not execute_authorized:
        raise PermissionError("Explicit execution authorization is required")
    config = load_batch2_config() if batch_id == "batch-2" else load_config()
    allowed = config.get("pilot_cases", config.get("cases", list(CASES))) if phase == "pilot" else config.get("cases", list(CASES))
    if batch_id not in ("batch-1", "batch-2") or phase not in ("pilot", "full") or case not in allowed or fold not in config[f"{phase}_folds"]:
        raise ValueError("Case outside approved matrix")
    start = time.monotonic()
    history, frozen = load_training_protocol(raw_dir)
    features = 48 if batch_id == "batch-2" else (int(case[2:]) if case.startswith("rf") else 33)
    x_fit, y_fit, x_check, y_check, identity = prepare_fold(history, frozen["splits.json"]["folds"][fold-1], frozen["endpoints.json"]["contexts"][f"cv_fold_{fold}"], features)
    if batch_id == "batch-2":
        verify_batch1_reference()
        reference = json.loads((ROOT / f"evidence/m02-b-batch1-attempt-2/full-rf48-f{fold}.json").read_text())
        if any(identity[key] != reference[key] for key in identity) or x_fit.columns.tolist() != reference["feature_names"]:
            raise ValueError("Batch 2 differs from RF48 reference eligibility/schema")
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


def byte_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def attempt_paths():
    """Fixed approved namespace only, never a caller-supplied output path."""
    base = ROOT / "evidence"
    output = base / "m02-b-batch1-attempt-2"
    claim = base / "m02-b-batch1-attempt-2.claim.json"
    shared = base / "m02-b-execution.lock"
    for path in (base, output, claim, shared):
        if path.resolve() != path or not path.is_relative_to(ROOT) or path.is_symlink():
            raise ValueError("Unsafe attempt namespace")
    return output, claim, shared


def verify_pilot_reference():
    """Read six approved historical files; never enter/update their budget.

    Raw-byte anchors preserve the original local evidence exactly. Its elapsed
    budget may be expired: the completed pilot is a reference, not a budget
    imported into the new attempt. The historical runner hash is intentionally
    not compared to this newly reviewed attempt-support implementation.
    """
    if EVIDENCE.resolve() != EVIDENCE or EVIDENCE.is_symlink():
        raise ValueError("Unsafe pilot reference")
    if {path.name for path in EVIDENCE.iterdir()} != set(PILOT_ANCHORS):
        raise ValueError("Original pilot file set changed")
    for name, digest in PILOT_ANCHORS.items():
        path = EVIDENCE / name
        if path.is_symlink() or not path.is_file() or byte_hash(path) != digest:
            raise ValueError("Original pilot byte integrity mismatch")
    ledger = json.loads((EVIDENCE / "budget.json").read_text())
    summary = json.loads((EVIDENCE / "pilot-summary.json").read_text())
    current = bindings()
    old = ledger["binding"]
    if (old["config_sha256"] != current["config_sha256"] or old["frozen_checksums_sha256"] != ANCHOR
            or old["runtime"] != current["runtime"] or summary["reproducibility"] != old
            or summary["phase"] != "pilot" or summary["case_count"] != 4 or summary["ranking"] is not None
            or summary["use"] != "engineering_capacity_only_not_model_selection"
            or ledger["reserved_seconds"] != 260):
        raise ValueError("Pilot approval/protocol binding mismatch")
    for name in ("scripts/run_fd001_ablation.py", "src/reliabilityml/evaluation_supervisor.py"):
        if old["source_sha256"][name] != current["source_sha256"][name]:
            raise ValueError("Pilot execution controls changed")
    expected = {case_key("pilot", case, 1) for case in CASES}
    if set(ledger["cases"]) != expected:
        raise ValueError("Incomplete pilot reference")
    identity = None
    for key, state in ledger["cases"].items():
        path = EVIDENCE / (key + ".json")
        result = json.loads(path.read_text())
        controls = result["resources"]
        if (state["status"] != "PASS" or state["reserved_seconds"] != 65 or state["result_sha256"] != text_hash(path)
                or result["status"] != "PASS" or result["phase"] != "pilot" or result["fold"] != 1
                or case_key("pilot", result["case"], 1) != key
                or controls["timed_out"] or controls["exit_code"] != 0
                or controls["timeout_seconds"] > 60 or controls["allowed_logical_cpus"] > 4
                or controls["active_processes_after_cleanup"] != 0
                or any(pool["num_threads"] > 4 for pool in result["threadpools"])):
            raise ValueError("Pilot safety evidence mismatch")
        this_identity = [result[name] for name in ("training_keys_sha256", "endpoint_keys_sha256", "fit_rows", "sample_count", "check_engine_ids")]
        if identity is not None and identity != this_identity:
            raise ValueError("Pilot eligibility mismatch")
        identity = this_identity
    return {
        "directory": EVIDENCE.relative_to(ROOT).as_posix(),
        "approved_commit": "1b6a38350719c678906d3e7d7ea96aca179ea54a",
        "file_sha256": dict(PILOT_ANCHORS),
    }


def _require_shared_lock(lock):
    if not isinstance(lock, ExecutionLock) or not lock.held or lock.path != attempt_paths()[2]:
        raise RuntimeError("Held shared execution lock required")


def create_attempt_2(base_binding, reference, lock, *, clock=None):
    """Consume one creation right atomically. Partial creation is never undone."""
    _require_shared_lock(lock)
    clock = time.time if clock is None else clock
    output, claim_path, _ = attempt_paths()
    if output.exists() or claim_path.exists():
        raise FileExistsError("Attempt 2 already claimed; creation cannot be repeated")
    started = clock()
    if not math.isfinite(started) or started < 0:
        raise ValueError("Invalid attempt clock")
    binding = {**base_binding, "attempt_id": "attempt-2", "pilot_reference": reference}
    claim = {"schema_version": 1, "attempt_id": "attempt-2", "purpose": "separately_authorized_full_execution", "started": started, "budget_seconds": 3600, "binding": binding}
    # O_EXCL is the durable one-use receipt. A crash/truncated receipt consumes
    # this right; it is not deleted as an error-recovery convenience.
    with claim_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(claim, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    output.mkdir()  # Atomic exclusive directory creation, no exist_ok/reuse.
    binding = {**binding, "claim_sha256": byte_hash(claim_path)}
    atomic_json(output / "budget.json", {"version": 1, "binding": binding, "started": started, "last_seen": started, "reserved_seconds": 0, "cases": {}})
    return output, binding


def read_attempt_2(base_binding, reference, *, clock=None, worker_case=None):
    """Validate existing state read-only; missing/expired state cannot restart."""
    clock = time.time if clock is None else clock
    output, claim_path, _ = attempt_paths()
    if not output.is_dir() or not claim_path.is_file() or not (output / "budget.json").is_file():
        raise RuntimeError("Missing attempt state; never recreate or reset it")
    if (output / "budget.json").is_symlink() or list(output.glob("*.pending")):
        raise RuntimeError("Incomplete or unsafe attempt state")
    claim = json.loads(claim_path.read_text())
    binding = {**base_binding, "attempt_id": "attempt-2", "pilot_reference": reference}
    started = claim.get("started")
    now = clock()
    if type(started) not in (float, int) or not math.isfinite(started) or not math.isfinite(now):
        raise ValueError("Invalid attempt timestamp")
    expected = {"schema_version": 1, "attempt_id": "attempt-2", "purpose": "separately_authorized_full_execution", "started": started, "budget_seconds": 3600, "binding": binding}
    if claim != expected or started < 0 or now < started or now - started >= 3600:
        raise RuntimeError("Attempt claim changed, clock rolled back or budget expired")
    binding = {**binding, "claim_sha256": byte_hash(claim_path)}
    ledger = json.loads((output / "budget.json").read_text())
    if ledger.get("version") != 1 or ledger.get("binding") != binding or ledger.get("started") != started:
        raise ValueError("Attempt ledger/creation receipt mismatch")
    if any(not key.startswith("full-") for key in ledger["cases"]):
        raise ValueError("Attempt 2 must not import or rerun pilot cases")
    checker = BatchBudget(output, binding, clock=lambda: now, require_existing=True)
    checker.data = ledger
    checker._validate()
    for key, state in ledger["cases"].items():
        if state["status"] == "PASS":
            path = output / (key + ".json")
            if path.is_symlink() or not path.is_file() or text_hash(path) != state.get("result_sha256"):
                raise ValueError("Attempt case evidence missing or changed")
            result = json.loads(path.read_text())
            if result.get("status") != "PASS" or result.get("phase") != "full" or case_key("full", result.get("case"), result.get("fold")) != key or result.get("reproducibility") != binding:
                raise ValueError("Attempt case evidence binding mismatch")
    unfinished = [key for key, state in ledger["cases"].items() if state["status"] != "PASS"]
    if unfinished and (unfinished != [worker_case] or ledger["cases"][worker_case]["status"] != "RUNNING"):
        raise RuntimeError("Failed/interrupted attempt cannot automatically resume")
    if worker_case is not None and unfinished != [worker_case]:
        raise RuntimeError("No active reservation for this worker")
    if len(ledger["cases"]) == 12 and not unfinished and worker_case is None:
        raise RuntimeError("Attempt 2 completed; no further activation")
    return output, binding


def reject_legacy_batch2():
    for name in ("m02-b-batch2", "m02-b-batch2.claim.json", "m02-b-batch2.claim.json.pending"):
        path = ROOT / "evidence" / name
        if path.exists() or path.is_symlink():
            raise RuntimeError("Legacy Batch 2 state present; migration/reset forbidden")


def batch2_paths(phase="pilot"):
    if phase not in ("pilot", "full"):
        raise ValueError("Unknown Batch 2 phase")
    reject_legacy_batch2()
    base = ROOT / "evidence"
    name = "m02-b-batch2-v2-" + phase
    paths = (base / name, base / (name + ".claim.json"), attempt_paths()[2])
    for path in paths:
        if path.resolve() != path or not path.is_relative_to(ROOT) or path.is_symlink():
            raise ValueError("Unsafe Batch 2 namespace")
    return paths


def batch2_phase_binding(phase, reviewed_sha=None):
    load_batch2_budget_config()
    if phase not in ("pilot", "full"):
        raise ValueError("Unknown Batch 2 phase")
    base = {**batch2_bindings(), "budget_version": 2, "budget_phase": phase,
            "budget_config_sha256": byte_hash(B2_BUDGET_CONFIG)}
    if phase == "full":
        reference = finalized_batch2_pilot()
        if reviewed_sha != reference["result_sha256"]:
            raise PermissionError("Explicit review of exact finalized pilot result required")
        base.update(pilot_reference=reference, operator_resource_review_asserted=True)
    return base


def create_batch2(binding, shared, *, phase="pilot", clock=None):
    _require_shared_lock(shared)
    output, claim_path, _ = batch2_paths(phase)
    if output.exists() or claim_path.exists():
        raise FileExistsError("Batch 2 phase allocation already consumed")
    if binding.get("budget_version") != 2 or binding.get("budget_phase") != phase or binding.get("batch_id") != "batch-2":
        raise ValueError("Invalid phase allocation binding")
    if phase == "full" and (binding.get("operator_resource_review_asserted") is not True or binding.get("pilot_reference") != finalized_batch2_pilot()):
        raise PermissionError("Finalized reviewed pilot required before full allocation")
    now = (time.time if clock is None else clock)()
    if type(now) not in (int, float) or not math.isfinite(now) or now < 0:
        raise ValueError("Invalid allocation clock")
    limit = 180 if phase == "pilot" else 1620
    claim = {"schema_version": 2, "batch_id": "batch-2", "phase": phase, "started": now, "budget_seconds": limit, "binding": binding}
    with claim_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(claim, stream, indent=2, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    output.mkdir()
    bound = {**binding, "claim_sha256": byte_hash(claim_path)}
    atomic_json(output / "budget.json", {"version": 1, "binding": bound, "started": now, "last_seen": now, "reserved_seconds": 0, "cases": {}})
    return output, bound


def _pilot_resources(output, ledger):
    key = case_key("pilot", "xgb48", 1)
    state = ledger["cases"].get(key)
    if state is None or state["status"] != "PASS":
        raise RuntimeError("Successful XGB resource pilot required before full execution")
    path = output / (key + ".json")
    if not path.is_file() or path.is_symlink() or text_hash(path) != state["result_sha256"]:
        raise ValueError("Pilot evidence changed")
    result = json.loads(path.read_text())
    resources = result["resources"]
    numeric = [resources[k] for k in ("timeout_seconds", "wall_seconds", "allowed_logical_cpus", "peak_job_commit_bytes")]
    if any(type(n) not in (int, float) or not math.isfinite(n) for n in numeric) or result["status"] != "PASS" or resources["timed_out"] or resources["exit_code"] != 0 or not 0 < resources["timeout_seconds"] <= 120 or not 0 <= resources["wall_seconds"] <= 125 or not 0 < resources["allowed_logical_cpus"] <= 4 or resources["active_processes_after_cleanup"] != 0 or resources["peak_job_commit_bytes"] <= 0:
        raise ValueError("Pilot resource controls failed")
    return key, state["result_sha256"], resources


def read_batch2(base_binding, *, phase="pilot", clock=None, worker_case=None, finalized=False):
    output, claim_path, _ = batch2_paths(phase)
    if not output.is_dir() or not claim_path.is_file() or not (output / "budget.json").is_file():
        raise RuntimeError("Missing Batch 2 state; never recreate it")
    if (output / "budget.json").is_symlink() or list(output.glob("*.pending")):
        raise RuntimeError("Incomplete Batch 2 state")
    claim = json.loads(claim_path.read_text())
    started = claim.get("started"); now = (time.time if clock is None else clock)()
    limit = 180 if phase == "pilot" else 1620
    if type(started) not in (int, float) or not math.isfinite(started) or not math.isfinite(now) or now < started or (not finalized and now-started >= limit):
        raise RuntimeError("Batch 2 clock invalid or expired")
    if base_binding.get("budget_version") != 2 or base_binding.get("budget_phase") != phase or claim != {"schema_version": 2, "batch_id": "batch-2", "phase": phase, "started": started, "budget_seconds": limit, "binding": base_binding}:
        raise ValueError("Batch 2 claim binding mismatch")
    if phase == "full" and (base_binding.get("operator_resource_review_asserted") is not True or base_binding.get("pilot_reference") != finalized_batch2_pilot()):
        raise ValueError("Reviewed pilot reference changed")
    bound = {**base_binding, "claim_sha256": byte_hash(claim_path)}
    ledger = json.loads((output / "budget.json").read_text())
    if ledger["binding"] != bound or ledger["version"] != 1 or ledger["started"] != started:
        raise ValueError("Batch 2 ledger/claim mismatch")
    checker = BatchBudget(output, bound, clock=lambda: now, require_existing=True)
    checker.data = ledger; checker._validate()
    for key, state in ledger["cases"].items():
        if state["status"] == "PASS":
            path = output / (key + ".json")
            if not path.is_file() or path.is_symlink() or text_hash(path) != state.get("result_sha256"):
                raise ValueError("Completed Batch 2 evidence changed")
            result = json.loads(path.read_text())
            if result.get("reproducibility") != bound or result.get("status") != "PASS" or case_key(result.get("phase"), result.get("case"), result.get("fold")) != key:
                raise ValueError("Batch 2 result identity mismatch")
    unfinished = [key for key, state in ledger["cases"].items() if state["status"] != "PASS"]
    if unfinished and (unfinished != [worker_case] or ledger["cases"][worker_case]["status"] != "RUNNING"):
        raise RuntimeError("Failed/interrupted Batch 2 cannot resume")
    if worker_case is not None and unfinished != [worker_case]:
        raise RuntimeError("Batch 2 worker lacks active reservation")
    complete = set(ledger["cases"]) == set(checker._allowed_cases()) and not unfinished
    if finalized:
        receipt_path = output / "finalized.json"
        summary_path = output / (phase + "-summary.json")
        if not complete or not receipt_path.is_file() or receipt_path.is_symlink() or not summary_path.is_file() or summary_path.is_symlink():
            raise RuntimeError("Finalized phase evidence required")
        receipt = json.loads(receipt_path.read_text())
        finished = receipt.get("finished")
        if type(finished) not in (int, float) or not math.isfinite(finished) or not started <= ledger["last_seen"] <= finished < started + limit or finished > now:
            raise RuntimeError("Invalid phase finalization deadline")
        expected = {"schema_version": 2, "phase": phase, "finished": finished, "binding_sha256": canonical_hash(bound), "budget_sha256": byte_hash(output / "budget.json"), "summary_sha256": byte_hash(summary_path), "case_sha256": {key: byte_hash(output / (key + ".json")) for key in ledger["cases"]}}
        if receipt != expected:
            raise ValueError("Finalized phase hash mismatch")
    elif complete and worker_case is None:
        raise RuntimeError("Phase complete or finalization interrupted; no further activation")
    return output, bound


def finalized_batch2_pilot():
    """Read immutable completed evidence after any review delay; never resume it."""
    output, bound = read_batch2(batch2_phase_binding("pilot"), finalized=True)
    ledger = json.loads((output / "budget.json").read_text())
    _, digest, _ = _pilot_resources(output, ledger)
    summary = json.loads((output / "pilot-summary.json").read_text())
    if summary.get("pilot_result_sha256") != digest or summary.get("reproducibility") != bound or summary.get("case_count") != 1 or summary.get("phase") != "pilot":
        raise ValueError("Pilot summary identity mismatch")
    return {"namespace": output.name, "claim_sha256": byte_hash(batch2_paths("pilot")[1]), "budget_sha256": byte_hash(output / "budget.json"), "finalized_sha256": byte_hash(output / "finalized.json"), "summary_sha256": byte_hash(output / "pilot-summary.json"), "result_sha256": digest}


def finalize_batch2(output, phase, budget):
    path = output / "finalized.json"
    if path.exists() or set(budget.data["cases"]) != set(budget._allowed_cases()) or any(state["status"] != "PASS" for state in budget.data["cases"].values()) or budget.wall_remaining() <= 0:
        raise RuntimeError("Phase cannot be finalized or rewritten")
    finished = budget.clock()
    atomic_json(path, {"schema_version": 2, "phase": phase, "finished": finished, "binding_sha256": canonical_hash(budget.data["binding"]), "budget_sha256": byte_hash(output / "budget.json"), "summary_sha256": byte_hash(output / (phase + "-summary.json")), "case_sha256": {key: byte_hash(output / (key + ".json")) for key in budget.data["cases"]}})


def run_batch2(raw_dir, phase, *, execute_authorized=False, create_attempt=False, resume_attempt=False, pilot_resource_review=None):
    if not execute_authorized:
        raise PermissionError("Separate Batch 2 phase execution approval required")
    if phase not in ("pilot", "full") or create_attempt == resume_attempt:
        raise ValueError("Explicit exclusive phase creation or intact unfinished resume required")
    if phase == "full" and pilot_resource_review is None:
        raise PermissionError("Review finalized XGB pilot resources before full execution")
    config = load_batch2_config()
    raw = Path(raw_dir).resolve(); output, _, shared_path = batch2_paths(phase)
    if not raw.is_dir() or raw == output or raw.is_relative_to(ROOT / "evidence") or (ROOT / "evidence").is_relative_to(raw):
        raise ValueError("Separate approved read-only raw directory required")
    with ExecutionLock(shared_path) as shared:
        if create_attempt and (output.exists() or batch2_paths(phase)[1].exists()):
            raise FileExistsError("Phase allocation already consumed")
        readiness = batch2_preflight(raw, phase, pilot_resource_review)
        if not readiness["execution_ready"]:
            raise RuntimeError("Batch 2 preflight blocked; no allocation activated")
        base = batch2_phase_binding(phase, pilot_resource_review)
        output, bound = create_batch2(base, shared, phase=phase) if create_attempt else read_batch2(base, phase=phase)
        return _run_locked_batch(raw, phase, config, output, bound, shared, "batch-2", pilot_resource_review)


def run_worker(raw_dir, phase, case, fold, output, timeout, binding, *, execute_authorized=False):
    if not execute_authorized:
        raise PermissionError("Explicit worker execution authorization required")
    config = load_batch2_config() if binding.get("batch_id") == "batch-2" else load_config()
    allowed = config.get("pilot_cases", config.get("cases", list(CASES))) if phase == "pilot" else config.get("cases", list(CASES))
    if phase not in ("pilot", "full") or case not in allowed or fold not in config[f"{phase}_folds"]:
        raise ValueError("Worker outside approved matrix")
    if not math.isfinite(timeout) or not 0 < timeout <= config[f"{phase}_seconds"]:
        raise ValueError("Worker exceeds case deadline")
    from reliabilityml.evaluation_supervisor import bounded_environment, supervise
    temporary = tempfile.TemporaryDirectory(prefix="scratch-", dir=output)
    cleanup_deadline = time.monotonic() + 5
    try:
        scratch = Path(temporary.name)
        spec = {"raw_dir": str(Path(raw_dir).resolve()), "phase": phase, "case": case, "fold": fold, "binding": binding, "execute_authorized": True}
        atomic_json(scratch / "spec.json", spec)
        environment = bounded_environment(ROOT, scratch, threads=4)
        environment.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1")
        command = [sys.executable, "-B", "-m", "reliabilityml.ablation_runner", "--worker-spec", str(scratch / "spec.json"), "--execute-authorized"]
        cleanup_deadline = time.monotonic() + timeout + 5
        resources = supervise(command, cwd=scratch, environment=environment, timeout=timeout, threads=4)
        if resources["active_processes_after_cleanup"] != 0 or resources["peak_job_commit_bytes"] <= 0:
            raise RuntimeError("Unverified resource accounting or cleanup")
        path = scratch / "worker.json"
        if resources["timed_out"] or resources["exit_code"] != 0 or not path.is_file():
            result = {"status": "FAIL", "error_category": "timeout" if resources["timed_out"] else "worker_failed"}
        else:
            result = json.loads(path.read_text())
        return {**result, "resources": resources}
    finally:
        # Job membership reaches zero before Windows necessarily releases the
        # final directory handle. Retry only within the same case+cleanup cap.
        cleanup_deadline = min(cleanup_deadline, time.monotonic() + 5)
        while True:
            try:
                temporary.cleanup()
                break
            except PermissionError:
                if time.monotonic() >= cleanup_deadline:
                    raise
                time.sleep(min(0.02, max(0, cleanup_deadline - time.monotonic())))


def _compatible(records, result):
    if result["status"] != "PASS":
        return
    identity = ("training_keys_sha256", "endpoint_keys_sha256", "fit_rows", "sample_count", "check_engine_ids")
    for previous in records:
        if previous.get("phase") == result["phase"] and previous.get("fold") == result["fold"]:
            if any(previous[key] != result[key] for key in identity):
                raise ValueError("Models used different eligible rows/endpoints")


def summarize(records, phase, cases=CASES, pilot_cases=None):
    import numpy as np
    selected = [record for record in records if record.get("phase") == phase]
    selected_cases = cases if phase == "full" or pilot_cases is None else pilot_cases
    expected = {(case, fold) for case in selected_cases for fold in ([1] if phase == "pilot" else [1, 2, 3])}
    if {(record["case"], record["fold"]) for record in selected} != expected or len(selected) != len(expected):
        raise ValueError("Incomplete matrix: no model comparison is published")
    for record in selected:
        _compatible([other for other in selected if other is not record], record)
    if phase == "pilot":
        return {"phase": phase, "use": "engineering_capacity_only_not_model_selection", "case_count": len(expected), "ranking": None}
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
    for case in cases:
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


def run_batch(raw_dir, phase="pilot", *, execute_authorized=False, attempt_id=None, create_attempt=False, resume_attempt=False, batch_id="batch-1", pilot_resource_review=None):
    if not execute_authorized:
        raise PermissionError("Separate CEO execution approval and explicit flag are required")
    if batch_id == "batch-2":
        if attempt_id is not None:
            raise ValueError("Batch 2 cannot reuse a Batch 1 attempt ID")
        return run_batch2(raw_dir, phase, execute_authorized=True, create_attempt=create_attempt, resume_attempt=resume_attempt, pilot_resource_review=pilot_resource_review)
    if batch_id != "batch-1":
        raise ValueError("Unknown batch namespace")
    config = load_config()
    if phase not in ("pilot", "full"):
        raise ValueError("Unknown phase")
    if attempt_id not in (None, "attempt-2"):
        raise ValueError("Only separately authorized attempt-2 is supported")
    if attempt_id is None and (create_attempt or resume_attempt):
        raise ValueError("Explicit attempt-2 selection required")
    if attempt_id is not None and (phase != "full" or create_attempt == resume_attempt):
        raise ValueError("Attempt 2 requires full phase and exactly one create/resume action")
    attempt_output, _, shared_path = attempt_paths()
    output = EVIDENCE.resolve() if attempt_id is None else attempt_output
    if (attempt_id is None and output != EVIDENCE) or not output.is_relative_to(ROOT):
        raise ValueError("Evidence must stay inside designated V2 location")
    raw = Path(raw_dir).resolve()
    if not raw.is_dir() or raw == output or raw.is_relative_to(output) or output.is_relative_to(raw):
        raise ValueError("Separate approved read-only raw directory required")
    if raw == EVIDENCE or raw.is_relative_to(EVIDENCE) or EVIDENCE.is_relative_to(raw):
        raise ValueError("Raw inputs must be separate from historical pilot evidence")
    with ExecutionLock(shared_path) as shared:
        binding = bindings()
        if attempt_id is not None:
            reference = verify_pilot_reference()
            if not preflight(config)["execution_ready"]:
                raise RuntimeError("Hardware preflight blocks attempt activation")
            if create_attempt:
                output, binding = create_attempt_2(binding, reference, shared)
            else:
                output, binding = read_attempt_2(binding, reference)
        return _run_locked_batch(raw, phase, config, output, binding, shared, attempt_id)


def _run_locked_batch(raw, phase, config, output, binding, shared, attempt_id, pilot_resource_review=None):
    _require_shared_lock(shared)
    with BatchBudget(output, binding, execution_lock=shared, require_existing=attempt_id is not None) as budget:
        records = []
        for key, state in budget.data["cases"].items():
            path = output / (key + ".json")
            if not path.is_file() or text_hash(path) != state["result_sha256"]:
                raise ValueError("Completed evidence missing or changed")
            records.append(json.loads(path.read_text()))
        if phase == "full" and attempt_id is None:
            summarize(records, "pilot")  # No gate based on pilot accuracy/ranking.
        is_batch2 = binding.get("batch_id") == "batch-2"
        active_cases = config.get("pilot_cases", config.get("cases", list(CASES))) if phase == "pilot" else config.get("cases", list(CASES))
        pending = sum(config[f"{phase}_seconds"] + 5 for fold in config[f"{phase}_folds"] for case in active_cases if case_key(phase, case, fold) not in budget.data["cases"])
        if pending > min(budget.limit() - budget.data["reserved_seconds"], budget.wall_remaining()):
            raise RuntimeError("Insufficient remaining budget for the complete planned matrix")
        for fold in config[f"{phase}_folds"]:
            for case in active_cases:
                key = case_key(phase, case, fold)
                if key in budget.data["cases"]:
                    continue
                if is_batch2:
                    if verify_batch1_reference() != binding["batch1_reference"]:
                        raise ValueError("Historical Batch 1 evidence changed")
                    if phase == "full" and finalized_batch2_pilot() != binding["pilot_reference"]:
                        raise ValueError("Finalized pilot evidence changed")
                elif attempt_id is not None and verify_pilot_reference() != binding["pilot_reference"]:
                    raise ValueError("Historical pilot reference changed")
                hardware = preflight(config)
                if is_batch2:
                    hardware["disk_free_bytes"] = shutil.disk_usage(ROOT).free
                    hardware["execution_ready"] = hardware["execution_ready"] and hardware["disk_free_bytes"] >= config["minimum_disk_free_bytes"]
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
        summary = summarize(records, phase, cases=config.get("cases", CASES), pilot_cases=config.get("pilot_cases"))
        if is_batch2:
            if verify_batch1_reference() != binding["batch1_reference"]:
                raise ValueError("Historical Batch 1 evidence changed")
            summary["batch_id"] = "batch-2"
            if phase == "pilot":
                _, pilot_sha, resources = _pilot_resources(output, budget.data)
                summary.update(pilot_result_sha256=pilot_sha, resources_for_operator_review=resources, full_execution_requires_explicit_resource_review=True)
            else:
                reference = json.loads((ROOT / "evidence/m02-b-batch1-attempt-2/full-summary.json").read_text())["models"]["rf48"]
                summary["stored_rf48_reference"] = reference
                summary["comparison_deltas"] = {case: {metric: summary["models"][case]["zero_clipped"]["pooled"][metric] - reference["zero_clipped"]["pooled"][metric] for metric in ("mae", "rmse", "mean_signed_error")} for case in B2_CASES}
        elif attempt_id is not None:
            if verify_pilot_reference() != binding["pilot_reference"]:
                raise ValueError("Historical pilot reference changed")
            summary["attempt_id"] = attempt_id
        summary.update(reproducibility=binding, reserved_seconds=budget.data["reserved_seconds"], wall_seconds_remaining=budget.wall_remaining(), limitations=["RAM monitored, not OS-capped", "CPU affinity/pools limited to four; OS helper threads may exceed four", "Historical development exposure; no official-test selection or champion changes", "Pilot scores are not final model-selection evidence"])
        atomic_json(output / (phase + "-summary.json"), summary)
        budget.checkpoint()
        if is_batch2:
            finalize_batch2(output, phase, budget)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--batch-id", choices=("batch-1", "batch-2"), default="batch-1")
    parser.add_argument("--pilot-resource-review", help="Exact completed XGB pilot result hash, reviewed by the operator")
    parser.add_argument("--execute-authorized", action="store_true", help="Requires separate CEO execution approval")
    parser.add_argument("--attempt-id", choices=("attempt-2",), help="One separately approved full-execution namespace")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--create-attempt", action="store_true", help="Exclusive first creation; never resets existing state")
    actions.add_argument("--resume-attempt", action="store_true", help="Explicit resume of intact, unexpired state only")
    parser.add_argument("--worker-spec", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker_spec is not None:
        if not args.execute_authorized or args.worker_spec.resolve().parent != Path.cwd().resolve():
            parser.error("Authorized supervised worker specification required")
        spec = json.loads(args.worker_spec.read_text())
        expected_binding = bindings()
        worker_batch = spec.get("binding", {}).get("batch_id", "batch-1")
        if worker_batch == "batch-2":
            phase = spec["phase"]
            if not Path.cwd().resolve().is_relative_to(batch2_paths(phase)[0]):
                parser.error("Batch 2 worker outside its namespace")
            review_sha = spec["binding"].get("pilot_reference", {}).get("result_sha256")
            _, expected_binding = read_batch2(batch2_phase_binding(phase, review_sha), phase=phase, worker_case=case_key(phase, spec["case"], spec["fold"]))
        elif spec.get("binding", {}).get("attempt_id") == "attempt-2":
            if spec["phase"] != "full" or not Path.cwd().resolve().is_relative_to(attempt_paths()[0]):
                parser.error("Attempt 2 worker outside its full-execution namespace")
            _, expected_binding = read_attempt_2(expected_binding, verify_pilot_reference(), worker_case=case_key(spec["phase"], spec["case"], spec["fold"]))
        if spec.get("execute_authorized") is not True or spec["binding"] != expected_binding:
            parser.error("Worker binding/authorization mismatch")
        try:
            result = execute_case(spec["raw_dir"], spec["phase"], spec["case"], spec["fold"], execute_authorized=True, batch_id=worker_batch)
        except Exception as error:
            result = {"status": "FAIL", "error_category": "case_failed", "error_type": type(error).__name__}
        atomic_json(Path.cwd() / "worker.json", result)
        return 0 if result["status"] == "PASS" else 1
    config = load_batch2_config() if args.batch_id == "batch-2" else load_config()
    if (args.create_attempt or args.resume_attempt) and (not args.execute_authorized or (args.attempt_id is None and args.batch_id != "batch-2")):
        parser.error("Attempt creation/resume needs explicit selection and execution approval")
    if not args.execute_authorized:
        readiness = batch2_preflight(args.raw_dir, args.phase, args.pilot_resource_review) if args.batch_id == "batch-2" else preflight(config)
        print(json.dumps({"mode": "preflight_only", "training_executed": False, "batch_id": args.batch_id, "attempt_id": args.attempt_id, "cases": config["cases"], "pilot_folds": [1], "full_folds": [1, 2, 3], "hardware": readiness}, allow_nan=False))
        return 0
    if args.raw_dir is None:
        parser.error("--raw-dir required for explicitly authorized execution")
    result = run_batch(args.raw_dir, args.phase, execute_authorized=True, attempt_id=args.attempt_id, create_attempt=args.create_attempt, resume_attempt=args.resume_attempt, batch_id=args.batch_id, pilot_resource_review=args.pilot_resource_review)
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
