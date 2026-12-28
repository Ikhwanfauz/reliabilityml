"""Synthetic FD003 runner fixtures and mocks only; never fit real data or models."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from reliabilityml import ablation_runner as legacy
from reliabilityml import fd003_foundation as foundation
from reliabilityml import fd003_runner as runner
from reliabilityml import evaluation_supervisor as supervisor


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "configs/evaluation/fd003-v1"
CHANNELS = [
    "cycle", "setting_1", "setting_2",
    *[f"sensor_{index}" for index in range(1, 16)],
    "sensor_17", "sensor_20", "sensor_21",
]
SENSORS = [column for column in CHANNELS if column.startswith("sensor_")]
RF_FEATURES = (
    list(CHANNELS)
    + [f"{sensor}_mean_5" for sensor in SENSORS]
    + [f"{sensor}_std_5" for sensor in SENSORS]
)


class Clock:
    def __init__(self):
        self.now, self.mono = 1000.0, 0.0

    def wall(self):
        return self.now

    def monotonic(self):
        return self.mono

    def advance(self, seconds):
        self.now += seconds
        self.mono += seconds


def make_identity(check_ids=None, *, fit_rows=70, inner_training_rows=50, fold=1):
    check_ids = list(range(1, 5)) if check_ids is None else list(check_ids)
    return {
        "training_keys_sha256": legacy.canonical_hash(["train-keys", fold]),
        "endpoint_keys_sha256": legacy.canonical_hash(["endpoint-keys", fold]),
        "fit_rows": int(fit_rows),
        "sample_count": len(check_ids),
        "check_engine_ids": check_ids,
        "inner_training_rows": int(inner_training_rows),
        "inner_membership_sha256": legacy.canonical_hash(["inner-members", fold]),
        "inner_endpoint_keys_sha256": legacy.canonical_hash(["inner-stop", fold]),
        "channels": list(CHANNELS),
        "channels_sha256": legacy.canonical_hash(CHANNELS),
        "rf_features": list(RF_FEATURES),
        "rf_features_sha256": legacy.canonical_hash(RF_FEATURES),
        "selected_sensors": list(SENSORS),
        "dropped_channels": ["setting_3", "sensor_16", "sensor_18", "sensor_19"],
        "feature_selection": "fit_fold_nonconstant_v1",
    }


def base_arrays(*, n=70, m=4, inner_rows=50, stop_rows=14):
    channels, features = len(CHANNELS), len(RF_FEATURES)
    train_x = (np.arange(n * 30 * channels, dtype=np.float32).reshape(n, 30, channels) % 97) / 10.0
    train_y = np.arange(n, dtype=np.float32)
    inner_indices = np.arange(inner_rows, dtype=np.int64)
    stop_x = np.ascontiguousarray(train_x[:stop_rows] + 0.5, dtype=np.float32)
    stop_y = np.ascontiguousarray(train_y[:stop_rows] + 1.0, dtype=np.float32)
    eval_x = (np.arange(m * 30 * channels, dtype=np.float32).reshape(m, 30, channels) % 89) / 10.0
    rf_x = (np.arange(n * features, dtype=np.float32).reshape(n, features) % 83) / 10.0
    rf_eval_x = (np.arange(m * features, dtype=np.float32).reshape(m, features) % 79) / 10.0
    return {
        "train_x": np.ascontiguousarray(train_x, dtype=np.float32),
        "train_y": np.ascontiguousarray(train_y, dtype=np.float32),
        "inner_indices": inner_indices,
        "stop_x": stop_x,
        "stop_y": stop_y,
        "eval_x": np.ascontiguousarray(eval_x, dtype=np.float32),
        "rf_x": np.ascontiguousarray(rf_x, dtype=np.float32),
        "rf_eval_x": np.ascontiguousarray(rf_eval_x, dtype=np.float32),
    }


def resource(cap=360, **overrides):
    value = {
        "timed_out": False,
        "exit_code": 0,
        "active_processes_after_cleanup": 0,
        "wall_seconds": 1.0,
        "timeout_seconds": cap,
        "allowed_logical_cpus": 4,
        "cpu_thread_limit": 4,
        "peak_job_commit_bytes": 123456,
        "memory_enforcement": "monitoring-only",
    }
    value.update(overrides)
    return value


def valid_post_import(config=None):
    config = runner.load_config() if config is None else config
    return {
        "available_ram_bytes": config["minimum_available_ram_bytes"],
        "memory_load_percent": 10.0,
        "cpu_busy_percent": 5.0,
        "available_logical_cpus": 4,
        "disk_free_bytes": config["minimum_disk_free_bytes"] + 1024,
        "stop_reasons": [],
        "report_ready": True,
    }


def valid_probe_hardware(config=None, **overrides):
    config = runner.load_config() if config is None else config
    value = {
        "execution_ready": True,
        "stop_reasons": [],
        "available_ram_bytes": config["minimum_available_ram_bytes"],
        "memory_load_percent": 10.0,
        "cpu_busy_percent": 5.0,
        "available_logical_cpus": 4,
    }
    value.update(overrides)
    return value


def make_probe_tf(*, cuda_build=False, visible_gpu=()):
    mocks = {
        "set_visible": Mock(),
        "set_intra": Mock(),
        "set_inter": Mock(),
        "determinism": Mock(),
        "get_visible": Mock(return_value=list(visible_gpu)),
    }
    tf = SimpleNamespace(
        sysconfig=SimpleNamespace(get_build_info=lambda: {"is_cuda_build": cuda_build}),
        config=SimpleNamespace(
            set_visible_devices=mocks["set_visible"],
            threading=SimpleNamespace(
                set_intra_op_parallelism_threads=mocks["set_intra"],
                set_inter_op_parallelism_threads=mocks["set_inter"],
            ),
            experimental=SimpleNamespace(enable_op_determinism=mocks["determinism"]),
            get_visible_devices=mocks["get_visible"],
        ),
    )
    return tf, mocks


def probe_payload(config=None, *, status="PASS", failure=None, post_import=None, **overrides):
    config = runner.load_config() if config is None else config
    payload = {
        "schema_version": 1,
        "status": status,
        "cpu_build": True,
        "visible_gpu_count": 0,
        "tensorflow_runtime": dict(config["tensorflow_runtime"]),
        "post_import": valid_post_import(config) if post_import is None else post_import,
        "failure": failure,
    }
    if status == "FAIL":
        payload.update(cpu_build=None, visible_gpu_count=None, tensorflow_runtime=None)
    payload.update(overrides)
    return payload


def probe_pass_report():
    config = runner.load_config()
    return {
        "executed": True,
        "status": "PASS",
        "execution_ready": True,
        "stop_reasons": [],
        "timeout_seconds": runner.PROBE_TIMEOUT_SECONDS,
        "resources": {
            "exit_code": 0, "timed_out": False, "wall_seconds": 1.0,
            "timeout_seconds": runner.PROBE_TIMEOUT_SECONDS,
            "peak_job_commit_bytes": 123456, "allowed_logical_cpus": 4,
            "cpu_thread_limit": 4,
        },
        "post_import": valid_post_import(config),
        "failure": None,
    }


def assert_worker_error_file(scratch, expected_stage):
    path = Path(scratch) / "worker-error.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert set(record) == {
        "schema_version", "status", "stage", "error_type", "message", "message_truncated",
    }
    assert record["schema_version"] == 1 and record["status"] == "ERROR"
    assert record["stage"] == expected_stage
    assert isinstance(record["error_type"], str) and record["error_type"]
    assert isinstance(record["message"], str)
    assert len(record["message"]) <= runner.MAX_ERROR_MESSAGE_CHARS
    assert type(record["message_truncated"]) is bool
    assert "C:\\" not in record["message"] and "/Users/" not in record["message"]
    assert not (Path(scratch) / "worker-error.json.pending").exists()
    return record


def test_matrix_limits_budget_separation_and_namespaces():
    pilot, full = runner.matrix("pilot"), runner.matrix("full")
    assert pilot == [
        ("lstm32", 1, 360), ("gru32", 1, 360), ("rf-matched", 1, 120),
    ]
    assert len(full) == 9 and {fold for _, fold, _ in full} == {1, 2, 3}
    assert {(case, cap) for case, _, cap in full} == {
        ("lstm32", 600), ("gru32", 600), ("rf-matched", 120),
    }
    assert sum(cap + 5 for _, _, cap in pilot) == 855
    assert sum(cap + 5 for _, _, cap in full) == 4005
    config = runner.load_config()
    assert config["pilot_budget_seconds"] == 1200
    assert config["full_budget_seconds"] == 4500
    assert config["threads"] == 4 and config["device"] == "cpu"
    assert config["minimum_available_ram_bytes"] == 4294967296
    assert config["ram_enforcement"] == "monitoring-only"
    pilots, fulls = runner.paths("pilot"), runner.paths("full")
    assert pilots[0] == ROOT / "evidence/m02-d-fd003-v1-pilot"
    assert fulls[0] == ROOT / "evidence/m02-d-fd003-v1-full"
    assert pilots[1] == ROOT / "evidence/m02-d-fd003-v1-pilot.claim.json"
    assert fulls[1] == ROOT / "evidence/m02-d-fd003-v1-full.claim.json"
    assert pilots[2] == fulls[2] == ROOT / "evidence/m02-b-execution.lock"
    assert pilots[0] != fulls[0] and pilots[1] != fulls[1]


@pytest.mark.parametrize(
    "field,value",
    [
        ("threads", 8), ("maximum_epochs", 21), ("full_budget_seconds", 5000),
        ("pilot_budget_seconds", 2400), ("window", 20), ("protocol", "other"),
        ("evaluation_scope", "cross_dataset_transfer"), ("folds", [1, 2]),
        ("inner_stopping_fraction", 0.5), ("device", "gpu"),
    ],
)
def test_config_tampering_rejected(tmp_path, monkeypatch, field, value):
    config = runner.load_config()
    config[field] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(runner, "CONFIG", path)
    with pytest.raises(ValueError):
        runner.load_config()


def test_default_and_library_calls_never_train_or_allocate(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    dispatch = Mock()
    monkeypatch.setattr(runner, "run", dispatch)
    monkeypatch.setattr(
        runner, "preflight",
        lambda *args, **kwargs: {"training_executed": False, "execution_ready": False},
    )
    assert runner.main([]) == 0
    assert json.loads(capsys.readouterr().out)["training_executed"] is False
    dispatch.assert_not_called()
    with pytest.raises(PermissionError):
        runner.worker(tmp_path)
    with pytest.raises(PermissionError):
        runner.train_neural({}, "lstm32", "pilot")
    with pytest.raises(SystemExit):
        runner.main(["--create-attempt"])
    with pytest.raises(SystemExit):
        runner.main(["--execute-authorized"])
    with pytest.raises(SystemExit):
        runner.main(["--worker"])
    assert list(tmp_path.iterdir()) == []


def test_import_does_not_load_numpy_pandas_or_tensorflow(tmp_path):
    code = (
        "import sys; import reliabilityml.fd003_runner; "
        "assert not {'numpy','pandas','tensorflow'} & set(sys.modules)"
    )
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, env=env, check=True, timeout=30)


def test_frozen_inner_ids_match_config_and_feature_widths_without_dataset_access():
    frozen = foundation.load_frozen(runner.load_config()["frozen_checksums_sha256"])
    config = runner.load_config()
    assert [fold["fold"] for fold in frozen["splits.json"]["folds"]] == [1, 2, 3]
    assert [len(fold["fit_ids"]) for fold in frozen["splits.json"]["folds"]] == [66, 67, 67]
    assert [len(fold["check_ids"]) for fold in frozen["splits.json"]["folds"]] == [34, 33, 33]
    for membership in frozen["splits.json"]["folds"]:
        inner = runner.inner_membership(membership)
        assert inner == config["inner_memberships"][str(membership["fold"])]
        assert set(inner["training_ids"]).isdisjoint(inner["stopping_ids"])
        assert set(inner["training_ids"] + inner["stopping_ids"]) == set(membership["fit_ids"])
        assert set(inner["stopping_ids"]).isdisjoint(membership["check_ids"])
        assert len(inner["training_ids"]) == (52 if membership["fold"] == 1 else 53)
        assert len(inner["stopping_ids"]) == 14
    assert len(CHANNELS) == 21 and len(SENSORS) == 18 and len(RF_FEATURES) == 57


def test_four_gib_ram_and_cpu_threshold_gate(monkeypatch):
    healthy = {
        "available_logical_cpus": 16,
        "available_ram_bytes": 4294967296,
        "memory_load_percent": 70,
        "cpu_busy_percent": 5,
        "gpu_used": False,
    }
    monkeypatch.setattr(legacy, "_hardware", lambda: dict(healthy))
    assert legacy.preflight(runner.load_config())["execution_ready"]
    monkeypatch.setattr(
        legacy, "_hardware",
        lambda: {**healthy, "available_ram_bytes": 4294967295},
    )
    blocked = legacy.preflight(runner.load_config())
    assert not blocked["execution_ready"] and "low_available_ram" in blocked["stop_reasons"]
    assert blocked["gpu_used"] is False
    monkeypatch.setattr(
        legacy, "_hardware",
        lambda: {**healthy, "available_logical_cpus": 0, "memory_load_percent": 95, "cpu_busy_percent": None},
    )
    worse = legacy.preflight(runner.load_config())
    assert {"no_available_cpu", "memory_pressure", "cpu_pressure_or_unknown"} <= set(worse["stop_reasons"])


def test_preflight_read_only_success_and_blocks(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "base_binding", lambda interpreter: {"synthetic": True})
    monkeypatch.setattr(runner, "load_training_protocol", lambda source: (None, {}))
    monkeypatch.setattr(
        runner.legacy, "preflight",
        lambda config: {
            "execution_ready": True, "stop_reasons": [], "gpu_used": False,
            "available_ram_bytes": 8 * 1024**3,
        },
    )
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda path: SimpleNamespace(free=10 * 1024**3))
    probe = Mock(return_value=probe_pass_report())
    monkeypatch.setattr(runner, "startup_probe", probe)
    interpreter = tmp_path / "python.exe"
    ready = runner.preflight(raw, interpreter=interpreter, phase="pilot")
    assert ready["execution_ready"] and ready["training_executed"] is False
    assert ready["remaining_seconds"] == 1200 and ready["required_seconds"] == 855
    assert ready["startup_probe"] == probe.return_value
    assert not (tmp_path / "evidence").exists()

    missing_source = runner.preflight(None, interpreter=interpreter, phase="pilot")
    assert not missing_source["execution_ready"]
    assert "training_dataset_not_supplied" in missing_source["stop_reasons"]
    assert missing_source["startup_probe"]["status"] == "SKIPPED"
    assert missing_source["startup_probe"]["executed"] is False

    monkeypatch.setattr(runner.shutil, "disk_usage", lambda path: SimpleNamespace(free=1))
    low_disk = runner.preflight(raw, interpreter=interpreter, phase="pilot")
    assert not low_disk["execution_ready"] and "insufficient_disk" in low_disk["stop_reasons"]
    assert low_disk["startup_probe"]["status"] == "SKIPPED"

    monkeypatch.setattr(runner.shutil, "disk_usage", lambda path: SimpleNamespace(free=10 * 1024**3))
    monkeypatch.setattr(
        runner.legacy, "preflight",
        lambda config: {"execution_ready": False, "stop_reasons": ["low_available_ram"]},
    )
    low_ram = runner.preflight(raw, interpreter=interpreter, phase="pilot")
    assert not low_ram["execution_ready"] and low_ram["stop_reasons"] == ["low_available_ram"]
    assert low_ram["startup_probe"]["status"] == "SKIPPED"
    assert low_ram["startup_probe"]["stop_reasons"] == ["skipped_due_to_preflight_block"]

    monkeypatch.setattr(runner.legacy, "preflight", lambda config: {"execution_ready": True, "stop_reasons": []})
    monkeypatch.setattr(runner, "tf_interpreter", Mock(side_effect=RuntimeError("missing tf")))
    missing_runtime = runner.preflight(raw, phase="pilot")
    assert not missing_runtime["execution_ready"]
    assert any("protocol_runtime_or_phase_unverified" in reason for reason in missing_runtime["stop_reasons"])
    assert missing_runtime["startup_probe"]["status"] == "SKIPPED"
    probe.assert_called_once_with(interpreter)
    assert not (tmp_path / "evidence").exists()


def test_preflight_probe_failure_blocks_and_runtime_error_is_sanitized(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "base_binding", lambda interpreter: {"synthetic": True})
    monkeypatch.setattr(runner, "load_training_protocol", lambda source: (None, {}))
    monkeypatch.setattr(
        runner.legacy, "preflight",
        lambda config: {
            "execution_ready": True, "stop_reasons": [], "gpu_used": False,
            "available_ram_bytes": 8 * 1024**3,
        },
    )
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda path: SimpleNamespace(free=10 * 1024**3))
    interpreter = tmp_path / "python.exe"
    failed_probe = {
        **probe_pass_report(), "status": "FAIL", "execution_ready": False,
        "stop_reasons": ["tensorflow_startup_probe_failed"],
        "failure": {
            "stage": "tensorflow_import", "error_type": "ImportError",
            "message": "DLL load failed", "message_truncated": False,
        },
    }
    monkeypatch.setattr(runner, "startup_probe", lambda interp: failed_probe)
    blocked = runner.preflight(raw, interpreter=interpreter, phase="pilot")
    assert blocked["execution_ready"] is False
    assert blocked["stop_reasons"] == ["tensorflow_startup_probe_failed"]
    assert blocked["startup_probe"] == failed_probe
    assert not (tmp_path / "evidence").exists()

    monkeypatch.setattr(
        runner, "startup_probe",
        Mock(side_effect=RuntimeError(
            "probe launch C:\\Users\\Secret User\\lab\\probe.py token=abc123 " + "z" * 400
        )),
    )
    errored = runner.preflight(raw, interpreter=interpreter, phase="pilot")
    assert errored["execution_ready"] is False
    report = errored["startup_probe"]
    assert report["status"] == "FAIL" and report["failure"]["stage"] == "probe_setup"
    assert report["failure"]["error_type"] == "RuntimeError"
    assert report["failure"]["message_truncated"] is True
    message = report["failure"]["message"]
    assert len(message) <= runner.MAX_ERROR_MESSAGE_CHARS
    assert message.startswith("probe launch <path>")
    assert "C:\\" not in message and "Secret User" not in message and "abc123" not in message


def test_run_probe_failure_creates_no_claim_or_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    raw = tmp_path / "raw"
    raw.mkdir()
    interpreter = tmp_path / "python.exe"
    interpreter.write_bytes(b"synthetic")
    monkeypatch.setattr(runner, "tf_interpreter", lambda: interpreter)
    monkeypatch.setattr(runner, "base_binding", lambda interp: {"synthetic": True})
    monkeypatch.setattr(runner, "load_training_protocol", lambda source: (None, {}))
    monkeypatch.setattr(
        runner.legacy, "preflight",
        lambda config: {
            "execution_ready": True, "stop_reasons": [], "gpu_used": False,
            "available_ram_bytes": 8 * 1024**3,
        },
    )
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda path: SimpleNamespace(free=10 * 1024**3))
    probe = Mock(return_value={
        **probe_pass_report(), "status": "FAIL", "execution_ready": False,
        "stop_reasons": ["tensorflow_startup_probe_timeout"], "failure": {
            "stage": "probe_controls", "error_type": "RuntimeError",
            "message": "Supervised startup probe deadline/resource/cleanup check failed",
            "message_truncated": False,
        },
    })
    monkeypatch.setattr(runner, "startup_probe", probe)
    with pytest.raises(RuntimeError, match="Preflight blocked; no allocation created"):
        runner.run(raw, "pilot", execute_authorized=True, create=True)
    out, claim, lock = runner.paths("pilot")
    probe.assert_called_once_with(interpreter)
    assert not out.exists() and not claim.exists()
    assert not list(tmp_path.glob("evidence/m02-d-fd003-v1-pilot*"))
    assert lock.exists()


def test_base_binding_records_source_frozen_runtime_and_interpreter_hashes(monkeypatch):
    old = Mock(return_value={"synthetic": True})
    monkeypatch.setattr(runner.legacy, "_frozen", old)
    config = runner.load_config()
    fake_interpreter = Path(sys.executable)
    monkeypatch.setattr(
        runner, "inspect_tf_runtime",
        lambda interpreter: {"runtime": dict(config["tensorflow_runtime"]), "cpu_build": True},
    )
    base = runner.base_binding(fake_interpreter)
    old.assert_called_once()
    assert base["protocol"] == "fd003-dl-v1"
    assert base["config_sha256"] == legacy.byte_hash(runner.CONFIG)
    assert set(base["source_sha256"]) == set(runner.SOURCE_FILES)
    for name, digest in base["source_sha256"].items():
        assert digest == legacy.byte_hash(ROOT / name)
    assert base["frozen_file_sha256"] == {
        path.name: legacy.byte_hash(path) for path in sorted(FROZEN.glob("*.json"))
    }
    dataset = foundation.load_frozen(config["frozen_checksums_sha256"])["dataset.json"]
    assert base["dataset_sha256"] == dataset["files"]["train_FD003.txt"]["sha256"]
    assert base["main_runtime"] == config["main_runtime"]
    assert base["tensorflow_runtime"] == config["tensorflow_runtime"]
    assert base["main_interpreter_sha256"] == legacy.byte_hash(sys.executable)
    assert base["tensorflow_interpreter_sha256"] == legacy.byte_hash(fake_interpreter)


def test_static_integrity_verifies_all_receipts_and_tampering_fails(monkeypatch):
    config = runner.load_config()
    frozen = foundation.load_frozen(config["frozen_checksums_sha256"])
    base = {
        "config_sha256": legacy.byte_hash(runner.CONFIG),
        "source_sha256": {name: legacy.byte_hash(ROOT / name) for name in runner.SOURCE_FILES},
        "frozen_file_sha256": {path.name: legacy.byte_hash(path) for path in sorted(FROZEN.glob("*.json"))},
        "main_runtime": dict(config["main_runtime"]),
        "dataset_sha256": frozen["dataset.json"]["files"]["train_FD003.txt"]["sha256"],
    }
    runner.static_integrity(base)
    tampered = [
        {**base, "config_sha256": "0" * 64},
        {**base, "source_sha256": {**base["source_sha256"], runner.SOURCE_FILES[0]: "0" * 64}},
        {**base, "frozen_file_sha256": {**base["frozen_file_sha256"], "dataset.json": "0" * 64}},
        {**base, "main_runtime": {**base["main_runtime"], "python": "0.0.0"}},
        {**base, "dataset_sha256": "0" * 64},
    ]
    for binding in tampered:
        with pytest.raises(ValueError):
            runner.static_integrity(binding)
    # A changed copied config fails hash/anchor verification without touching repo files.
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        copied = Path(directory) / "config.json"
        value = runner.load_config()
        value["threads"] = 8
        copied.write_text(json.dumps(value))
        monkeypatch.setattr(runner, "CONFIG", copied)
        with pytest.raises(ValueError):
            runner.static_integrity({**base, "config_sha256": legacy.byte_hash(copied)})


@pytest.fixture
def real_integrity_binding():
    """Actual anchored artifacts/source receipts; no probes, workers or fitting."""
    config = runner.load_config()
    dataset = json.loads((FROZEN / "dataset.json").read_text())
    return {
        "config_sha256": legacy.byte_hash(runner.CONFIG),
        "source_sha256": {name: legacy.byte_hash(ROOT / name) for name in runner.SOURCE_FILES},
        "frozen_file_sha256": {p.name: legacy.byte_hash(p) for p in FROZEN.glob("*.json")},
        "dataset_sha256": dataset["files"]["train_FD003.txt"]["sha256"],
        **{profile + "_runtime": dict(config[profile + "_runtime"])
           for profile in ("main", "tensorflow")},
        **{profile + "_interpreter_sha256": legacy.byte_hash(sys.executable)
           for profile in ("main", "tensorflow")},
    }


def synthetic_process_metadata(monkeypatch, profile):
    """Model installed metadata only, including foundation's local version import."""
    import importlib.metadata
    expected = runner.load_config()[profile + "_runtime"]
    monkeypatch.setattr(runner, "version", lambda name: expected[name])
    monkeypatch.setattr(importlib.metadata, "version", lambda name: expected[name])
    monkeypatch.setattr(runner.platform, "python_version", lambda: expected["python"])


@pytest.mark.parametrize("case", runner.CASES)
def test_real_integrity_path_uses_approved_process_profile(case, real_integrity_binding, monkeypatch):
    profile = "main" if case == "rf-matched" else "tensorflow"
    synthetic_process_metadata(monkeypatch, profile)
    # This is the real integrity/runtime helper invoked after worker transfer validation.
    runner.worker_runtime_integrity(real_integrity_binding, case)
    if profile == "tensorflow":
        assert runner.runtime(profile)["pandas"] == "3.1.0"
        assert real_integrity_binding["main_runtime"]["pandas"] == "3.0.6"
        with pytest.raises(ValueError, match="FD003 frozen runtime mismatch"):
            runner.static_integrity(real_integrity_binding)
    else:
        runner.static_integrity(real_integrity_binding)


@pytest.mark.parametrize("case", runner.CASES)
@pytest.mark.parametrize("field", ["pandas", "python", "interpreter", "runtime_receipt"])
def test_real_integrity_path_rejects_unapproved_process(
    case, field, real_integrity_binding, monkeypatch,
):
    profile = "main" if case == "rf-matched" else "tensorflow"
    synthetic_process_metadata(monkeypatch, profile)
    if field == "interpreter":
        real_integrity_binding[profile + "_interpreter_sha256"] = "0" * 64
    elif field == "runtime_receipt":
        real_integrity_binding[profile + "_runtime"]["pandas"] = "0.0.0"
    elif field == "python":
        monkeypatch.setattr(runner.platform, "python_version", lambda: "0.0.0")
    else:
        approved = runner.load_config()[profile + "_runtime"]
        def wrong_version(name):
            return "0.0.0" if name == "pandas" else approved[name]
        import importlib.metadata
        monkeypatch.setattr(runner, "version", wrong_version)
        monkeypatch.setattr(importlib.metadata, "version", wrong_version)
    with pytest.raises(ValueError):
        runner.worker_runtime_integrity(real_integrity_binding, case)


@pytest.mark.parametrize("case", ["lstm32", "gru32"])
@pytest.mark.parametrize("tamper", [
    "config", "source", "frozen", "coordinator", "dataset", "missing_source", "missing_frozen",
    "checksum_anchor", "frozen_source",
])
def test_neural_real_integrity_rejects_tampering(
    case, tamper, real_integrity_binding, monkeypatch,
):
    synthetic_process_metadata(monkeypatch, "tensorflow")
    base = real_integrity_binding
    if tamper == "config":
        base["config_sha256"] = "0" * 64
    elif tamper == "source":
        base["source_sha256"][runner.SOURCE_FILES[0]] = "0" * 64
    elif tamper == "frozen":
        base["frozen_file_sha256"]["splits.json"] = "0" * 64
    elif tamper == "coordinator":
        base["main_runtime"]["pandas"] = "3.1.0"
    elif tamper == "dataset":
        base["dataset_sha256"] = "0" * 64
    elif tamper == "missing_source":
        base["source_sha256"].pop(runner.SOURCE_FILES[0])
    elif tamper == "missing_frozen":
        base["frozen_file_sha256"].pop("endpoints.json")
    else:
        original = foundation.text_hash
        target = (FROZEN / "checksums.json" if tamper == "checksum_anchor"
                  else ROOT / "src/reliabilityml/fd003_foundation.py")
        monkeypatch.setattr(foundation, "text_hash",
                            lambda path: "0" * 64 if Path(path) == target else original(path))
    with pytest.raises(ValueError):
        runner.worker_runtime_integrity(base, case)


def test_inspect_tf_runtime_metadata_probe_and_rejects_wrong_profile(tmp_path, monkeypatch):
    expected = runner.load_config()["tensorflow_runtime"]
    call = Mock(return_value=SimpleNamespace(
        stdout=json.dumps({"runtime": expected, "cpu_build": True})
    ))
    monkeypatch.setattr(runner.subprocess, "run", call)
    interpreter = tmp_path / "python.exe"
    assert runner.inspect_tf_runtime(interpreter)["cpu_build"] is True
    command = call.call_args.args[0]
    assert command[0] == str(interpreter) and "-I" in command and "-B" in command
    assert "import tensorflow" not in command[-1]
    env = call.call_args.kwargs["env"]
    assert env["PYTHONDONTWRITEBYTECODE"] == "1" and env["CUDA_VISIBLE_DEVICES"] == "-1"
    assert call.call_args.kwargs["timeout"] == 30 and call.call_args.kwargs["check"] is True
    for wrong in (
        {"runtime": {**expected, "pandas": "3.0.6"}, "cpu_build": True},
        {"runtime": expected, "cpu_build": False},
    ):
        call.return_value.stdout = json.dumps(wrong)
        with pytest.raises(ValueError):
            runner.inspect_tf_runtime(interpreter)


def test_tf_interpreter_requires_existing_runtime(tmp_path, monkeypatch):
    fake_prefix = tmp_path / "envs" / "reliabilityml"
    monkeypatch.setattr(runner.sys, "prefix", str(fake_prefix))
    with pytest.raises(RuntimeError, match="Existing reliabilityml-tf"):
        runner.tf_interpreter()
    target = tmp_path / "envs" / "reliabilityml-tf"
    target.mkdir(parents=True)
    interpreter = target / "python.exe"
    interpreter.write_bytes(b"synthetic")
    assert runner.tf_interpreter() == interpreter.resolve()


def test_selected_arrays_case_phase_contract_excludes_labels():
    arrays = base_arrays()
    for case in runner.CASES:
        pilot = runner.selected_arrays(arrays, case, "pilot")
        full = runner.selected_arrays(arrays, case, "full")
        assert "eval_x" not in pilot and "eval_x" in full
        assert not {"eval_y", "targets", "rul", "final_cycle"} & (set(pilot) | set(full))
        if case == "rf-matched":
            assert pilot == {"train_x": arrays["rf_x"], "train_y": arrays["train_y"]}
            assert full["eval_x"] is arrays["rf_eval_x"]
            assert full["train_x"] is arrays["rf_x"]
        else:
            assert set(pilot) == {"train_x", "train_y", "inner_indices", "stop_x", "stop_y"}
            assert full["eval_x"] is arrays["eval_x"]
    for bad in (("unknown", "pilot"), ("lstm32", "unknown")):
        with pytest.raises(ValueError):
            runner.selected_arrays(arrays, *bad)


@pytest.mark.parametrize(
    "case,phase",
    [("lstm32", "pilot"), ("gru32", "full"), ("rf-matched", "pilot"), ("rf-matched", "full")],
)
def test_cross_runtime_transfer_numeric_roundtrip(tmp_path, case, phase):
    arrays, identity = base_arrays(), make_identity()
    binding = {"phase": phase, "synthetic": True}
    interpreter = tmp_path / "python.exe"
    interpreter.write_bytes(b"synthetic")
    selected = runner.selected_arrays(arrays, case, phase)
    digest = runner.write_transfer(tmp_path, selected, binding, case, 1, identity)
    manifest, read = runner.read_transfer(tmp_path, digest, binding, runner.case_key(case, 1))
    assert manifest["identity"] == identity
    assert manifest["binding"] == binding and manifest["case"] == case and manifest["fold"] == 1
    assert set(manifest["arrays"]) == set(selected)
    for name in selected:
        assert read[name].dtype == selected[name].dtype
        np.testing.assert_array_equal(read[name], selected[name])
    assert not {"eval_y", "targets", "rul"} & set(read)
    if phase == "pilot":
        assert "eval_x" not in read


@pytest.mark.parametrize(
    "kind",
    [
        "hash", "path", "shape", "dtype", "outer_labels", "nonfinite",
        "key", "identity", "binding", "digest",
    ],
)
def test_transfer_tampering_and_injected_outer_labels_rejected(tmp_path, kind):
    arrays, identity = base_arrays(), make_identity()
    binding = {"phase": "full", "synthetic": True}
    selected = runner.selected_arrays(arrays, "lstm32", "full")
    digest = runner.write_transfer(tmp_path, selected, binding, "lstm32", 1, identity)
    manifest_path = tmp_path / "transfer.json"
    manifest = json.loads(manifest_path.read_text())
    key = runner.case_key("lstm32", 1)
    if kind == "hash":
        (tmp_path / "train_y.npy").write_bytes(b"corrupt synthetic payload")
    elif kind == "path":
        manifest["arrays"]["../escape"] = manifest["arrays"].pop("train_y")
    elif kind == "shape":
        manifest["arrays"]["train_y"]["shape"] = [1]
    elif kind == "dtype":
        manifest["arrays"]["train_y"]["dtype"] = "object"
    elif kind == "outer_labels":
        manifest["arrays"]["eval_y"] = manifest["arrays"]["train_y"]
    elif kind == "nonfinite":
        values = selected["train_y"].copy()
        values[0] = np.nan
        np.save(tmp_path / "train_y.npy", values)
        manifest["arrays"]["train_y"]["sha256"] = legacy.byte_hash(tmp_path / "train_y.npy")
    elif kind == "key":
        key = runner.case_key("gru32", 1)
    elif kind == "identity":
        manifest["identity"]["fit_rows"] = 1
    elif kind == "binding":
        manifest["binding"]["synthetic"] = False
    else:
        digest = "0" * 64
    if kind not in ("hash", "key", "digest"):
        manifest_path.write_text(json.dumps(manifest))
        digest = legacy.byte_hash(manifest_path)
    with pytest.raises(ValueError):
        runner.read_transfer(tmp_path, digest, binding, key)


def test_huge_npy_header_rejected_before_allocation(tmp_path, monkeypatch):
    arrays, identity = base_arrays(), make_identity()
    binding = {"phase": "full"}
    runner.write_transfer(
        tmp_path, runner.selected_arrays(arrays, "lstm32", "full"),
        binding, "lstm32", 1, identity,
    )
    array_path = tmp_path / "train_x.npy"
    with array_path.open("wb") as stream:
        np.lib.format.write_array_header_1_0(
            stream, {"descr": "<f4", "fortran_order": False, "shape": (2**31, 30, len(CHANNELS))}
        )
    manifest_path = tmp_path / "transfer.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["arrays"]["train_x"].update(
        shape=[2**31, 30, len(CHANNELS)],
        sha256=legacy.byte_hash(array_path),
    )
    manifest_path.write_text(json.dumps(manifest))
    loader = Mock()
    monkeypatch.setattr(np, "load", loader)
    with pytest.raises(ValueError):
        runner.read_transfer(tmp_path, legacy.byte_hash(manifest_path), binding, "lstm32-f1")
    loader.assert_not_called()


def test_transfer_size_limits_enforced_before_loading(tmp_path, monkeypatch):
    arrays, identity = base_arrays(), make_identity()
    binding = {"phase": "full"}
    digest = runner.write_transfer(
        tmp_path, runner.selected_arrays(arrays, "lstm32", "full"),
        binding, "lstm32", 1, identity,
    )
    config = runner.load_config()
    config["maximum_array_bytes"] = 10
    monkeypatch.setattr(runner, "load_config", lambda: config)
    loader = Mock()
    monkeypatch.setattr(np, "load", loader)
    with pytest.raises(ValueError):
        runner.read_transfer(tmp_path, digest, binding, "lstm32-f1")
    loader.assert_not_called()


@pytest.mark.parametrize(
    "kind",
    ["indices", "shape", "negative_target", "negative_stop", "extra_target", "bad_identity"],
)
def test_numeric_schema_rejects_malformed_payload_before_writing(tmp_path, kind):
    arrays, identity = base_arrays(), make_identity()
    selected = runner.selected_arrays(arrays, "lstm32", "full")
    if kind == "indices":
        selected["inner_indices"][0] = 999999
    elif kind == "shape":
        selected["eval_x"] = selected["eval_x"][:, :, :1]
    elif kind == "negative_target":
        selected["train_y"][0] = -1
    elif kind == "negative_stop":
        selected["stop_y"][0] = -1
    elif kind == "extra_target":
        selected["eval_y"] = np.ones(4, np.float32)
    else:
        identity["channels"] = ["cycle"]
    with pytest.raises(ValueError):
        runner.write_transfer(tmp_path, selected, {"phase": "full"}, "lstm32", 1, identity)
    assert list(tmp_path.iterdir()) == []


def fake_tf(*, val_losses=None, inner_losses=None, refit_losses=None, predictions=None):
    val_losses = [1.0, 0.5] if val_losses is None else list(val_losses)
    inner_losses = [1.2, 0.7] if inner_losses is None else list(inner_losses)
    refit_losses = [0.8, 0.4] if refit_losses is None else list(refit_losses)
    state = {
        "models": [], "layers": [], "normalizers": [], "callbacks": [],
        "clear_sessions": 0, "seeds": [],
    }

    class FakeLayer:
        def __init__(self, kind, *args, **kwargs):
            self.kind, self.args, self.kwargs = kind, args, kwargs
            self.adapted = None
            state["layers"].append(self)
            if kind == "Normalization":
                state["normalizers"].append(self)

        def adapt(self, value):
            self.adapted = np.array(value, copy=True)

    class FakeSequential:
        def __init__(self, layers):
            self.layers = list(layers)
            self.optimizer = None
            self.loss = None
            self.fit_calls = []
            self.predict_calls = []
            state["models"].append(self)

        def compile(self, *, optimizer, loss):
            self.optimizer, self.loss = optimizer, loss

        def fit(self, x, y, **kwargs):
            self.fit_calls.append({"x": np.array(x, copy=True), "y": np.array(y, copy=True), "kwargs": dict(kwargs)})
            epochs = kwargs["epochs"]
            if "validation_data" in kwargs:
                history = {"val_loss": list(val_losses), "loss": list(inner_losses)}
            else:
                history = {"loss": list(refit_losses)}
            return SimpleNamespace(history=history)

        def predict(self, x, **kwargs):
            self.predict_calls.append((np.array(x, copy=True), dict(kwargs)))
            if callable(predictions):
                return predictions(x)
            if predictions is not None:
                return np.asarray(predictions)
            return np.arange(len(x), dtype=np.float32)

    layers = SimpleNamespace(
        Normalization=lambda *a, **k: FakeLayer("Normalization", *a, **k),
        LSTM=lambda *a, **k: FakeLayer("LSTM", *a, **k),
        GRU=lambda *a, **k: FakeLayer("GRU", *a, **k),
        Dense=lambda *a, **k: FakeLayer("Dense", *a, **k),
    )
    make_input = lambda *a, **k: FakeLayer("Input", *a, **k)

    def early_stopping(**kwargs):
        callback = SimpleNamespace(kwargs=kwargs)
        state["callbacks"].append(callback)
        return callback

    def set_seed(seed):
        state["seeds"].append(seed)

    def clear_session():
        state["clear_sessions"] += 1

    tf = SimpleNamespace(
        keras=SimpleNamespace(
            backend=SimpleNamespace(clear_session=clear_session),
            utils=SimpleNamespace(set_random_seed=set_seed),
            layers=layers,
            Input=make_input,
            Sequential=FakeSequential,
            optimizers=SimpleNamespace(Adam=lambda **k: SimpleNamespace(**k)),
            callbacks=SimpleNamespace(EarlyStopping=early_stopping),
        )
    )
    return tf, state


@pytest.mark.parametrize("kind,expected_layer", [("lstm32", "LSTM"), ("gru32", "GRU")])
def test_train_neural_pilot_architecture_early_stopping_and_pilot_no_refit(
    kind, expected_layer, monkeypatch,
):
    arrays = base_arrays(n=70, m=4, inner_rows=50, stop_rows=14)
    # Pilot must not read outer evaluation rows; poisoning them proves exclusion.
    arrays["eval_x"][:] = np.nan
    arrays["rf_x"][:] = np.nan
    tf, state = fake_tf(
        val_losses=[1.0, 0.5, 0.55, 0.45, 0.6],
        inner_losses=[1.2, 0.7, 0.72, 0.65, 0.8],
    )
    gates = []

    def preflight(config):
        gates.append(config["protocol"])
        return {"execution_ready": True, "synthetic_gate": len(gates)}

    monkeypatch.setattr(runner.legacy, "preflight", preflight)
    result, predictions = runner.train_neural(
        arrays, kind, "pilot", execute_authorized=True, tf_module=tf,
    )

    assert predictions is None
    assert gates == ["fd003-dl-v1"]
    assert result["epochs_ran"] == 5 and result["best_epoch"] == 2
    assert result["refit_performed"] is False and result["refit_epochs"] == 0
    assert result["inner_fit_seconds"] >= 0
    assert result["inner_preflight"] == {"execution_ready": True, "synthetic_gate": 1}
    inner_x = arrays["train_x"][arrays["inner_indices"]]
    inner_y = arrays["train_y"][arrays["inner_indices"]]
    expected_hash = hashlib.sha256(inner_x.tobytes()).hexdigest()
    assert result["inner_normalization_sha256"] == expected_hash
    assert "refit_preflight" not in result and "refit_normalization_sha256" not in result
    assert state["seeds"] == [42] and state["clear_sessions"] == 1
    assert len(state["models"]) == 1 and len(state["normalizers"]) == 1
    model = state["models"][0]
    assert [layer.kind for layer in model.layers] == [
        "Input", "Normalization", expected_layer, "Dense", "Dense",
    ]
    recurrent = model.layers[2]
    assert recurrent.args == (32,) and recurrent.kwargs == {
        "dropout": 0.0, "recurrent_dropout": 0.0,
    }
    hidden, output = model.layers[3], model.layers[4]
    assert hidden.args == (16,) and hidden.kwargs == {"activation": "relu"}
    assert output.args == (1,) and output.kwargs == {}
    assert model.layers[0].kwargs == {"shape": (30, len(CHANNELS))}
    assert model.optimizer.learning_rate == 0.001 and model.loss == "mae"
    # Normalization sees only fit-fold training windows, never validation/eval.
    np.testing.assert_array_equal(
        state["normalizers"][0].adapted,
        inner_x.reshape(-1, len(CHANNELS)),
    )
    assert len(model.fit_calls) == 1
    fit = model.fit_calls[0]
    np.testing.assert_array_equal(fit["x"], inner_x)
    np.testing.assert_array_equal(fit["y"], inner_y)
    assert fit["kwargs"]["validation_data"][0] is arrays["stop_x"]
    assert fit["kwargs"]["validation_data"][1] is arrays["stop_y"]
    assert fit["kwargs"]["epochs"] == 5 and fit["kwargs"]["batch_size"] == 256
    assert fit["kwargs"]["shuffle"] is True and fit["kwargs"]["verbose"] == 0
    callback = state["callbacks"][0]
    assert callback.kwargs == {
        "monitor": "val_loss", "mode": "min", "patience": 3,
        "min_delta": 0.1, "restore_best_weights": True,
    }
    assert len(fit["kwargs"]["callbacks"]) == 1
    assert fit["kwargs"]["callbacks"][0] is callback
    assert model.predict_calls == []


def test_train_neural_full_inner_validation_then_fresh_refit_on_all_training_windows(monkeypatch):
    arrays = base_arrays(n=70, m=4, inner_rows=50, stop_rows=14)
    tf, state = fake_tf(
        val_losses=[1.0, 0.5, 0.55, 0.45],
        inner_losses=[1.1, 0.7, 0.75, 0.6],
        refit_losses=[0.9, 0.3],
        predictions=np.array([-2.0, 0.0, 5.0, 10.0], dtype=np.float32),
    )
    gates = []

    def preflight(config):
        gates.append("gate")
        return {"execution_ready": True, "gate": len(gates)}

    monkeypatch.setattr(runner.legacy, "preflight", preflight)
    result, predictions = runner.train_neural(
        arrays, "gru32", "full", execute_authorized=True, tf_module=tf,
    )

    inner_x = arrays["train_x"][arrays["inner_indices"]]
    inner_y = arrays["train_y"][arrays["inner_indices"]]
    assert gates == ["gate", "gate"]
    assert result["epochs_ran"] == 4 and result["best_epoch"] == 2
    assert result["refit_performed"] is True and result["refit_epochs"] == 2
    assert result["inner_preflight"] == {"execution_ready": True, "gate": 1}
    assert result["refit_preflight"] == {"execution_ready": True, "gate": 2}
    assert result["inner_normalization_sha256"] == hashlib.sha256(inner_x.tobytes()).hexdigest()
    assert result["refit_normalization_sha256"] == hashlib.sha256(arrays["train_x"].tobytes()).hexdigest()
    assert state["seeds"] == [42, 42] and state["clear_sessions"] == 2
    assert len(state["models"]) == 2 and len(state["normalizers"]) == 2
    inner_model, final_model = state["models"]
    np.testing.assert_array_equal(
        state["normalizers"][0].adapted,
        inner_x.reshape(-1, len(CHANNELS)),
    )
    np.testing.assert_array_equal(
        state["normalizers"][1].adapted,
        arrays["train_x"].reshape(-1, len(CHANNELS)),
    )
    # Inner model trains on inner engines and stops on disjoint stopping endpoints.
    inner_fit = inner_model.fit_calls[0]["kwargs"]
    np.testing.assert_array_equal(inner_model.fit_calls[0]["x"], inner_x)
    assert inner_fit["epochs"] == 20 and "validation_data" in inner_fit
    assert inner_model.predict_calls == []
    # Fresh refit model trains on all outer-training rows for the selected epoch count.
    assert len(final_model.fit_calls) == 1
    refit = final_model.fit_calls[0]
    np.testing.assert_array_equal(refit["x"], arrays["train_x"])
    np.testing.assert_array_equal(refit["y"], arrays["train_y"])
    assert refit["kwargs"]["epochs"] == 2 and refit["kwargs"]["batch_size"] == 256
    assert refit["kwargs"]["shuffle"] is True and "validation_data" not in refit["kwargs"]
    assert "callbacks" not in refit["kwargs"]
    assert len(final_model.predict_calls) == 1
    eval_x, predict_kwargs = final_model.predict_calls[0]
    np.testing.assert_array_equal(eval_x, arrays["eval_x"])
    assert predict_kwargs == {"batch_size": 256, "verbose": 0}
    np.testing.assert_array_equal(predictions, np.array([-2.0, 0.0, 5.0, 10.0], np.float32))


def test_train_neural_min_delta_ignores_small_validation_improvement(monkeypatch):
    arrays = base_arrays(n=70, m=4, inner_rows=50, stop_rows=14)
    tf, state = fake_tf(
        val_losses=[1.0, 0.95, 1.2],
        inner_losses=[1.3, 1.1, 1.0],
        refit_losses=[0.5],
        predictions=np.zeros(4, np.float32),
    )
    monkeypatch.setattr(
        runner.legacy, "preflight",
        lambda config: {"execution_ready": True},
    )
    result, _ = runner.train_neural(
        arrays, "lstm32", "full", execute_authorized=True, tf_module=tf,
    )
    assert result["epochs_ran"] == 3 and result["best_epoch"] == 1
    assert result["refit_epochs"] == 1
    assert state["models"][1].fit_calls[0]["kwargs"]["epochs"] == 1


def test_train_neural_default_tf_module_uses_injected_runtime_without_real_import(monkeypatch):
    arrays = base_arrays(n=70, m=4, inner_rows=50, stop_rows=14)
    tf, state = fake_tf(val_losses=[1.0, 0.5], inner_losses=[1.1, 0.6])
    monkeypatch.setitem(sys.modules, "tensorflow", tf)
    monkeypatch.setattr(
        runner.legacy, "preflight",
        lambda config: {"execution_ready": True},
    )
    result, predictions = runner.train_neural(
        arrays, "lstm32", "pilot", execute_authorized=True,
    )
    assert predictions is None and result["epochs_ran"] == 2
    assert len(state["models"]) == 1


@pytest.mark.parametrize(
    "responses",
    [[False], [True, False]],
)
def test_train_neural_fresh_inner_and_refit_resource_gates_block_before_fit(
    responses, monkeypatch,
):
    arrays = base_arrays(n=70, m=4, inner_rows=50, stop_rows=14)
    tf, state = fake_tf()
    calls = []

    def preflight(config):
        ready = responses[len(calls)]
        calls.append(ready)
        return {"execution_ready": ready, "stop_reasons": [] if ready else ["low_available_ram"]}

    monkeypatch.setattr(runner.legacy, "preflight", preflight)
    phase = "pilot" if len(responses) == 1 else "full"
    with pytest.raises(RuntimeError, match="Fresh training resource gate blocked"):
        runner.train_neural(arrays, "lstm32", phase, execute_authorized=True, tf_module=tf)
    assert calls == responses
    if phase == "pilot":
        assert state["models"] == []
    else:
        # Inner model may have fit, but no final refit model/prediction ran.
        assert len(state["models"]) == 1 and state["models"][0].predict_calls == []


@pytest.mark.parametrize(
    "failure",
    [
        "missing_val", "nonfinite_val", "too_many_epochs", "missing_loss",
        "inner_nonfinite", "refit_short", "refit_nonfinite", "prediction_shape",
        "prediction_nonfinite",
    ],
)
def test_train_neural_rejects_incomplete_nonfinite_history_or_predictions(failure, monkeypatch):
    arrays = base_arrays(n=70, m=4, inner_rows=50, stop_rows=14)
    kwargs = {}
    if failure == "missing_val":
        kwargs["val_losses"] = []
    elif failure == "nonfinite_val":
        kwargs["val_losses"] = [1.0, float("nan")]
    elif failure == "too_many_epochs":
        kwargs["val_losses"] = [1.0, 0.8, 0.6, 0.5, 0.4, 0.3]
        kwargs["inner_losses"] = [1.0, 0.8, 0.6, 0.5, 0.4, 0.3]
    elif failure == "missing_loss":
        kwargs["inner_losses"] = [1.0]
    elif failure == "inner_nonfinite":
        kwargs["inner_losses"] = [1.0, float("inf")]
    elif failure == "refit_short":
        kwargs["val_losses"] = [1.0, 0.5, 0.4]
        kwargs["inner_losses"] = [1.1, 0.7, 0.6]
        kwargs["refit_losses"] = [0.5]
    elif failure == "refit_nonfinite":
        kwargs["val_losses"] = [1.0, 0.5, 0.4]
        kwargs["inner_losses"] = [1.1, 0.7, 0.6]
        kwargs["refit_losses"] = [0.5, float("nan")]
    elif failure == "prediction_shape":
        kwargs["predictions"] = np.zeros(3, np.float32)
    elif failure == "prediction_nonfinite":
        kwargs["predictions"] = np.array([0, 1, 2, np.nan], np.float32)
    tf, _ = fake_tf(**kwargs)
    monkeypatch.setattr(
        runner.legacy, "preflight",
        lambda config: {"execution_ready": True},
    )
    phase = "full" if failure.startswith(("refit", "prediction")) else "pilot"
    with pytest.raises(ValueError):
        runner.train_neural(arrays, "lstm32", phase, execute_authorized=True, tf_module=tf)

def setup_phase(monkeypatch, tmp_path, phase="pilot", case="lstm32", fold=1, *,
                base=None, identity=None, arrays=None, reserve=True, write_spec=True,
                attempt_id=None):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "static_integrity", lambda binding, **kwargs: None)
    attempt_reference = None
    if attempt_id is not None:
        if attempt_id != "attempt-2" or phase != "pilot":
            raise ValueError("Synthetic Attempt 2 setup is pilot-only")
        attempt_reference = runner.verify_attempt_1_reference()
    pilot_reference = {
        "finalized_sha256": "f" * 64, "budget_sha256": "b" * 64,
        "summary_sha256": "s" * 64, "claim_sha256": "c" * 64,
        "case_sha256": {},
    }
    monkeypatch.setattr(
        runner, "finalized_pilot",
        lambda base, **kwargs: {**pilot_reference, "reports": []},
    )
    monkeypatch.setattr(runner, "capacity_projection", lambda reports: {"synthetic": True})

    def synthetic_phase_binding(b, p, reviewed=None, attempt_id=None):
        result = {
            **b, "phase": p,
            **({"pilot_reference": pilot_reference} if p in ("full", "full-continue") else {}),
        }
        if attempt_id is not None:
            if attempt_id != "attempt-2" or p != "pilot" or attempt_reference is None:
                raise ValueError("Unsupported synthetic Attempt 2 binding")
            result.update(
                attempt_id=attempt_id, attempt_1_reference=attempt_reference,
            )
        return result

    monkeypatch.setattr(runner, "phase_binding", synthetic_phase_binding)
    base = copy.deepcopy({"synthetic": True} if base is None else base)
    for profile in ("main", "tensorflow"):
        base.setdefault(profile + "_runtime", dict(runner.load_config()[profile + "_runtime"]))
    binding = (
        synthetic_phase_binding(base, phase)
        if attempt_id is None else
        synthetic_phase_binding(base, phase, attempt_id=attempt_id)
    )
    out_paths = runner.paths(phase, attempt_id) if attempt_id is not None else runner.paths(phase)
    arrays = base_arrays() if arrays is None else arrays
    identity = make_identity() if identity is None else identity
    key = runner.case_key(case, fold)
    caps = {runner.case_key(c, f): cap for c, f, cap in runner.matrix(phase)}
    scratch = None
    digest = None
    with legacy.ExecutionLock(out_paths[2]) as shared:
        out, bound = runner.create_phase(binding, shared)
        if reserve:
            with runner.DLBudget(out, bound, execution_lock=shared, require_existing=True) as budget:
                budget.begin(key, caps[key])
                scratch = out / "scratch-synthetic"
                scratch.mkdir()
                digest = runner.write_transfer(
                    scratch, runner.selected_arrays(arrays, case, phase),
                    bound, case, fold, identity,
                )
                budget.data["cases"][key]["transfer_sha256"] = digest
                budget.checkpoint()
                if write_spec:
                    spec = {
                        "base_binding": base, "phase": phase, "key": key,
                        "transfer_sha256": digest, "reviewed_pilot": None,
                    }
                    if attempt_id is not None:
                        spec["attempt_id"] = attempt_id
                    legacy.atomic_json(scratch / "spec.json", spec)
    return SimpleNamespace(
        base=base, binding=binding, bound=bound, out=out, key=key, case=case,
        fold=fold, phase=phase, identity=identity, arrays=arrays, scratch=scratch,
        digest=digest, attempt_id=attempt_id, attempt_1_reference=attempt_reference,
    )


def neural_worker_failure_modes():
    return [
        "runtime", "receipt", "gpu_environment", "gpu_build", "gpu_visible",
        "affinity", "threadpool", "interpreter_receipt", "spec_missing",
    ]


@pytest.mark.parametrize("failure", neural_worker_failure_modes())
def test_worker_neural_validates_receipt_runtime_cpu_gpu_affinity_threadpool(
    failure, tmp_path, monkeypatch,
):
    import threadpoolctl
    from reliabilityml import evaluation_supervisor as supervisor

    base = {
        "tensorflow_interpreter_sha256": (
            "0" * 64 if failure == "interpreter_receipt"
            else legacy.byte_hash(sys.executable)
        )
    }
    state = setup_phase(monkeypatch, tmp_path, phase="pilot", case="lstm32", base=base)
    monkeypatch.chdir(state.scratch)
    config = runner.load_config()
    monkeypatch.setattr(
        runner, "runtime",
        lambda profile: (
            {"wrong": "runtime"} if failure == "runtime"
            else dict(config[profile + "_runtime"])
        ),
    )
    if failure == "receipt":
        spec = json.loads((state.scratch / "spec.json").read_text())
        spec["transfer_sha256"] = "0" * 64
        legacy.atomic_json(state.scratch / "spec.json", spec)
    if failure == "spec_missing":
        (state.scratch / "spec.json").unlink()
    monkeypatch.setattr(supervisor, "process_affinity", lambda: 0b11111 if failure == "affinity" else 0b1111)
    monkeypatch.setattr(
        threadpoolctl, "threadpool_info",
        lambda: [{"internal_api": "synthetic", "num_threads": 8 if failure == "threadpool" else 4}],
    )
    monkeypatch.setenv(
        "CUDA_VISIBLE_DEVICES",
        "0" if failure == "gpu_environment" else "-1",
    )
    calls = {
        "gpu_visible": [] if failure == "gpu_visible" else [],
        "size": 0,
    }
    set_visible = Mock()
    set_intra = Mock()
    set_inter = Mock()
    determinism = Mock()
    tf = SimpleNamespace(
        sysconfig=SimpleNamespace(
            get_build_info=lambda: {"is_cuda_build": failure == "gpu_build"},
        ),
        config=SimpleNamespace(
            set_visible_devices=set_visible,
            threading=SimpleNamespace(
                set_intra_op_parallelism_threads=set_intra,
                set_inter_op_parallelism_threads=set_inter,
            ),
            experimental=SimpleNamespace(enable_op_determinism=determinism),
            get_visible_devices=lambda kind: ["GPU:0"] if failure == "gpu_visible" else [],
        ),
    )
    monkeypatch.setitem(sys.modules, "tensorflow", tf)
    training_result = {
        "epochs_ran": 5, "best_epoch": 2, "inner_fit_seconds": 0.5,
        "refit_performed": False, "refit_epochs": 0,
        "inner_preflight": {"execution_ready": True},
        "inner_normalization_sha256": "a" * 64,
    }
    train = Mock(return_value=(training_result, None))
    monkeypatch.setattr(runner, "train_neural", train)

    if failure == "spec_missing":
        with pytest.raises(FileNotFoundError):
            runner.worker(state.scratch, execute_authorized=True)
        train.assert_not_called()
        assert_worker_error_file(state.scratch, "worker_startup")
        return
    with pytest.raises((ValueError, RuntimeError)):
        runner.worker(state.scratch, execute_authorized=True)
    expected_stages = {
        "runtime": "runtime_validation",
        "receipt": "transfer_validation",
        "gpu_environment": "tensorflow_import",
        "gpu_build": "tensorflow_import",
        "gpu_visible": "tensorflow_import",
        "affinity": "cpu_affinity",
        "threadpool": "result_validation",
        "interpreter_receipt": "runtime_validation",
    }
    assert_worker_error_file(state.scratch, expected_stages[failure])
    if failure == "threadpool":
        # The fit itself is mocked, then the worker rejects an oversized pool.
        train.assert_called_once()
    else:
        train.assert_not_called()
    assert not (state.scratch / "predictions.npy").exists()
    if failure not in ("runtime", "receipt", "interpreter_receipt", "spec_missing"):
        assert set_visible.call_count <= 1


@pytest.mark.parametrize("phase,case,expected_predictions", [
    ("pilot", "lstm32", False),
    ("full", "gru32", True),
])
def test_worker_neural_success_checks_cpu_only_isolation_and_private_scratch(
    tmp_path, monkeypatch, phase, case, expected_predictions,
):
    import threadpoolctl
    from reliabilityml import evaluation_supervisor as supervisor

    base = {"tensorflow_interpreter_sha256": legacy.byte_hash(sys.executable)}
    state = setup_phase(monkeypatch, tmp_path, phase=phase, case=case, base=base)
    monkeypatch.chdir(state.scratch)
    config = runner.load_config()
    seen_runtime = []
    monkeypatch.setattr(
        runner, "runtime",
        lambda profile: seen_runtime.append(profile) or dict(config[profile + "_runtime"]),
    )
    monkeypatch.setattr(supervisor, "process_affinity", lambda: 0b1111)
    monkeypatch.setattr(
        threadpoolctl, "threadpool_info",
        lambda: [{"internal_api": "synthetic", "num_threads": 4}],
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    set_visible, set_intra, set_inter, determinism = Mock(), Mock(), Mock(), Mock()
    build = Mock(return_value={"is_cuda_build": False})
    tf = SimpleNamespace(
        sysconfig=SimpleNamespace(get_build_info=build),
        config=SimpleNamespace(
            set_visible_devices=set_visible,
            threading=SimpleNamespace(
                set_intra_op_parallelism_threads=set_intra,
                set_inter_op_parallelism_threads=set_inter,
            ),
            experimental=SimpleNamespace(enable_op_determinism=determinism),
            get_visible_devices=Mock(return_value=[]),
        ),
    )
    monkeypatch.setitem(sys.modules, "tensorflow", tf)
    predictions = np.array([-1.0, 2.0, 3.0, 4.0], np.float32)
    training_result = {
        "epochs_ran": 5, "best_epoch": 2, "inner_fit_seconds": 0.5,
        "refit_performed": phase == "full", "refit_epochs": 2 if phase == "full" else 0,
        "inner_preflight": {"execution_ready": True},
        "inner_normalization_sha256": "a" * 64,
    }
    captured = {}

    def fake_train(arrays, kind, worker_phase, *, execute_authorized, tf_module):
        captured.update(
            arrays=arrays, kind=kind, phase=worker_phase,
            execute_authorized=execute_authorized, tf_module=tf_module,
        )
        return training_result, (predictions if worker_phase == "full" else None)

    monkeypatch.setattr(runner, "train_neural", fake_train)
    result = runner.worker(state.scratch, execute_authorized=True)

    assert seen_runtime == ["tensorflow", "tensorflow"]
    assert captured["kind"] == case and captured["phase"] == phase
    assert captured["execute_authorized"] is True and captured["tf_module"] is tf
    assert set(captured["arrays"]) == (
        {"train_x", "train_y", "inner_indices", "stop_x", "stop_y"}
        if phase == "pilot" else
        {"train_x", "train_y", "inner_indices", "stop_x", "stop_y", "eval_x"}
    )
    assert not {"eval_y", "targets", "rul"} & set(captured["arrays"])
    build.assert_called_once()
    set_visible.assert_called_once_with([], "GPU")
    set_intra.assert_called_once_with(4)
    set_inter.assert_called_once_with(1)
    determinism.assert_called_once()
    tf.config.get_visible_devices.assert_called_once_with("GPU")
    assert result["status"] == "PASS" and result["case"] == case and result["fold"] == 1
    assert result["training"] == training_result
    assert result["threadpools"] == [{"internal_api": "synthetic", "num_threads": 4}]
    assert result["runtime"] == config["tensorflow_runtime"]
    assert result["worker_seconds"] >= 0
    assert json.loads((state.scratch / "worker.json").read_text()) == result
    if expected_predictions:
        assert result["predictions_sha256"] == legacy.byte_hash(state.scratch / "predictions.npy")
        np.testing.assert_array_equal(
            np.load(state.scratch / "predictions.npy", allow_pickle=False),
            predictions,
        )
    else:
        assert "predictions_sha256" not in result
        assert not (state.scratch / "predictions.npy").exists()


@pytest.mark.parametrize("failure", ["spec_large", "cwd_outside", "expired", "no_reservation"])
def test_worker_rejects_unsafe_scratch_spec_state_or_location(
    failure, tmp_path, monkeypatch,
):
    from reliabilityml import evaluation_supervisor as supervisor
    import threadpoolctl

    base = {"tensorflow_interpreter_sha256": legacy.byte_hash(sys.executable)}
    state = setup_phase(monkeypatch, tmp_path, phase="pilot", case="lstm32", base=base)
    monkeypatch.setattr(
        runner, "runtime",
        lambda profile: dict(runner.load_config()[profile + "_runtime"]),
    )
    monkeypatch.setattr(supervisor, "process_affinity", lambda: 0b1111)
    monkeypatch.setattr(threadpoolctl, "threadpool_info", lambda: [])
    train = Mock()
    monkeypatch.setattr(runner, "train_neural", train)
    if failure == "spec_large":
        (state.scratch / "spec.json").write_bytes(b" " * 70000)
        monkeypatch.chdir(state.scratch)
        with pytest.raises(ValueError, match="Unsafe worker specification"):
            runner.worker(state.scratch, execute_authorized=True)
    elif failure == "cwd_outside":
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match="Worker outside its claimed private directory"):
            runner.worker(state.scratch, execute_authorized=True)
    elif failure == "expired":
        # Rewrite claim/budget start into the past without touching repo state.
        monkeypatch.chdir(state.scratch)
        claim_path = runner.paths("pilot")[1]
        claim = json.loads(claim_path.read_text())
        claim["started"] = time_now = 1.0
        claim_path.write_text(json.dumps(claim))
        with pytest.raises((RuntimeError, ValueError)):
            runner.worker(state.scratch, execute_authorized=True)
    else:
        monkeypatch.chdir(state.scratch)
        # Cancel the active reservation in a copied ledger hash chain to prove
        # the worker requires an explicit RUNNING reservation receipt.
        monkeypatch.setattr(
            runner, "phase_binding",
            lambda b, p, reviewed=None: {**b, "phase": p},
        )
        data = json.loads((state.out / "budget.json").read_text())
        data["cases"][state.key]["status"] = "PASS"
        data["cases"][state.key]["result_sha256"] = "a" * 64
        legacy.atomic_json(state.out / "budget.json", data)
        # Re-hash is impossible without matching claim? The ledger mutation is
        # detected before any training occurs.
        with pytest.raises((RuntimeError, ValueError)):
            runner.worker(state.scratch, execute_authorized=True)
    train.assert_not_called()

@pytest.mark.parametrize("phase", ["pilot", "full"])
def test_worker_rf_matched_hyperparameters_pilot_no_predict_full_predictions(
    phase, tmp_path, monkeypatch,
):
    import threadpoolctl
    from sklearn import ensemble as sklearn_ensemble
    from reliabilityml import evaluation_supervisor as supervisor

    base = {"main_interpreter_sha256": legacy.byte_hash(sys.executable)}
    state = setup_phase(
        monkeypatch, tmp_path, phase=phase, case="rf-matched", base=base,
        arrays=base_arrays(n=70, m=4, inner_rows=50, stop_rows=14),
        identity=make_identity(),
    )
    monkeypatch.chdir(state.scratch)
    config = runner.load_config()
    seen_runtime = []
    monkeypatch.setattr(
        runner, "runtime",
        lambda profile: seen_runtime.append(profile) or dict(config[profile + "_runtime"]),
    )
    monkeypatch.setattr(supervisor, "process_affinity", lambda: 0b1111)
    monkeypatch.setattr(
        threadpoolctl, "threadpool_info",
        lambda: [{"internal_api": "openblas", "num_threads": 4}],
    )
    frozen_check = Mock(return_value=None)
    monkeypatch.setattr(legacy, "_frozen", frozen_check)
    gate_calls = []

    def preflight(c):
        gate_calls.append(c["protocol"])
        return {"execution_ready": True, "synthetic_gate": "rf"}

    monkeypatch.setattr(legacy, "preflight", preflight)
    instances = []
    predictions = np.array([-1.0, 0.5, 2.0, 3.5], dtype=np.float32)

    class FakeRF:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.fit_args = None
            self.predict_args = None
            self.predict_calls = 0
            instances.append(self)

        def fit(self, X, y):
            self.fit_args = (np.array(X, copy=True), np.array(y, copy=True))
            return self

        def predict(self, X):
            self.predict_calls += 1
            self.predict_args = np.array(X, copy=True)
            return predictions.copy()

    monkeypatch.setattr(sklearn_ensemble, "RandomForestRegressor", FakeRF)
    result = runner.worker(state.scratch, execute_authorized=True)

    assert seen_runtime == ["main", "main"]
    assert gate_calls == ["fd003-dl-v1"]
    frozen_check.assert_called_once()
    assert len(instances) == 1
    model = instances[0]
    assert model.kwargs == config["rf"]
    assert model.kwargs == {
        "n_estimators": 120, "max_depth": 12, "min_samples_leaf": 3,
        "max_features": 1.0, "n_jobs": 4, "random_state": 42,
    }
    fit_x, fit_y = model.fit_args
    np.testing.assert_array_equal(fit_x, state.arrays["rf_x"])
    np.testing.assert_array_equal(fit_y, state.arrays["train_y"])
    assert fit_x.shape == (70, 57) and fit_x.dtype == np.float32
    training = result["training"]
    assert training["matched_training_rows"] == 70
    assert training["fit_preflight"] == {"execution_ready": True, "synthetic_gate": "rf"}
    assert training["fit_seconds"] >= 0
    assert result["status"] == "PASS" and result["case"] == "rf-matched"
    assert result["fold"] == 1 and result["runtime"] == config["main_runtime"]
    assert result["threadpools"] == [{"internal_api": "openblas", "num_threads": 4}]
    assert result["worker_seconds"] >= 0
    assert json.loads((state.scratch / "worker.json").read_text()) == result
    if phase == "full":
        assert model.predict_calls == 1
        np.testing.assert_array_equal(model.predict_args, state.arrays["rf_eval_x"])
        assert result["predictions_sha256"] == legacy.byte_hash(state.scratch / "predictions.npy")
        np.testing.assert_array_equal(
            np.load(state.scratch / "predictions.npy", allow_pickle=False),
            predictions,
        )
    else:
        assert model.predict_calls == 0
        assert "predictions_sha256" not in result
        assert not (state.scratch / "predictions.npy").exists()


@pytest.mark.parametrize("case,fold", runner.FULL_CONTINUE_CASES)
def test_continuation_worker_real_neural_and_rf_paths(case, fold, tmp_path, monkeypatch):
    import threadpoolctl
    from sklearn import ensemble

    profile = "main" if case == "rf-matched" else "tensorflow"
    state = setup_phase(
        monkeypatch, tmp_path, phase="full-continue", case=case, fold=fold,
        base={profile + "_interpreter_sha256": legacy.byte_hash(sys.executable)},
        identity=make_identity(fold=fold),
    )
    monkeypatch.chdir(state.scratch)
    config = runner.load_config()
    monkeypatch.setattr(runner, "runtime", lambda p: dict(config[p + "_runtime"]))
    monkeypatch.setattr(supervisor, "process_affinity", lambda: 0b1111)
    monkeypatch.setattr(threadpoolctl, "threadpool_info", lambda: [{"num_threads": 4}])
    monkeypatch.setattr(legacy, "_frozen", lambda: None)
    gate = Mock(return_value={"execution_ready": True, "stop_reasons": []})
    monkeypatch.setattr(legacy, "preflight", gate)
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda path: SimpleNamespace(free=10 * 1024**3))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    forbidden = Mock(side_effect=AssertionError("No subprocess, probe or real model allowed"))
    monkeypatch.setattr(supervisor, "supervise", forbidden)
    monkeypatch.setattr(runner, "startup_probe", forbidden)

    tf, neural = fake_tf()
    tf.sysconfig = SimpleNamespace(get_build_info=Mock(return_value={"is_cuda_build": False}))
    tf.config = SimpleNamespace(
        set_visible_devices=Mock(), get_visible_devices=Mock(return_value=[]),
        threading=SimpleNamespace(
            set_intra_op_parallelism_threads=Mock(), set_inter_op_parallelism_threads=Mock(),
        ),
        experimental=SimpleNamespace(enable_op_determinism=Mock()),
    )
    monkeypatch.setitem(sys.modules, "tensorflow", tf)
    rf_calls = []

    class FakeRF:
        def __init__(self, **kwargs):
            assert kwargs == config["rf"]

        def fit(self, x, y):
            rf_calls.append((x.copy(), y.copy()))
            return self

        def predict(self, x):
            return np.arange(len(x), dtype=np.float32)

    monkeypatch.setattr(ensemble, "RandomForestRegressor", FakeRF)
    # Real worker, transfer checks and train_neural; only model backends are fake.
    result = runner.worker(state.scratch, execute_authorized=True)
    assert (result["status"], result["case"], result["fold"]) == ("PASS", case, fold)
    assert result["predictions_sha256"] == legacy.byte_hash(state.scratch / "predictions.npy")
    np.testing.assert_array_equal(
        np.load(state.scratch / "predictions.npy", allow_pickle=False), np.arange(4, dtype=np.float32),
    )
    if case == "rf-matched":
        assert len(rf_calls) == 1 and not neural["models"]
        np.testing.assert_array_equal(rf_calls[0][0], state.arrays["rf_x"])
        assert gate.call_count == 1
    else:
        assert not rf_calls and len(neural["models"]) == 2
        assert result["training"]["refit_performed"] is True
        assert result["training"]["refit_epochs"] == result["training"]["best_epoch"] == 2
        assert neural["models"][0].fit_calls[0]["kwargs"]["epochs"] == config["maximum_epochs"]
        np.testing.assert_array_equal(neural["models"][1].fit_calls[0]["x"], state.arrays["train_x"])
        assert gate.call_count == 2
        tf.config.set_visible_devices.assert_called_once_with([], "GPU")
    forbidden.assert_not_called()


@pytest.mark.parametrize("case,fold", [
    ("lstm32", None), ("gru32", None), ("lstm32", 1), ("gru32", 1),
    ("lstm32", 2), ("gru32", 4), ("gru32", 2.0),
])
def test_continuation_neural_guard_rejects_unauthorized_fold(case, fold, monkeypatch):
    forbidden = Mock(side_effect=AssertionError("Rejected case must not reach a model"))
    monkeypatch.setattr(runner, "make_model", forbidden)
    with pytest.raises(ValueError, match="Unapproved continuation case/fold"):
        runner.train_neural(
            {}, case, "full-continue", execute_authorized=True, tf_module=object(), fold=fold,
        )
    forbidden.assert_not_called()


@pytest.mark.parametrize(
    "failure",
    [
        "runtime", "interpreter_receipt", "affinity", "preflight_blocked",
        "prediction_shape", "prediction_nonfinite", "threadpool",
    ],
)
def test_worker_rf_failures_block_before_or_during_mocked_fit(
    failure, tmp_path, monkeypatch,
):
    import threadpoolctl
    from sklearn import ensemble as sklearn_ensemble
    from reliabilityml import evaluation_supervisor as supervisor

    base = {
        "main_interpreter_sha256": (
            "0" * 64 if failure == "interpreter_receipt"
            else legacy.byte_hash(sys.executable)
        )
    }
    phase = "pilot" if failure == "preflight_blocked" else "full"
    state = setup_phase(monkeypatch, tmp_path, phase=phase, case="rf-matched", base=base)
    monkeypatch.chdir(state.scratch)
    config = runner.load_config()
    monkeypatch.setattr(
        runner, "runtime",
        lambda profile: (
            {"wrong": True} if failure == "runtime"
            else dict(config[profile + "_runtime"])
        ),
    )
    monkeypatch.setattr(
        supervisor, "process_affinity",
        lambda: 0b11111 if failure == "affinity" else 0b1111,
    )
    monkeypatch.setattr(
        threadpoolctl, "threadpool_info",
        lambda: [{"internal_api": "openblas", "num_threads": 8 if failure == "threadpool" else 4}],
    )
    monkeypatch.setattr(legacy, "_frozen", lambda: None)
    monkeypatch.setattr(
        legacy, "preflight",
        lambda c: (
            {"execution_ready": False, "stop_reasons": ["low_available_ram"]}
            if failure == "preflight_blocked"
            else {"execution_ready": True}
        ),
    )
    instances = []

    class FakeRF:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.predict_calls = 0
            instances.append(self)

        def fit(self, X, y):
            return self

        def predict(self, X):
            self.predict_calls += 1
            if failure == "prediction_nonfinite":
                return np.array([0.0, 1.0, 2.0, np.nan], dtype=np.float32)
            if failure == "prediction_shape":
                return np.zeros(3, dtype=np.float32)
            return np.zeros(4, dtype=np.float32)

    monkeypatch.setattr(sklearn_ensemble, "RandomForestRegressor", FakeRF)
    with pytest.raises((ValueError, RuntimeError)):
        runner.worker(state.scratch, execute_authorized=True)
    expected_stages = {
        "runtime": "runtime_validation",
        "interpreter_receipt": "runtime_validation",
        "affinity": "cpu_affinity",
        "preflight_blocked": "resource_check",
        "prediction_shape": "training",
        "prediction_nonfinite": "training",
        "threadpool": "result_validation",
    }
    assert_worker_error_file(state.scratch, expected_stages[failure])
    if failure in ("runtime", "interpreter_receipt", "affinity", "preflight_blocked"):
        assert instances == []
    else:
        assert len(instances) == 1
        assert instances[0].predict_calls <= 1
    assert not (state.scratch / "worker.json").exists()
    assert not (state.scratch / "predictions.npy").exists()

def write_fake_worker_output(scratch, phase, case, fold, predictions=None, *,
                             result_overrides=None, skip_predictions=False):
    scratch = Path(scratch)
    result = {
        "status": "PASS", "case": case, "fold": fold,
        "training": {"inner_fit_seconds": 0.25, "epochs_ran": 5, "fit_seconds": 0.25},
        "threadpools": [{"internal_api": "synthetic", "num_threads": 4}],
        "runtime": {"synthetic": "runtime"},
        "worker_seconds": 0.4,
    }
    if predictions is not None:
        np.save(scratch / "predictions.npy", np.asarray(predictions, dtype=np.float32), allow_pickle=False)
        result["predictions_sha256"] = legacy.byte_hash(scratch / "predictions.npy")
    if result_overrides:
        result.update(result_overrides)
    if not skip_predictions or predictions is not None:
        legacy.atomic_json(scratch / "worker.json", result)
    else:
        legacy.atomic_json(scratch / "worker.json", result)
    return result


@pytest.mark.parametrize("case,phase", [
    ("lstm32", "pilot"), ("gru32", "full"), ("rf-matched", "full"),
])
def test_run_case_worker_writes_private_transfer_runs_supervisor_and_cleans_scratch(
    case, phase, tmp_path, monkeypatch,
):
    from reliabilityml import evaluation_supervisor as supervisor

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    arrays = base_arrays(n=70, m=4, inner_rows=50, stop_rows=14)
    identity = make_identity()
    base = {"base": True}
    binding = {"phase": phase, "synthetic": True}
    out = tmp_path / "phase-out"
    out.mkdir()
    clock = Clock()
    interpreter = tmp_path / "tf-python.exe"
    captured = {}

    def fake_supervise(command, *, cwd, environment, timeout, threads):
        scratch = Path(cwd)
        captured.update(
            command=command, cwd=scratch, env=dict(environment),
            timeout=timeout, threads=threads,
            files_at_spawn=sorted(path.name for path in scratch.iterdir()),
            manifest=json.loads((scratch / "transfer.json").read_text()),
            spec=json.loads((scratch / "spec.json").read_text()),
        )
        captured["arrays"] = {
            name: np.load(scratch / (name + ".npy"), allow_pickle=False)
            for name in captured["manifest"]["arrays"]
        }
        predictions = (
            np.array([-3.0, 0.0, 1.5, 4.0], dtype=np.float32)
            if phase == "full" else None
        )
        captured["worker_result"] = write_fake_worker_output(
            scratch, phase, case, 1 if phase == "pilot" else 1,
            predictions,
        )
        return resource(cap=360 if case != "rf-matched" and phase == "pilot" else (
            600 if phase == "full" and case != "rf-matched" else 120
        ))

    monkeypatch.setattr(supervisor, "supervise", fake_supervise)
    with runner.DLBudget(
        out, binding, clock=clock.wall, monotonic=clock.monotonic,
    ) as budget:
        key = runner.case_key(case, 1)
        cap = budget._allowed_cases()[key]
        budget.begin(key, cap)
        result, predictions = runner.run_case_worker(
            arrays, identity, base, binding, case, 1, out, budget,
            interpreter, reviewed_pilot={"reviewed": True},
        )
        digest = budget.data["cases"][key]["transfer_sha256"]

    assert list(out.glob("scratch-*")) == []
    assert captured["command"] == [
        str(sys.executable if case == "rf-matched" else interpreter),
        "-B", "-m", "reliabilityml.fd003_runner", "--worker", "--execute-authorized",
    ]
    assert captured["threads"] == 4
    assert captured["timeout"] == cap
    env = captured["env"]
    assert env["CUDA_VISIBLE_DEVICES"] == env["HIP_VISIBLE_DEVICES"] == env["ROCR_VISIBLE_DEVICES"] == "-1"
    assert env["TF_NUM_INTRAOP_THREADS"] == "4" and env["TF_NUM_INTEROP_THREADS"] == "1"
    assert env["TF_DETERMINISTIC_OPS"] == "1" and env["PYTHONHASHSEED"] == "42"
    assert env["OMP_NUM_THREADS"] == env["OPENBLAS_NUM_THREADS"] == "4"
    assert env["TEMP"] == str(captured["cwd"]) and env["TMP"] == str(captured["cwd"])
    assert env["PYTHONPATH"] == str(tmp_path / "src")
    manifest = captured["manifest"]
    assert manifest["binding"] == binding and manifest["case"] == case
    assert manifest["fold"] == 1 and manifest["identity"] == identity
    assert captured["spec"] == {
        "base_binding": base, "phase": phase, "key": runner.case_key(case, 1),
        "transfer_sha256": digest, "reviewed_pilot": {"reviewed": True},
    }
    assert result["status"] == "PASS" and result["case"] == case and result["fold"] == 1
    assert result["resources"] == resource(cap=cap)
    assert "predictions_sha256" not in result
    expected_names = (
        {"train_x", "train_y"} if case == "rf-matched"
        else {"train_x", "train_y", "inner_indices", "stop_x", "stop_y"}
    )
    if phase == "full":
        expected_names.add("eval_x")
    assert set(captured["arrays"]) == expected_names
    assert not {"eval_y", "targets", "rul"} & set(captured["arrays"])
    selected = runner.selected_arrays(arrays, case, phase)
    for name, value in selected.items():
        np.testing.assert_array_equal(captured["arrays"][name], value)
    if phase == "full":
        np.testing.assert_array_equal(
            predictions, np.array([-3.0, 0.0, 1.5, 4.0], dtype=np.float32),
        )
    else:
        assert predictions is None


@pytest.mark.parametrize(
    "tamper",
    [
        "timed_out", "exit_code", "active_processes", "wall_high", "wall_negative",
        "timeout_zero", "timeout_high", "cpus_high", "cpus_zero", "threads",
        "peak_zero", "wall_nan",
    ],
)
def test_run_case_worker_controls_reject_deadline_resource_or_cleanup_failures(
    tamper, tmp_path, monkeypatch,
):
    from reliabilityml import evaluation_supervisor as supervisor

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    arrays = base_arrays()
    identity = make_identity()
    binding = {"phase": "pilot"}
    out = tmp_path / "phase-out"
    out.mkdir()
    clock = Clock()

    def fake_supervise(command, *, cwd, environment, timeout, threads):
        write_fake_worker_output(cwd, "pilot", "lstm32", 1)
        bad = resource(cap=360)
        if tamper == "timed_out":
            bad["timed_out"] = True
        elif tamper == "exit_code":
            bad["exit_code"] = 1
        elif tamper == "active_processes":
            bad["active_processes_after_cleanup"] = 1
        elif tamper == "wall_high":
            bad["wall_seconds"] = 366
        elif tamper == "wall_negative":
            bad["wall_seconds"] = -0.1
        elif tamper == "timeout_zero":
            bad["timeout_seconds"] = 0
        elif tamper == "timeout_high":
            bad["timeout_seconds"] = 361
        elif tamper == "cpus_high":
            bad["allowed_logical_cpus"] = 5
        elif tamper == "cpus_zero":
            bad["allowed_logical_cpus"] = 0
        elif tamper == "threads":
            bad["cpu_thread_limit"] = 3
        elif tamper == "peak_zero":
            bad["peak_job_commit_bytes"] = 0
        elif tamper == "wall_nan":
            bad["wall_seconds"] = float("nan")
        return bad

    monkeypatch.setattr(supervisor, "supervise", fake_supervise)
    with pytest.raises(RuntimeError, match="deadline/resource/cleanup"):
        with runner.DLBudget(
            out, binding, clock=clock.wall, monotonic=clock.monotonic,
        ) as budget:
            budget.begin("lstm32-f1", 360)
            runner.run_case_worker(
                arrays, identity, {"base": True}, binding, "lstm32", 1, out,
                budget, tmp_path / "tf.exe",
            )
    assert list(out.glob("scratch-*")) == []


@pytest.mark.parametrize(
    "tamper",
    [
        "status", "identity_case", "identity_fold", "unexpected_key",
        "missing_training", "missing_threadpools", "missing_runtime",
        "missing_worker_seconds", "worker_json_large",
    ],
)
def test_run_case_worker_rejects_worker_schema_and_identity_tampering(
    tamper, tmp_path, monkeypatch,
):
    from reliabilityml import evaluation_supervisor as supervisor

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    arrays = base_arrays()
    identity = make_identity()
    binding = {"phase": "pilot"}
    out = tmp_path / "phase-out"
    out.mkdir()
    clock = Clock()

    def fake_supervise(command, *, cwd, environment, timeout, threads):
        if tamper == "worker_json_large":
            (Path(cwd) / "worker.json").write_bytes(b"{" + b" " * 70000 + b"}")
        else:
            overrides = {}
            if tamper == "status":
                overrides["status"] = "FAIL"
            elif tamper == "identity_case":
                overrides["case"] = "gru32"
            elif tamper == "identity_fold":
                overrides["fold"] = 2
            elif tamper == "unexpected_key":
                overrides["extra"] = True
            elif tamper == "missing_training":
                overrides["training"] = None
            elif tamper == "missing_threadpools":
                overrides["threadpools"] = None
            elif tamper == "missing_runtime":
                overrides["runtime"] = None
            elif tamper == "missing_worker_seconds":
                overrides["worker_seconds"] = None
            result = write_fake_worker_output(
                cwd, "pilot", "lstm32", 1, result_overrides=overrides,
            )
            if tamper in ("missing_training", "missing_threadpools", "missing_runtime", "missing_worker_seconds"):
                # Remove the required key entirely rather than setting null.
                key = {
                    "missing_training": "training",
                    "missing_threadpools": "threadpools",
                    "missing_runtime": "runtime",
                    "missing_worker_seconds": "worker_seconds",
                }[tamper]
                result.pop(key)
                legacy.atomic_json(Path(cwd) / "worker.json", result)
        return resource(cap=360)

    monkeypatch.setattr(supervisor, "supervise", fake_supervise)
    with pytest.raises(ValueError):
        with runner.DLBudget(
            out, binding, clock=clock.wall, monotonic=clock.monotonic,
        ) as budget:
            budget.begin("lstm32-f1", 360)
            runner.run_case_worker(
                arrays, identity, {"base": True}, binding, "lstm32", 1, out,
                budget, tmp_path / "tf.exe",
            )
    assert list(out.glob("scratch-*")) == []

def run_case_budget(out, binding, clock):
    return runner.DLBudget(
        out, binding, clock=clock.wall, monotonic=clock.monotonic,
    )


@pytest.mark.parametrize(
    "tamper",
    [
        "hash", "oversize", "shape", "dtype", "truncated", "nonfinite", "missing",
    ],
)
def test_run_case_worker_rejects_tampered_or_missing_outer_predictions(
    tamper, tmp_path, monkeypatch,
):
    from reliabilityml import evaluation_supervisor as supervisor

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    arrays = base_arrays()
    identity = make_identity()
    binding = {"phase": "full"}
    out = tmp_path / "phase-out"
    out.mkdir()
    clock = Clock()

    def fake_supervise(command, *, cwd, environment, timeout, threads):
        scratch = Path(cwd)
        if tamper == "hash":
            np.save(scratch / "predictions.npy", np.zeros(4, np.float32), allow_pickle=False)
            result = {
                "status": "PASS", "case": "lstm32", "fold": 1,
                "training": {}, "threadpools": [], "runtime": {},
                "worker_seconds": 0.1, "predictions_sha256": "0" * 64,
            }
            legacy.atomic_json(scratch / "worker.json", result)
        elif tamper == "oversize":
            p = scratch / "predictions.npy"
            p.write_bytes(b"x" * 5000)
            result = {
                "status": "PASS", "case": "lstm32", "fold": 1,
                "training": {}, "threadpools": [], "runtime": {},
                "worker_seconds": 0.1, "predictions_sha256": legacy.byte_hash(p),
            }
            legacy.atomic_json(scratch / "worker.json", result)
        elif tamper == "missing":
            # Worker claims a valid result but the bounded prediction is absent.
            p = scratch / "predictions.npy"
            p.write_bytes(b"x")
            digest = legacy.byte_hash(p)
            p.unlink()
            result = {
                "status": "PASS", "case": "lstm32", "fold": 1,
                "training": {}, "threadpools": [], "runtime": {},
                "worker_seconds": 0.1, "predictions_sha256": digest,
            }
            legacy.atomic_json(scratch / "worker.json", result)
        else:
            if tamper == "shape":
                values = np.zeros(3, np.float32)
            elif tamper == "dtype":
                values = np.zeros(4, np.float64)
            elif tamper == "nonfinite":
                values = np.array([0.0, 1.0, 2.0, np.nan], np.float32)
            else:
                values = np.ones(4, np.float32)
            p = scratch / "predictions.npy"
            np.save(p, values, allow_pickle=False)
            if tamper == "truncated":
                with p.open("ab") as stream:
                    stream.write(b"\x00")
            result = {
                "status": "PASS", "case": "lstm32", "fold": 1,
                "training": {}, "threadpools": [], "runtime": {},
                "worker_seconds": 0.1, "predictions_sha256": legacy.byte_hash(p),
            }
            legacy.atomic_json(scratch / "worker.json", result)
        return resource(cap=600)

    monkeypatch.setattr(supervisor, "supervise", fake_supervise)
    with pytest.raises((ValueError, OSError)):
        with run_case_budget(out, binding, clock) as budget:
            budget.begin("lstm32-f1", 600)
            runner.run_case_worker(
                arrays, identity, {"base": True}, binding, "lstm32", 1, out,
                budget, tmp_path / "tf.exe",
            )
    assert list(out.glob("scratch-*")) == []


def test_run_case_worker_refuses_exhausted_budget_before_spawning(tmp_path, monkeypatch):
    from reliabilityml import evaluation_supervisor as supervisor

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    out = tmp_path / "phase-out"
    out.mkdir()
    clock = Clock()
    binding = {"phase": "pilot"}
    supervise = Mock()
    monkeypatch.setattr(supervisor, "supervise", supervise)
    with pytest.raises(RuntimeError, match="Phase budget exhausted before worker"):
        with run_case_budget(out, binding, clock) as budget:
            budget.begin("lstm32-f1", 360)
            clock.advance(1195)
            runner.run_case_worker(
                base_arrays(), make_identity(), {"base": True}, binding,
                "lstm32", 1, out, budget, tmp_path / "tf.exe",
            )
    supervise.assert_not_called()
    assert list(out.glob("scratch-*")) == []


def test_run_case_worker_caps_supervisor_timeout_by_remaining_phase_budget(tmp_path, monkeypatch):
    from reliabilityml import evaluation_supervisor as supervisor

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    out = tmp_path / "phase-out"
    out.mkdir()
    clock = Clock()
    binding = {"phase": "pilot"}
    seen = {}

    def fake_supervise(command, *, cwd, environment, timeout, threads):
        seen["timeout"] = timeout
        write_fake_worker_output(cwd, "pilot", "lstm32", 1)
        return resource(cap=360, timeout_seconds=timeout)

    monkeypatch.setattr(supervisor, "supervise", fake_supervise)
    with run_case_budget(out, binding, clock) as budget:
        budget.begin("lstm32-f1", 360)
        clock.advance(1000)
        result, predictions = runner.run_case_worker(
            base_arrays(), make_identity(), {"base": True}, binding,
            "lstm32", 1, out, budget, tmp_path / "tf.exe",
        )
    assert seen["timeout"] == 195
    assert result["status"] == "PASS" and predictions is None
    assert list(out.glob("scratch-*")) == []


def test_run_case_worker_cleans_private_scratch_when_supervisor_raises(tmp_path, monkeypatch):
    from reliabilityml import evaluation_supervisor as supervisor

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    out = tmp_path / "phase-out"
    out.mkdir()
    clock = Clock()
    binding = {"phase": "pilot"}
    monkeypatch.setattr(
        supervisor, "supervise",
        Mock(side_effect=RuntimeError("synthetic supervisor failure")),
    )
    with pytest.raises(RuntimeError, match="synthetic supervisor failure"):
        with run_case_budget(out, binding, clock) as budget:
            budget.begin("lstm32-f1", 360)
            runner.run_case_worker(
                base_arrays(), make_identity(), {"base": True}, binding,
                "lstm32", 1, out, budget, tmp_path / "tf.exe",
            )
            assert "transfer_sha256" in budget.data["cases"]["lstm32-f1"]
    assert list(out.glob("scratch-*")) == []


def test_run_case_worker_retries_transient_scratch_cleanup_and_times_out_persistent_failure(
    tmp_path, monkeypatch,
):
    from reliabilityml import evaluation_supervisor as supervisor

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    real_td = tempfile.TemporaryDirectory
    created = {"count": 0, "inner": []}

    class FlakyDirectory:
        def __init__(self, *args, **kwargs):
            self.inner = real_td(*args, **kwargs)
            self.name = self.inner.name
            self.failures = 1
            created["count"] += 1
            created["inner"].append(self.inner)

        def cleanup(self):
            if self.failures > 0:
                self.failures -= 1
                raise PermissionError("synthetic transient file lock")
            return self.inner.cleanup()

    monkeypatch.setattr(tempfile, "TemporaryDirectory", FlakyDirectory)
    out = tmp_path / "phase-out"
    out.mkdir()
    clock = Clock()
    binding = {"phase": "pilot"}
    monkeypatch.setattr(
        supervisor, "supervise",
        lambda command, *, cwd, environment, timeout, threads: (
            write_fake_worker_output(cwd, "pilot", "lstm32", 1) and resource(cap=360)
        ),
    )
    with run_case_budget(out, binding, clock) as budget:
        budget.begin("lstm32-f1", 360)
        result, _ = runner.run_case_worker(
            base_arrays(), make_identity(), {"base": True}, binding,
            "lstm32", 1, out, budget, tmp_path / "tf.exe",
        )
    assert result["status"] == "PASS"
    assert list(out.glob("scratch-*")) == []

    # Persistent cleanup failure stops at the bounded cleanup deadline instead
    # of looping forever, and the scratch directory is still reported as unsafe.
    class StuckDirectory:
        def __init__(self, *args, **kwargs):
            self.inner = real_td(*args, **kwargs)
            self.name = self.inner.name
            created["inner"].append(self.inner)

        def cleanup(self):
            raise PermissionError("synthetic persistent file lock")

    monkeypatch.setattr(tempfile, "TemporaryDirectory", StuckDirectory)
    ticks = {"n": 0}

    def ticking_monotonic():
        ticks["n"] += 1
        return 1000.0 + 10.0 * ticks["n"]

    monkeypatch.setattr(runner.time, "monotonic", ticking_monotonic)
    out2 = tmp_path / "phase-out-2"
    out2.mkdir()
    clock2 = Clock()
    with pytest.raises(RuntimeError, match="Scratch cleanup exceeded allowance"):
        with run_case_budget(out2, binding, clock2) as budget:
            budget.begin("lstm32-f1", 360)
            runner.run_case_worker(
                base_arrays(), make_identity(), {"base": True}, binding,
                "lstm32", 1, out2, budget, tmp_path / "tf.exe",
            )
    assert list(out2.glob("scratch-*"))
    for inner in created["inner"]:
        inner.cleanup()

def test_dl_budget_phase_specific_caps_reservations_and_absolute_deadlines(tmp_path):
    clock = Clock()
    pilot_binding = {"phase": "pilot"}
    with runner.DLBudget(
        tmp_path / "pilot", pilot_binding, clock=clock.wall, monotonic=clock.monotonic,
    ) as budget:
        assert budget.limit() == 1200
        assert budget.wall_remaining() == 1200
        assert budget._allowed_cases() == {
            "lstm32-f1": 360, "gru32-f1": 360, "rf-matched-f1": 120,
        }
        for key, cap in (
            ("unknown-f1", 360), ("lstm32-f1", 600), ("rf-matched-f1", 360),
            ("lstm32-f2", 600), ("gru32-f1", True),
        ):
            with pytest.raises(ValueError):
                budget.begin(key, cap)
        budget.begin("lstm32-f1", 360)
        assert budget.data["reserved_seconds"] == 365
        clock.advance(1)
        budget.finish("lstm32-f1", "PASS", "a" * 64)
        with pytest.raises(ValueError):
            budget.finish("lstm32-f1", "PASS", "a" * 64)
        clock.advance(4)
        budget.begin("rf-matched-f1", 120)
        assert budget.data["reserved_seconds"] == 490
        clock.advance(10)
        budget.finish("rf-matched-f1", "PASS", "b" * 64)
    with runner.DLBudget(
        tmp_path / "pilot", pilot_binding, clock=clock.wall, monotonic=clock.monotonic,
    ) as budget:
        assert budget.data["reserved_seconds"] == 490  # never refunded
        assert budget.wall_remaining() == 1185
        with pytest.raises(ValueError):
            budget.begin("lstm32-f1", 360)
        with pytest.raises(ValueError):
            budget.begin("rf-matched-f1", 120)
        with pytest.raises(ValueError):
            budget.begin("lstm32-f2", 600)
        budget.begin("gru32-f1", 360)
        assert budget.data["reserved_seconds"] == 855
        assert sum(cap + 5 for _, _, cap in runner.matrix("pilot")) == 855

    clock2 = Clock()
    full_binding = {"phase": "full"}
    with runner.DLBudget(
        tmp_path / "full", full_binding, clock=clock2.wall, monotonic=clock2.monotonic,
    ) as budget:
        assert budget.limit() == 4500
        allowed = budget._allowed_cases()
        assert len(allowed) == 9
        assert {key: cap for key, cap in allowed.items() if "rf-matched" in key} == {
            f"rf-matched-f{fold}": 120 for fold in (1, 2, 3)
        }
        assert {cap for key, cap in allowed.items() if "lstm32" in key or "gru32" in key} == {600}
        for case, fold, cap in runner.matrix("full"):
            budget.begin(runner.case_key(case, fold), cap)
        assert budget.data["reserved_seconds"] == 4005
        assert budget.wall_remaining() == 4500
        # Remaining unused allowance is 495, too small for any new case and no
        # additional keys exist in the frozen plan.
        assert 4500 - budget.data["reserved_seconds"] == 495
        with pytest.raises(ValueError):
            budget.begin("extra-f1", 600)


def test_dl_budget_deadline_clock_rollback_and_monotonic_guard(tmp_path):
    clock = Clock()
    binding = {"phase": "pilot"}
    with runner.DLBudget(
        tmp_path / "p", binding, clock=clock.wall, monotonic=clock.monotonic,
    ) as budget:
        clock.advance(900)
        # 300 wall seconds remain, less than the 365 reservation for a neural case.
        with pytest.raises(RuntimeError, match="budget exhausted"):
            budget.begin("lstm32-f1", 360)
        clock.advance(300)
        assert budget.wall_remaining() == 0
        with pytest.raises(RuntimeError, match="budget exhausted"):
            budget.begin("rf-matched-f1", 120)
        # Clock rollback is rejected as ledger corruption.
        clock.advance(-1201)
        with pytest.raises(RuntimeError, match="clock rollback"):
            budget.wall_remaining()
        clock.advance(1201)
    clock.advance(1)
    with pytest.raises(RuntimeError, match="Attempt budget expired"):
        with runner.DLBudget(
            tmp_path / "p", binding, clock=clock.wall, monotonic=clock.monotonic,
            require_existing=True,
        ):
            pass

    # Monotonic elapsed time also consumes the single absolute deadline even if
    # the wall clock appears frozen.
    clock2 = Clock()
    with runner.DLBudget(
        tmp_path / "q", binding, clock=clock2.wall, monotonic=clock2.monotonic,
    ) as budget:
        clock2.mono += 1200
        assert budget.wall_remaining() == 0
        with pytest.raises(RuntimeError, match="budget exhausted"):
            budget.begin("lstm32-f1", 360)


def test_create_phase_requires_matching_held_lock_valid_clock_and_is_one_time(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    binding = {"phase": "pilot", "synthetic": True}
    out, claim, lock_path = runner.paths("pilot")

    unlocked = legacy.ExecutionLock(lock_path)
    with pytest.raises(RuntimeError, match="Held global execution lock required"):
        runner.create_phase(binding, unlocked)
    assert not out.exists() and not claim.exists()

    other = legacy.ExecutionLock(tmp_path / "other.lock")
    with other:
        with pytest.raises(RuntimeError, match="Held global execution lock required"):
            runner.create_phase(binding, other)
        assert not out.exists() and not claim.exists()

    with legacy.ExecutionLock(lock_path) as shared:
        for bad_clock in (float("nan"), float("inf"), -1, True, "1000"):
            with pytest.raises(ValueError, match="Invalid allocation clock"):
                runner.create_phase(binding, shared, clock=lambda value=bad_clock: value)
            assert not out.exists() and not claim.exists()
        out, bound = runner.create_phase(binding, shared, clock=lambda: 1000.0)
        claim_data = json.loads(claim.read_text())
        assert claim_data == {
            "version": 1, "phase": "pilot", "started": 1000.0,
            "budget_seconds": 1200, "binding": binding,
        }
        ledger = json.loads((out / "budget.json").read_text())
        assert ledger == {
            "version": 1, "binding": bound, "started": 1000.0,
            "last_seen": 1000.0, "reserved_seconds": 0, "cases": {},
        }
        assert bound == {**binding, "claim_sha256": legacy.byte_hash(claim)}
        before = claim.read_bytes()
        with pytest.raises(FileExistsError):
            runner.create_phase(binding, shared, clock=lambda: 1000.0)
        # Even deleting the directory must not reset an existing claim.
        import shutil
        shutil.rmtree(out)
        with pytest.raises(FileExistsError):
            runner.create_phase(binding, shared, clock=lambda: 1000.0)
        assert claim.read_bytes() == before


def test_create_phase_partial_budget_write_consumes_claim_without_recreation(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    binding = {"phase": "pilot", "synthetic": True}
    out, claim, lock_path = runner.paths("pilot")
    monkeypatch.setattr(
        runner.legacy, "atomic_json",
        Mock(side_effect=OSError("synthetic crash during budget write")),
    )
    with legacy.ExecutionLock(lock_path) as shared:
        with pytest.raises(OSError):
            runner.create_phase(binding, shared, clock=lambda: 1000.0)
        assert out.is_dir() and claim.is_file()
        assert not (out / "budget.json").exists()
        before = claim.read_bytes()
        with pytest.raises(FileExistsError):
            runner.create_phase(binding, shared, clock=lambda: 1000.0)
        assert claim.read_bytes() == before
    monkeypatch.undo()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="Missing/incomplete phase state"):
        runner.read_phase(binding, clock=lambda: 1000.0)


@pytest.mark.parametrize(
    "fault",
    [
        "missing_out", "missing_claim", "missing_budget", "pending",
        "changed_binding", "changed_ledger_binding", "changed_started",
        "changed_version", "expired", "rollback", "bad_clock",
    ],
)
def test_read_phase_rejects_missing_pending_expired_or_tampered_state(
    fault, tmp_path, monkeypatch,
):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    binding = {"phase": "pilot", "synthetic": True}
    out, claim, lock_path = runner.paths("pilot")
    with legacy.ExecutionLock(lock_path) as shared:
        out, bound = runner.create_phase(binding, shared, clock=lambda: 1000.0)
    clock = lambda: 1000.0
    if fault == "missing_out":
        import shutil
        shutil.rmtree(out)
        expected = (RuntimeError,)
    elif fault == "missing_claim":
        claim.unlink()
        expected = (RuntimeError,)
    elif fault == "missing_budget":
        (out / "budget.json").unlink()
        expected = (RuntimeError,)
    elif fault == "pending":
        (out / "budget.json.pending").write_text("partial")
        expected = (RuntimeError,)
    elif fault == "changed_binding":
        binding = {**binding, "changed": True}
        expected = (ValueError,)
    elif fault == "changed_ledger_binding":
        data = json.loads((out / "budget.json").read_text())
        data["binding"]["changed"] = True
        (out / "budget.json").write_text(json.dumps(data))
        expected = (ValueError,)
    elif fault == "changed_started":
        data = json.loads((out / "budget.json").read_text())
        data["started"] = 1001.0
        (out / "budget.json").write_text(json.dumps(data))
        expected = (ValueError,)
    elif fault == "changed_version":
        data = json.loads((out / "budget.json").read_text())
        data["version"] = 2
        (out / "budget.json").write_text(json.dumps(data))
        expected = (ValueError,)
    elif fault == "expired":
        clock = lambda: 1000.0 + 1200
        expected = (RuntimeError,)
    elif fault == "rollback":
        clock = lambda: 999.0
        expected = (RuntimeError,)
    else:
        clock = lambda: float("nan")
        expected = (RuntimeError,)
    with pytest.raises(expected):
        runner.read_phase(binding, clock=clock)
    if fault not in ("missing_out", "missing_claim", "missing_budget", "pending",
                     "changed_binding", "changed_ledger_binding", "changed_started",
                     "changed_version"):
        # Untouched state itself remains valid at the correct clock.
        assert runner.read_phase(binding, clock=lambda: 1000.0)[0] == out


def test_read_phase_restart_protection_for_partial_running_failed_and_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    binding = {"phase": "pilot", "synthetic": True}
    out, claim, lock_path = runner.paths("pilot")
    with legacy.ExecutionLock(lock_path) as shared:
        out, bound = runner.create_phase(binding, shared, clock=lambda: 1000.0)
        assert runner.read_phase(binding, clock=lambda: 1000.0)[0] == out  # untouched intact state
        clock = Clock()
        clock.now = 1000.0
        with runner.DLBudget(
            out, bound, execution_lock=shared, require_existing=True,
            clock=lambda: 1000.0, monotonic=clock.monotonic,
        ) as budget:
            budget.begin("lstm32-f1", 360)
            evidence = out / "lstm32-f1.json"
            legacy.atomic_json(evidence, {
                "status": "PASS", "case": "lstm32", "fold": 1,
                "reproducibility": bound,
            })
            budget.finish("lstm32-f1", "PASS", legacy.byte_hash(evidence))
    data = runner.read_phase(binding, clock=lambda: 1000.0)[2]
    assert set(data["cases"]) == {"lstm32-f1"}
    # Corrupting completed evidence blocks continuation; restoring allows it.
    original = evidence.read_bytes()
    evidence.write_text("{}")
    with pytest.raises(ValueError, match="Completed evidence changed"):
        runner.read_phase(binding, clock=lambda: 1000.0)
    evidence.write_bytes(original)
    # A new running reservation blocks coordinator restart but permits its own worker.
    with legacy.ExecutionLock(lock_path) as shared:
        with runner.DLBudget(
            out, bound, execution_lock=shared, require_existing=True,
            clock=lambda: 1000.0, monotonic=clock.monotonic,
        ) as budget:
            budget.begin("gru32-f1", 360)
            with pytest.raises(RuntimeError, match="Failed/interrupted fit blocks restart"):
                runner.read_phase(binding, clock=lambda: 1000.0)
            with pytest.raises(RuntimeError, match="Failed/interrupted fit blocks restart"):
                runner.read_phase(binding, worker_key="lstm32-f1", clock=lambda: 1000.0)
            _, _, active = runner.read_phase(binding, worker_key="gru32-f1", clock=lambda: 1000.0)
            assert active["cases"]["gru32-f1"]["status"] == "RUNNING"
            # FAIL transitions can only occur on the already-open active ledger.
            budget.finish("gru32-f1", "FAIL", "b" * 64)
    for worker_key in (None, "gru32-f1"):
        with pytest.raises(RuntimeError, match="Failed/interrupted fit blocks restart"):
            runner.read_phase(binding, worker_key=worker_key, clock=lambda: 1000.0)


def test_complete_unfinalized_phase_blocks_reactivation_and_finalize_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    binding = {"phase": "pilot", "synthetic": True}
    out, claim, lock_path = runner.paths("pilot")
    clock = Clock()
    clock.now = 1000.0
    with legacy.ExecutionLock(lock_path) as shared:
        out, bound = runner.create_phase(binding, shared, clock=lambda: 1000.0)
        with runner.DLBudget(
            out, bound, execution_lock=shared, require_existing=True,
            clock=clock.wall, monotonic=clock.monotonic,
        ) as budget:
            # Finalizing incomplete matrix is rejected.
            with pytest.raises(ValueError, match="incomplete phase"):
                runner.finalize(out, budget)
            for case, fold, cap in runner.matrix("pilot"):
                key = runner.case_key(case, fold)
                budget.begin(key, cap)
                legacy.atomic_json(out / (key + ".json"), {
                    "status": "PASS", "case": case, "fold": fold,
                    "reproducibility": bound,
                })
                budget.finish(key, "PASS", legacy.byte_hash(out / (key + ".json")))
                clock.advance(1)
            # Summary must already exist when finalized receipt is sealed.
            legacy.atomic_json(out / "summary.json", {"phase": "pilot", "ranking": None})
            with pytest.raises(RuntimeError, match="Complete/finalization-interrupted"):
                runner.read_phase(binding, clock=clock.wall)
            runner.finalize(out, budget)
            receipt = json.loads((out / "finalized.json").read_text())
            expected_keys = {
                runner.case_key(case, fold) for case, fold, _ in runner.matrix("pilot")
            }
            assert receipt == {
                "finished": clock.wall(),
                "budget_sha256": legacy.byte_hash(out / "budget.json"),
                "summary_sha256": legacy.byte_hash(out / "summary.json"),
                "case_sha256": {
                    key: legacy.byte_hash(out / (key + ".json")) for key in expected_keys
                },
            }
            with pytest.raises(RuntimeError, match="duplicate finalization"):
                runner.finalize(out, budget)
    out2, _, data = runner.read_phase(binding, finalized=True, clock=clock.wall)
    assert out2 == out and set(data["cases"]) == set(receipt["case_sha256"])
    # Tampering with receipt, summary, or finalization time invalidates review.
    original_receipt = (out / "finalized.json").read_bytes()
    original_summary = (out / "summary.json").read_bytes()
    receipt["budget_sha256"] = "0" * 64
    (out / "finalized.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Finalized hashes changed"):
        runner.read_phase(binding, finalized=True, clock=clock.wall)
    (out / "finalized.json").write_bytes(original_receipt)
    (out / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="Finalized hashes changed"):
        runner.read_phase(binding, finalized=True, clock=clock.wall)
    (out / "summary.json").write_bytes(original_summary)
    assert runner.read_phase(binding, finalized=True, clock=clock.wall)[0] == out
    # Future-dated or out-of-window finalization fails time validation even with
    # a self-consistent receipt hash set.
    receipt = json.loads(original_receipt)
    receipt["finished"] = clock.wall() + 10.0
    receipt["summary_sha256"] = legacy.byte_hash(out / "summary.json")
    (out / "finalized.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Invalid phase finalization time"):
        runner.read_phase(binding, finalized=True, clock=clock.wall)
    # Missing summary or finalized receipt blocks finalized review.
    (out / "finalized.json").write_bytes(original_receipt)
    (out / "summary.json").unlink()
    with pytest.raises(RuntimeError, match="Finalized complete phase required"):
        runner.read_phase(binding, finalized=True, clock=clock.wall)
    (out / "finalized.json").unlink()
    with pytest.raises(RuntimeError, match="Finalized complete phase required"):
        runner.read_phase(binding, finalized=True, clock=clock.wall)


def test_finalize_refuses_expired_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    binding = {"phase": "pilot", "synthetic": True}
    out, _, lock_path = runner.paths("pilot")
    clock = Clock()
    clock.now = 1000.0
    with legacy.ExecutionLock(lock_path) as shared:
        out, bound = runner.create_phase(binding, shared, clock=lambda: 1000.0)
        with runner.DLBudget(
            out, bound, execution_lock=shared, require_existing=True,
            clock=clock.wall, monotonic=clock.monotonic,
        ) as budget:
            for case, fold, cap in runner.matrix("pilot"):
                key = runner.case_key(case, fold)
                budget.begin(key, cap)
                legacy.atomic_json(out / (key + ".json"), {
                    "status": "PASS", "case": case, "fold": fold,
                    "reproducibility": bound,
                })
                budget.finish(key, "PASS", legacy.byte_hash(out / (key + ".json")))
            legacy.atomic_json(out / "summary.json", {"phase": "pilot", "ranking": None})
            clock.advance(1200)
            with pytest.raises(RuntimeError, match="late or duplicate finalization"):
                runner.finalize(out, budget)
    assert not (out / "finalized.json").exists()

def valid_capacity_reports():
    reports = []
    for case in runner.CASES:
        stage = (
            {"fit_seconds": 1.0} if case == "rf-matched"
            else {"epochs_ran": 5, "inner_fit_seconds": 1.0, "refit_performed": False}
        )
        reports.append({
            "case": case, "fold": 1, "status": "PASS",
            "resources": {"wall_seconds": 2.0, "peak_job_commit_bytes": 100000},
            "training": stage,
            "fit_rows": 70, "inner_training_rows": 50,
        })
    return reports


def test_capacity_projection_formulas_and_total_are_bound_to_pilot_resources():
    reports = valid_capacity_reports()
    projected = runner.capacity_projection(reports)
    neural = 1.5 * (1.0 / 5) * 20 * (1 + 70 / 50) + (2.0 - 1.0) + 5
    rf = 1.5 * 1.0 + (2.0 - 1.0) + 5
    assert projected["cases"]["lstm32"] == pytest.approx(neural)
    assert projected["cases"]["gru32"] == pytest.approx(neural)
    assert projected["cases"]["rf-matched"] == pytest.approx(rf)
    total = 3 * (neural + neural + rf) + runner.load_config()["projection_coordinator_reserve_seconds"]
    assert projected["projected_full_total_seconds"] == pytest.approx(total)
    # Slower pilot timing changes the projection monotonically and still passes.
    slower = copy.deepcopy(reports)
    for report in slower:
        report["resources"]["wall_seconds"] = 5.0
        if report["case"] == "rf-matched":
            report["training"]["fit_seconds"] = 2.0
        else:
            report["training"]["inner_fit_seconds"] = 2.0
    projected2 = runner.capacity_projection(slower)
    assert projected2["cases"]["lstm32"] > projected["cases"]["lstm32"]
    assert projected2["projected_full_total_seconds"] > projected["projected_full_total_seconds"]


@pytest.mark.parametrize(
    "fault",
    [
        "missing_case", "duplicate_case", "wrong_fold", "failed_status",
        "wall_negative", "wall_nan", "wall_type", "rf_zero", "rf_nan",
        "epochs_zero", "epochs_high", "epochs_type", "inner_zero",
        "inner_nan", "counts_equal", "counts_high", "counts_type",
    ],
)
def test_capacity_projection_rejects_invalid_pilot_reports_or_timings(fault):
    reports = valid_capacity_reports()
    if fault == "missing_case":
        reports = reports[:2]
    elif fault == "duplicate_case":
        reports[2] = copy.deepcopy(reports[0])
    elif fault == "wrong_fold":
        reports[0]["fold"] = 2
    elif fault == "failed_status":
        reports[0]["status"] = "FAIL"
    elif fault == "wall_negative":
        reports[0]["resources"]["wall_seconds"] = -1
    elif fault == "wall_nan":
        reports[0]["resources"]["wall_seconds"] = float("nan")
    elif fault == "wall_type":
        reports[0]["resources"]["wall_seconds"] = "2"
    elif fault == "rf_zero":
        next(r for r in reports if r["case"] == "rf-matched")["training"]["fit_seconds"] = 0
    elif fault == "rf_nan":
        next(r for r in reports if r["case"] == "rf-matched")["training"]["fit_seconds"] = float("nan")
    elif fault == "epochs_zero":
        reports[0]["training"]["epochs_ran"] = 0
    elif fault == "epochs_high":
        reports[0]["training"]["epochs_ran"] = 6
    elif fault == "epochs_type":
        reports[0]["training"]["epochs_ran"] = True
    elif fault == "inner_zero":
        reports[0]["training"]["inner_fit_seconds"] = 0
    elif fault == "inner_nan":
        reports[0]["training"]["inner_fit_seconds"] = float("nan")
    elif fault == "counts_equal":
        reports[0]["fit_rows"] = 50
    elif fault == "counts_high":
        reports[0]["fit_rows"] = 20001
    else:
        reports[0]["inner_training_rows"] = True
    with pytest.raises(ValueError):
        runner.capacity_projection(reports)


def test_capacity_projection_per_case_deadlines_and_full_budget_are_fatal(monkeypatch):
    reports = valid_capacity_reports()
    rf = next(r for r in reports if r["case"] == "rf-matched")
    rf["training"]["fit_seconds"] = 100.0
    with pytest.raises(RuntimeError, match="RF-case deadline"):
        runner.capacity_projection(reports)
    reports = valid_capacity_reports()
    reports[0]["training"]["inner_fit_seconds"] = 100.0
    with pytest.raises(RuntimeError, match="neural-case deadline"):
        runner.capacity_projection(reports)
    reports = valid_capacity_reports()
    config = runner.load_config()
    config["full_budget_seconds"] = 500
    monkeypatch.setattr(runner, "load_config", lambda: config)
    with pytest.raises(RuntimeError, match="complete full budget"):
        runner.capacity_projection(reports)


def full_summary_records():
    from reliabilityml.evaluation_metrics import endpoint_metrics

    ids_by_fold = {
        1: list(range(1, 35)),
        2: list(range(35, 68)),
        3: list(range(68, 101)),
    }
    actual_by_fold = {
        fold: np.asarray(([0, 15, 30, 60, 100, 150] * 10)[:len(ids)], dtype=float)
        for fold, ids in ids_by_fold.items()
    }
    records = []
    for case_index, case in enumerate(runner.CASES):
        for fold in (1, 2, 3):
            actual = actual_by_fold[fold]
            factor = {"lstm32": 0.8, "gru32": 0.6, "rf-matched": 0.4}[case] + 0.05 * (fold - 1)
            offset = {"lstm32": 2.0, "gru32": 4.0, "rf-matched": -5.0}[case]
            predicted = actual * factor + offset
            raw = endpoint_metrics(actual, predicted)
            clipped = endpoint_metrics(actual, np.maximum(predicted, 0))
            records.append({
                "phase": "full", "status": "PASS", "case": case, "fold": fold,
                "check_engine_ids": list(ids_by_fold[fold]),
                "training_keys_sha256": f"train-{fold}",
                "endpoint_keys_sha256": f"endpoint-{fold}",
                "fit_rows": 70, "sample_count": len(ids_by_fold[fold]),
                "channels_sha256": "channels-sha",
                "rf_features_sha256": "features-sha",
                "inner_membership_sha256": f"inner-{fold}",
                "inner_endpoint_keys_sha256": f"inner-stop-{fold}",
                "channels": list(CHANNELS),
                "rf_features": list(RF_FEATURES),
                "resources": {
                    "wall_seconds": 2.0 + 0.1 * fold + 0.01 * case_index,
                    "peak_job_commit_bytes": 1000 * fold + case_index,
                },
                "worker_seconds": 1.5 + 0.01 * fold,
                "training": (
                    {"fit_seconds": 0.4 + 0.1 * fold}
                    if case == "rf-matched" else
                    {"epochs_ran": 5, "inner_fit_seconds": 0.5 + 0.05 * fold,
                     "refit_seconds": 0.7}
                ),
                "runtime": {"python": "synthetic", "fold": fold},
                "threadpools": [{"internal_api": "synthetic", "num_threads": 4}],
                "raw": raw, "zero_clipped": clipped,
            })
    return records


@pytest.mark.parametrize("fault", [
    "missing", "extra", "wrong_phase", "training_keys", "fit_rows",
    "sample_count", "same_fold_check_ids", "channels", "rf_features",
    "inner_membership", "inner_endpoint", "duplicate_engines", "short_pool",
])
def test_summarize_full_rejects_incomplete_or_incompatible_fold_protocol(fault):
    config = runner.load_config()
    records = full_summary_records()
    if fault == "missing":
        records = records[:-1]
    elif fault == "extra":
        records.append(copy.deepcopy(records[0]))
    elif fault == "wrong_phase":
        records[0]["phase"] = "pilot"
    elif fault == "training_keys":
        records[0]["training_keys_sha256"] = "changed"
    elif fault == "fit_rows":
        records[0]["fit_rows"] = 71
    elif fault == "sample_count":
        records[0]["sample_count"] = 1
    elif fault == "same_fold_check_ids":
        records[0]["check_engine_ids"] = records[0]["check_engine_ids"][:-1]
    elif fault == "channels":
        records[0]["channels_sha256"] = "other-channels"
    elif fault == "rf_features":
        records[0]["rf_features_sha256"] = "other-features"
    elif fault == "inner_membership":
        records[0]["inner_membership_sha256"] = "other-inner"
    elif fault == "inner_endpoint":
        records[0]["inner_endpoint_keys_sha256"] = "other-inner-stop"
    elif fault == "duplicate_engines":
        for record in records:
            if record["fold"] == 3:
                record["check_engine_ids"] = list(range(1, 34))
    else:
        for record in records:
            if record["fold"] == 3:
                record["check_engine_ids"] = list(range(1, 33))
    with pytest.raises(ValueError):
        runner.summarize_full(records, config)


def test_summarize_full_pools_raw_and_clipped_metrics_bands_variation_and_runtimes():
    config = runner.load_config()
    records = full_summary_records()
    output = runner.summarize_full(records, config)
    assert output["phase"] == "full"
    assert output["evaluation_scope"] == config["evaluation_scope"]
    assert output["assessment"] == config["assessment"]
    assert output["ranking"] is None
    assert set(output["models"]) == set(runner.CASES)

    def pool(scores):
        count = sum(score["count"] for score in scores)
        if not count:
            return {"count": 0, "mae": None, "rmse": None, "mean_signed_error": None}
        return {
            "count": count,
            "mae": sum(s["mae"] * s["count"] for s in scores if s["count"]) / count,
            "rmse": math.sqrt(
                sum(s["rmse"] ** 2 * s["count"] for s in scores if s["count"]) / count
            ),
            "mean_signed_error": sum(
                s["mean_signed_error"] * s["count"] for s in scores if s["count"]
            ) / count,
        }

    for case in runner.CASES:
        rows = sorted(
            [record for record in records if record["case"] == case], key=lambda r: r["fold"]
        )
        model = output["models"][case]
        for mode in ("raw", "zero_clipped"):
            scores = [row[mode] for row in rows]
            assert model[mode]["pooled"] == {
                **pool(scores),
                "by_actual_rul": {
                    band: pool([score["by_actual_rul"][band] for score in scores])
                    for band in ("0-30", "31-100", ">100")
                },
            }
            assert model[mode]["fold_metrics"] == {
                f"fold_{row['fold']}": row[mode] for row in rows
            }
            for metric in ("mae", "rmse", "mean_signed_error"):
                values = [score[metric] for score in scores]
                variation = model[mode]["fold_variation"][metric]
                assert variation["mean"] == pytest.approx(float(np.mean(values)))
                assert variation["sample_sd"] == pytest.approx(float(np.std(values, ddof=1)))
            assert model[mode]["pooled"]["count"] == 100
            assert sum(
                band["count"] for band in model[mode]["pooled"]["by_actual_rul"].values()
            ) == 100
        assert model["wall_seconds"] == pytest.approx(sum(r["resources"]["wall_seconds"] for r in rows))
        assert model["peak_job_commit_bytes"] == max(r["resources"]["peak_job_commit_bytes"] for r in rows)
        assert model["worker_seconds"] == pytest.approx(sum(r["worker_seconds"] for r in rows))
        expected_fit = sum(
            r["training"].get("fit_seconds", r["training"].get("inner_fit_seconds", 0.0))
            for r in rows
        )
        assert model["fit_seconds"] == pytest.approx(expected_fit)
        assert model["feature_names"] == list(RF_FEATURES)
        assert model["feature_names_sha256"] == "features-sha"
        assert model["channels"] == list(CHANNELS)
        assert model["channels_sha256"] == "channels-sha"
        assert model["runtimes"] == {
            f"fold_{row['fold']}": row["runtime"] for row in rows
        }
        assert model["threadpools"] == {
            f"fold_{row['fold']}": row["threadpools"] for row in rows
        }
    # Negative raw predictions make clipped metrics distinct for matched RF.
    assert output["models"]["rf-matched"]["raw"]["pooled"]["mae"] != pytest.approx(
        output["models"]["rf-matched"]["zero_clipped"]["pooled"]["mae"]
    )

def snapshot_phase(out, claim):
    data = {"claim": claim.read_bytes()}
    for path in sorted(out.rglob("*")):
        if path.is_file():
            data[str(path.relative_to(out))] = path.read_bytes()
    return data


def install_run_harness(monkeypatch, tmp_path, *, worker=None):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    source = tmp_path / "approved-source"
    source.mkdir()
    interpreter = tmp_path / "tf-python.exe"
    interpreter.write_bytes(b"synthetic interpreter")
    config = runner.load_config()
    frozen = foundation.load_frozen(config["frozen_checksums_sha256"])
    base = {
        "protocol": "fd003-dl-v1",
        "synthetic": True,
        "main_interpreter_sha256": legacy.byte_hash(sys.executable),
        "tensorflow_interpreter_sha256": legacy.byte_hash(interpreter),
    }
    state = {
        "source": source, "interpreter": interpreter, "config": config,
        "frozen": frozen, "base": base, "worker_calls": [],
        "preflight_calls": [], "base_binding_calls": [], "integrity_calls": [],
        "targets_by_fold": {}, "history": object(),
        "disk_free": config["minimum_disk_free_bytes"] + 1024,
    }
    monkeypatch.setattr(runner, "tf_interpreter", lambda: state["interpreter"])

    def base_binding(interp):
        state["base_binding_calls"].append(interp)
        return copy.deepcopy(state["base"])

    monkeypatch.setattr(runner, "base_binding", base_binding)

    def integrity(binding):
        state["integrity_calls"].append(copy.deepcopy(binding))

    monkeypatch.setattr(runner, "static_integrity", integrity)

    def load_protocol(src):
        state.setdefault("protocol_sources", []).append(Path(src))
        return state["history"], state["frozen"]

    monkeypatch.setattr(runner, "load_training_protocol", load_protocol)

    def verify_source(src, frozen_value):
        state.setdefault("verify_source_calls", []).append((Path(src), frozen_value))
        return state["frozen"]["dataset.json"]["files"]["train_FD003.txt"]["sha256"]

    monkeypatch.setattr(runner, "verify_training_source_unchanged", verify_source)

    def hardware_preflight(c):
        state.setdefault("hardware_calls", []).append(c)
        return {
            "execution_ready": True, "stop_reasons": [],
            "available_ram_bytes": 8 * 1024**3,
        }

    monkeypatch.setattr(runner.legacy, "preflight", hardware_preflight)

    def phase_preflight(raw_dir, interpreter=None, phase="pilot", reviewed_pilot=None, attempt_id=None):
        call = {
            "raw_dir": Path(raw_dir), "interpreter": interpreter, "phase": phase,
            "reviewed_pilot": reviewed_pilot,
        }
        if attempt_id is not None:
            call["attempt_id"] = attempt_id
        state["preflight_calls"].append(call)
        report = {"execution_ready": True, "stop_reasons": [], "phase": phase}
        if attempt_id is not None:
            report["attempt_id"] = attempt_id
        return report

    monkeypatch.setattr(runner, "preflight", phase_preflight)
    monkeypatch.setattr(
        runner.shutil, "disk_usage",
        lambda path: SimpleNamespace(free=state["disk_free"]),
    )

    def prepare(history_value, membership, context):
        assert history_value is state["history"]
        fold = membership["fold"]
        check_ids = sorted(membership["check_ids"])
        assert context["dataset_partition"] == "train"
        assert {row["engine_id"] for row in context["endpoints"]} == set(check_ids)
        arrays = base_arrays(m=len(check_ids))
        targets = np.asarray(
            [0, 15, 30, 60, 100, 150] * 10, dtype=np.float64,
        )[:len(check_ids)]
        state["targets_by_fold"][fold] = targets
        identity = make_identity(
            check_ids=check_ids, fit_rows=70, inner_training_rows=50, fold=fold,
        )
        state.setdefault("prepare_calls", []).append({
            "fold": fold, "check_ids": check_ids, "context": context,
            "membership": copy.deepcopy(membership),
        })
        return arrays, targets, identity

    monkeypatch.setattr(runner, "prepare_fold", prepare)
    factors = {"lstm32": 0.8, "gru32": 0.6, "rf-matched": 0.4}

    def default_worker(arrays, identity, base_arg, bound, case, fold, out,
                       budget, interpreter_arg, reviewed_pilot=None):
        state["worker_calls"].append({
            "arrays": arrays, "identity": copy.deepcopy(identity),
            "base": copy.deepcopy(base_arg), "binding": copy.deepcopy(bound),
            "case": case, "fold": fold, "out": out,
            "interpreter": interpreter_arg, "reviewed_pilot": reviewed_pilot,
        })
        phase = bound["phase"]
        cap = budget._allowed_cases()[runner.case_key(case, fold)]
        if case == "rf-matched":
            training = {
                "fit_seconds": 1.0,
                "matched_training_rows": int(len(arrays["train_y"])),
                "fit_preflight": {"execution_ready": True},
            }
        elif phase == "pilot":
            training = {
                "epochs_ran": 5, "best_epoch": 2, "inner_fit_seconds": 1.0,
                "inner_preflight": {"execution_ready": True},
                "inner_normalization_sha256": "a" * 64,
            }
        else:
            training = {
                "epochs_ran": 5, "best_epoch": 2, "inner_fit_seconds": 1.0,
                "refit_performed": True, "refit_epochs": 2, "refit_seconds": 0.5,
                "inner_preflight": {"execution_ready": True},
                "refit_preflight": {"execution_ready": True},
                "inner_normalization_sha256": "a" * 64,
                "refit_normalization_sha256": "b" * 64,
            }
        result = {
            "status": "PASS", "case": case, "fold": fold,
            "training": training,
            "threadpools": [{"internal_api": "synthetic", "num_threads": 4}],
            "runtime": {"synthetic_phase": phase, "case": case},
            "worker_seconds": 0.4,
            "resources": resource(cap=cap, wall_seconds=2.0),
        }
        predictions = None
        if phase == "full":
            targets = state["targets_by_fold"][fold]
            if len(targets) != identity["sample_count"]:
                raise AssertionError("Synthetic targets/identity mismatch")
            predictions = (targets * factors[case] - 5.0).astype(np.float32)
        return result, predictions

    state["worker"] = default_worker if worker is None else worker

    def dispatch_worker(*args, **kwargs):
        return state["worker"](*args, **kwargs)

    monkeypatch.setattr(runner, "run_case_worker", dispatch_worker)
    return state


def test_run_pilot_then_reviewed_full_pipeline_with_mocked_workers(tmp_path, monkeypatch):
    state = install_run_harness(monkeypatch, tmp_path)
    config = state["config"]
    base = state["base"]
    source = state["source"]
    pilot_out, pilot_claim, lock = runner.paths("pilot")
    full_out, full_claim, _ = runner.paths("full")

    pilot_summary = runner.run(source, "pilot", execute_authorized=True, create=True)
    pilot_keys = {f"{case}-f1" for case in runner.CASES}
    assert pilot_summary["phase"] == "pilot"
    assert pilot_summary["ranking"] is None
    assert pilot_summary["use"] == config["pilot_use"]
    assert pilot_summary["evaluation_scope"] == config["evaluation_scope"]
    assert pilot_summary["case_count"] == len(runner.CASES)
    assert pilot_summary["full_requires_separate_approval_and_resource_review"] is True
    assert pilot_summary["reserved_seconds"] == 855
    assert 0 < pilot_summary["remaining_at_summary_seconds"] <= 1200
    assert set(pilot_summary["pilot_result_sha256"]) == pilot_keys
    assert set(pilot_summary["case_result_sha256"]) == pilot_keys
    for key in pilot_keys:
        expected_hash = legacy.byte_hash(pilot_out / (key + ".json"))
        assert pilot_summary["pilot_result_sha256"][key] == expected_hash
        assert pilot_summary["case_result_sha256"][key] == expected_hash
    bound = pilot_summary["reproducibility"]
    assert bound["phase"] == "pilot" and bound["claim_sha256"] == legacy.byte_hash(pilot_claim)
    assert {k: v for k, v in bound.items() if k != "claim_sha256"} == {**base, "phase": "pilot"}
    assert pilot_summary["limitations"] == [
        "RAM monitoring-only",
        "CPU affinity/pools limited to four; OS helper threads may exceed four",
        "Within-FD003 development CV only; not cross-dataset transfer",
        "No official-test assessment or outer-100 independent generalization",
        "Pilot is capacity evidence only, not model selection or ranking",
    ]
    assert [c["case"] for c in state["worker_calls"]] == list(runner.CASES)
    for call in state["worker_calls"]:
        assert call["fold"] == 1 and call["binding"] == bound
        assert call["base"] == base and call["interpreter"] == state["interpreter"]
        assert call["reviewed_pilot"] is None
    assert [c["fold"] for c in state["prepare_calls"]] == [1, 1, 1]
    assert state["preflight_calls"] == [{
        "raw_dir": source.resolve(), "interpreter": state["interpreter"], "phase": "pilot",
        "reviewed_pilot": None,
    }]
    hardware = {
        "execution_ready": True, "stop_reasons": [],
        "available_ram_bytes": 8 * 1024**3, "disk_free_bytes": state["disk_free"],
    }
    for key in pilot_keys:
        report = json.loads((pilot_out / (key + ".json")).read_text())
        assert report["status"] == "PASS" and report["phase"] == "pilot"
        assert report["case"] == key.rsplit("-f", 1)[0] and report["fold"] == 1
        assert report["reproducibility"] == bound
        assert report["preflight"] == hardware
        assert report["resources"] == resource(cap=360 if key != "rf-matched-f1" else 120, wall_seconds=2.0)
        assert "raw" not in report and "zero_clipped" not in report
        assert report["assessment"] == config["pilot_use"]
        assert report["evaluation_scope"] == config["evaluation_scope"]
    assert {p.name for p in pilot_out.glob("*.json")} == {
        "budget.json", "summary.json", "finalized.json",
        *(key + ".json" for key in pilot_keys),
    }
    assert not list(pilot_out.glob("*.pending"))
    assert json.loads((pilot_out / "summary.json").read_text()) == pilot_summary
    assert not full_out.exists() and not full_claim.exists()

    reference = runner.finalized_pilot(base)
    assert reference["finalized_sha256"] == legacy.byte_hash(pilot_out / "finalized.json")
    assert reference["budget_sha256"] == legacy.byte_hash(pilot_out / "budget.json")
    assert reference["summary_sha256"] == legacy.byte_hash(pilot_out / "summary.json")
    assert reference["claim_sha256"] == legacy.byte_hash(pilot_claim)
    assert reference["case_sha256"] == {
        key: legacy.byte_hash(pilot_out / (key + ".json")) for key in pilot_keys
    }
    assert [r["case"] for r in reference["reports"]] == list(runner.CASES)
    assert all(r["status"] == "PASS" and r["fold"] == 1 for r in reference["reports"])
    reviewed = reference["finalized_sha256"]

    with pytest.raises(PermissionError, match="Separate full approval"):
        runner.run(source, "full", execute_authorized=True, create=True)
    with pytest.raises(PermissionError, match="Separate full approval"):
        runner.run(
            source, "full", execute_authorized=True, create=True,
            reviewed_pilot="0" * 64,
        )
    assert not full_out.exists() and not full_claim.exists()
    pilot_before = snapshot_phase(pilot_out, pilot_claim)
    full_summary = runner.run(
        source, "full", execute_authorized=True, create=True,
        reviewed_pilot=reviewed,
    )
    assert snapshot_phase(pilot_out, pilot_claim) == pilot_before

    full_keys = {
        f"{case}-f{fold}" for case in runner.CASES for fold in (1, 2, 3)
    }
    expected_order = [
        (case, fold) for fold in (1, 2, 3) for case in runner.CASES
    ]
    assert [(c["case"], c["fold"]) for c in state["worker_calls"][3:]] == expected_order
    expected_pilot_ref = {k: v for k, v in reference.items() if k != "reports"}
    full_claim_data = json.loads(full_claim.read_text())
    assert set(full_claim_data) == {"version", "phase", "started", "budget_seconds", "binding"}
    assert full_claim_data["version"] == 1 and full_claim_data["phase"] == "full"
    assert full_claim_data["budget_seconds"] == 4500
    assert full_claim_data["started"] >= json.loads(pilot_claim.read_text())["started"]
    assert full_claim_data["binding"] == {
        **base, "phase": "full", "pilot_reference": expected_pilot_ref,
    }
    full_bound = full_summary["reproducibility"]
    assert full_bound == {
        **base, "phase": "full", "pilot_reference": expected_pilot_ref,
        "claim_sha256": legacy.byte_hash(full_claim),
    }
    for call in state["worker_calls"][3:]:
        assert call["binding"] == full_bound
        assert call["base"] == base and call["interpreter"] == state["interpreter"]
        assert call["reviewed_pilot"] == reviewed
    assert full_summary["phase"] == "full" and full_summary["ranking"] is None
    assert full_summary["evaluation_scope"] == config["evaluation_scope"]
    assert full_summary["assessment"] == config["assessment"]
    assert full_summary["reserved_seconds"] == 4005
    assert 0 < full_summary["remaining_at_summary_seconds"] <= 4500
    assert set(full_summary["case_result_sha256"]) == full_keys
    for key in full_keys:
        assert full_summary["case_result_sha256"][key] == legacy.byte_hash(
            full_out / (key + ".json")
        )
    assert set(full_summary["models"]) == set(runner.CASES)
    for case in runner.CASES:
        model = full_summary["models"][case]
        for mode in ("raw", "zero_clipped"):
            pooled = model[mode]["pooled"]
            assert pooled["count"] == 100
            assert sum(
                band["count"] for band in pooled["by_actual_rul"].values()
            ) == 100
            assert set(model[mode]["fold_metrics"]) == {"fold_1", "fold_2", "fold_3"}
            assert set(model[mode]["fold_variation"]) == {
                "mae", "rmse", "mean_signed_error",
            }
        assert model["raw"]["pooled"]["mae"] > model["zero_clipped"]["pooled"]["mae"]
        assert model["feature_names"] == list(RF_FEATURES)
        assert model["feature_names_sha256"] == legacy.canonical_hash(RF_FEATURES)
        assert model["channels"] == list(CHANNELS)
        assert model["channels_sha256"] == legacy.canonical_hash(CHANNELS)
        assert set(model["runtimes"]) == {"fold_1", "fold_2", "fold_3"}
        assert set(model["threadpools"]) == {"fold_1", "fold_2", "fold_3"}
        assert model["wall_seconds"] == pytest.approx(6.0)
        assert model["worker_seconds"] == pytest.approx(1.2)
        assert model["peak_job_commit_bytes"] == 123456
    assert {p.name for p in full_out.glob("*.json")} == {
        "budget.json", "summary.json", "finalized.json",
        *(key + ".json" for key in full_keys),
    }
    assert not list(full_out.glob("*.pending"))
    assert json.loads((full_out / "summary.json").read_text()) == full_summary
    for key in full_keys:
        report = json.loads((full_out / (key + ".json")).read_text())
        assert report["status"] == "PASS" and report["phase"] == "full"
        assert report["assessment"] == config["assessment"]
        assert report["evaluation_scope"] == config["evaluation_scope"]
        assert report["clipping"]["changed_count"] > 0
        assert report["raw"] != report["zero_clipped"]
        assert report["reproducibility"] == full_bound
    assert full_summary["limitations"] == [
        "RAM monitoring-only",
        "CPU affinity/pools limited to four; OS helper threads may exceed four",
        "Within-FD003 development CV only; not cross-dataset transfer",
        "No official-test assessment or outer-100 independent generalization",
        "Pilot is capacity evidence only, not model selection or ranking",
    ]

    read_phase_out, _, read_data = runner.read_phase(
        {
            **base, "phase": "full",
            "pilot_reference": expected_pilot_ref,
        },
        finalized=True,
    )
    assert read_phase_out == full_out and read_data["binding"] == full_bound
    full_before = snapshot_phase(full_out, full_claim)
    with pytest.raises(FileExistsError):
        runner.run(
            source, "full", execute_authorized=True, create=True,
            reviewed_pilot=reviewed,
        )
    with pytest.raises(FileExistsError):
        runner.run(source, "pilot", execute_authorized=True, create=True)
    assert snapshot_phase(full_out, full_claim) == full_before
    assert snapshot_phase(pilot_out, pilot_claim) == pilot_before


def test_run_requires_authorization_exclusive_mode_and_source_boundaries(tmp_path, monkeypatch):
    state = install_run_harness(monkeypatch, tmp_path)
    source = state["source"]
    blocked = []
    original_preflight = runner.preflight

    def blocked_preflight(raw_dir, interpreter=None, phase="pilot", reviewed_pilot=None):
        blocked.append((Path(raw_dir), interpreter, phase, reviewed_pilot))
        return {"execution_ready": False, "stop_reasons": ["synthetic_block"]}

    with pytest.raises(PermissionError, match="Separate CEO phase execution approval"):
        runner.run(source, "pilot", create=True)
    assert not list(tmp_path.glob("evidence/*"))

    with pytest.raises(ValueError, match="exclusive creation or intact unfinished resume"):
        runner.run(source, "pilot", execute_authorized=True)
    with pytest.raises(ValueError, match="exclusive creation or intact unfinished resume"):
        runner.run(source, "pilot", execute_authorized=True, create=True, resume=True)
    assert not list(tmp_path.glob("evidence/*"))

    monkeypatch.setattr(runner, "preflight", blocked_preflight)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    nested_dir = evidence / "nested-source"
    nested_dir.mkdir()
    nested_zip = evidence / "nested.zip"
    nested_zip.write_bytes(b"synthetic archive")
    plain_file = tmp_path / "not-a-zip.txt"
    plain_file.write_text("synthetic")
    approved_zip = tmp_path / "approved.zip"
    approved_zip.write_bytes(b"synthetic archive")
    missing = tmp_path / "missing-source"
    invalid_sources = [
        missing, plain_file, nested_dir, nested_zip, evidence, tmp_path,
    ]
    for invalid in invalid_sources:
        with pytest.raises(ValueError):
            runner.run(invalid, "pilot", execute_authorized=True, create=True)
        assert blocked == []
        assert not (evidence / "m02-d-fd003-v1-pilot").exists()
        assert not (evidence / "m02-d-fd003-v1-pilot.claim.json").exists()
    for accepted in (source, approved_zip):
        with pytest.raises(RuntimeError, match="Preflight blocked"):
            runner.run(accepted, "pilot", execute_authorized=True, create=True)
        assert blocked[-1] == (accepted.resolve(), state["interpreter"], "pilot", None)
        assert not (evidence / "m02-d-fd003-v1-pilot").exists()
        assert not (evidence / "m02-d-fd003-v1-pilot.claim.json").exists()
    assert len(blocked) == 2
    monkeypatch.setattr(runner, "preflight", original_preflight)


@pytest.mark.parametrize("stage,expected_type,expected_stage,message", [
    ("prepare", "ValueError", "fold_preparation", "synthetic prepare failure"),
    ("worker", "RuntimeError", "worker_execution", "synthetic worker failure"),
    ("verify_source", "ValueError", "source_verification", "synthetic source changed"),
])
def test_run_case_failures_record_fail_and_block_retry(
    stage, expected_type, expected_stage, message, tmp_path, monkeypatch,
):
    state = install_run_harness(monkeypatch, tmp_path)
    source = state["source"]
    if stage == "worker":
        def failing_worker(*args, **kwargs):
            state["worker_calls"].append({"case": args[4], "fold": args[5]})
            raise RuntimeError("synthetic worker failure")
        state["worker"] = failing_worker
    elif stage == "prepare":
        def failing_prepare(*args, **kwargs):
            raise ValueError("synthetic prepare failure")
        monkeypatch.setattr(runner, "prepare_fold", failing_prepare)
    else:
        def failing_verify(*args, **kwargs):
            raise ValueError("synthetic source changed")
        monkeypatch.setattr(runner, "verify_training_source_unchanged", failing_verify)

    with pytest.raises(RuntimeError, match="Case failed; no automatic retry"):
        runner.run(source, "pilot", execute_authorized=True, create=True)
    out, claim, _ = runner.paths("pilot")
    key = "lstm32-f1"
    assert {p.name for p in out.glob("*.json")} == {"budget.json", key + ".json"}
    assert not list(out.glob("*.pending"))
    report = json.loads((out / (key + ".json")).read_text())
    bound = {**state["base"], "phase": "pilot", "claim_sha256": legacy.byte_hash(claim)}
    assert report == {
        "status": "FAIL", "case": "lstm32", "fold": 1, "phase": "pilot",
        "error_category": "worker_or_protocol_failure", "error_type": expected_type,
        "reproducibility": bound,
        "preflight": {
            "execution_ready": True, "stop_reasons": [],
            "available_ram_bytes": 8 * 1024**3,
            "disk_free_bytes": state["disk_free"],
        },
        "failure_diagnostics": {
            "schema_version": 1,
            "stage": expected_stage,
            "stage_source": "coordinator",
            "error_type": expected_type,
            "message": message,
            "message_truncated": False,
            "worker_diagnostic": "not_applicable",
            "coordinator": {
                "stage": expected_stage,
                "error_type": expected_type,
                "message": message,
                "message_truncated": False,
            },
            "supervisor": None,
        },
    }
    ledger = json.loads((out / "budget.json").read_text())
    assert set(ledger["cases"]) == {key}
    assert ledger["cases"][key] == {
        "status": "FAIL", "reserved_seconds": 365,
        "result_sha256": legacy.byte_hash(out / (key + ".json")),
    }
    assert ledger["reserved_seconds"] == 365
    if stage == "worker":
        assert state["worker_calls"] == [{"case": "lstm32", "fold": 1}]
    elif stage == "verify_source":
        assert len(state["worker_calls"]) == 1
    else:
        assert state["worker_calls"] == []

    before = snapshot_phase(out, claim)
    with pytest.raises(FileExistsError):
        runner.run(source, "pilot", execute_authorized=True, create=True)
    assert snapshot_phase(out, claim) == before
    worker_count = len(state["worker_calls"])
    with pytest.raises(RuntimeError, match="Failed/interrupted fit blocks restart"):
        runner.run(source, "pilot", execute_authorized=True, resume=True)
    assert len(state["worker_calls"]) == worker_count
    assert snapshot_phase(out, claim) == before


@pytest.mark.parametrize("gate", ["hardware", "disk", "integrity"])
def test_run_per_case_fresh_gates_stop_and_allow_resume_of_intact_partial(
    gate, tmp_path, monkeypatch,
):
    state = install_run_harness(monkeypatch, tmp_path)
    source, config = state["source"], state["config"]
    out, claim, _ = runner.paths("pilot")
    if gate == "hardware":
        calls = {"n": 0}

        def gate_preflight(c):
            calls["n"] += 1
            if calls["n"] == 1:
                return {"execution_ready": True, "stop_reasons": []}
            return {"execution_ready": False, "stop_reasons": ["low_available_ram"]}

        monkeypatch.setattr(runner.legacy, "preflight", gate_preflight)
        expected = (RuntimeError, "Resource pressure; execution stopped")
    elif gate == "disk":
        calls = {"n": 0}

        def disk_usage(path):
            calls["n"] += 1
            free = (
                config["minimum_disk_free_bytes"] - 1
                if calls["n"] == 2
                else config["minimum_disk_free_bytes"] + 1024
            )
            return SimpleNamespace(free=free)

        monkeypatch.setattr(runner.shutil, "disk_usage", disk_usage)
        expected = (RuntimeError, "Resource pressure; execution stopped")
    else:
        calls = {"n": 0}

        def integrity(binding):
            calls["n"] += 1
            if calls["n"] == 2:
                raise ValueError("synthetic static integrity failure")

        monkeypatch.setattr(runner, "static_integrity", integrity)
        expected = (ValueError, "synthetic static integrity failure")

    with pytest.raises(expected[0], match=expected[1]):
        runner.run(source, "pilot", execute_authorized=True, create=True)
    key = "lstm32-f1"
    assert {p.name for p in out.glob("*.json")} == {"budget.json", key + ".json"}
    assert not list(out.glob("*.pending"))
    assert len(state["worker_calls"]) == 1
    assert [c["fold"] for c in state["prepare_calls"]] == [1]
    ledger = json.loads((out / "budget.json").read_text())
    assert set(ledger["cases"]) == {key}
    assert ledger["cases"][key]["status"] == "PASS"
    assert ledger["reserved_seconds"] == 365
    first_evidence = (out / (key + ".json")).read_bytes()
    first_hash = legacy.byte_hash(out / (key + ".json"))
    claim_before = claim.read_bytes()
    assert ledger["cases"][key]["result_sha256"] == first_hash

    if gate == "hardware":
        monkeypatch.setattr(
            runner.legacy, "preflight",
            lambda c: {"execution_ready": True, "stop_reasons": []},
        )
    elif gate == "disk":
        monkeypatch.setattr(
            runner.shutil, "disk_usage",
            lambda p: SimpleNamespace(free=config["minimum_disk_free_bytes"] + 1024),
        )
    else:
        monkeypatch.setattr(runner, "static_integrity", lambda binding: None)

    summary = runner.run(source, "pilot", execute_authorized=True, resume=True)
    assert summary["phase"] == "pilot" and summary["reserved_seconds"] == 855
    assert len(state["worker_calls"]) == 3
    assert [(c["case"], c["fold"]) for c in state["worker_calls"]] == [
        (case, 1) for case in runner.CASES
    ]
    assert len(state["prepare_calls"]) == 3
    assert (out / (key + ".json")).read_bytes() == first_evidence
    assert claim.read_bytes() == claim_before
    assert summary["case_result_sha256"][key] == first_hash
    ledger = json.loads((out / "budget.json").read_text())
    assert ledger["cases"][key]["result_sha256"] == first_hash
    assert set(ledger["cases"]) == {"lstm32-f1", "gru32-f1", "rf-matched-f1"}
    assert (out / "finalized.json").is_file()
    _, _, data = runner.read_phase(
        {**state["base"], "phase": "pilot"}, finalized=True,
    )
    assert set(data["cases"]) == {"lstm32-f1", "gru32-f1", "rf-matched-f1"}


@pytest.mark.parametrize("mode,expected", [
    ("missing_review", PermissionError),
    ("wrong_review", PermissionError),
    ("bad_projection", RuntimeError),
    ("corrupt_case", ValueError),
    ("corrupt_summary", ValueError),
    ("corrupt_finalized", ValueError),
    ("missing_finalized", RuntimeError),
    ("corrupt_budget", ValueError),
])
def test_run_full_blocks_missing_review_bad_projection_or_tampered_pilot(
    mode, expected, tmp_path, monkeypatch,
):
    state = install_run_harness(monkeypatch, tmp_path)
    source, base = state["source"], state["base"]
    if mode == "bad_projection":
        normal_worker = state["worker"]

        def inflated_worker(*args, **kwargs):
            result, predictions = normal_worker(*args, **kwargs)
            if result["case"] != "rf-matched":
                result["training"]["inner_fit_seconds"] = 100.0
            return result, predictions

        state["worker"] = inflated_worker

    pilot_summary = runner.run(source, "pilot", execute_authorized=True, create=True)
    assert pilot_summary["phase"] == "pilot"
    reference = runner.finalized_pilot(base)
    reviewed = reference["finalized_sha256"]
    pilot_out, pilot_claim, _ = runner.paths("pilot")
    if mode == "missing_review":
        kwargs = {}
    elif mode == "wrong_review":
        kwargs = {"reviewed_pilot": "0" * 64}
    elif mode == "corrupt_case":
        path = pilot_out / "lstm32-f1.json"
        path.write_bytes(path.read_bytes() + b"\n")
        kwargs = {"reviewed_pilot": reviewed}
    elif mode == "corrupt_summary":
        path = pilot_out / "summary.json"
        path.write_bytes(path.read_bytes() + b"\n")
        kwargs = {"reviewed_pilot": reviewed}
    elif mode == "corrupt_finalized":
        path = pilot_out / "finalized.json"
        receipt = json.loads(path.read_text())
        receipt["budget_sha256"] = "0" * 64
        path.write_text(json.dumps(receipt))
        kwargs = {"reviewed_pilot": reviewed}
    elif mode == "missing_finalized":
        (pilot_out / "finalized.json").unlink()
        kwargs = {"reviewed_pilot": reviewed}
    elif mode == "corrupt_budget":
        path = pilot_out / "budget.json"
        data = json.loads(path.read_text())
        data["binding"]["synthetic"] = False
        path.write_text(json.dumps(data))
        kwargs = {"reviewed_pilot": reviewed}
    else:
        kwargs = {"reviewed_pilot": reviewed}

    full_out, full_claim, _ = runner.paths("full")
    with pytest.raises(expected):
        runner.run(source, "full", execute_authorized=True, create=True, **kwargs)
    assert not full_out.exists() and not full_claim.exists()
    assert len(state["worker_calls"]) == 3
    assert pilot_claim.is_file()


def test_preflight_accounts_for_existing_elapsed_claim_budget_shortfall(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    config = runner.load_config()
    raw = tmp_path / "raw"
    raw.mkdir()
    base = {"synthetic": True}
    monkeypatch.setattr(runner, "base_binding", lambda interpreter: copy.deepcopy(base))
    monkeypatch.setattr(runner, "load_training_protocol", lambda source: (None, {}))
    monkeypatch.setattr(
        runner.legacy, "preflight",
        lambda c: {"execution_ready": True, "stop_reasons": []},
    )
    monkeypatch.setattr(
        runner.shutil, "disk_usage",
        lambda path: SimpleNamespace(free=config["minimum_disk_free_bytes"] + 1),
    )
    interpreter = tmp_path / "python.exe"
    interpreter.write_bytes(b"synthetic")
    out, claim, lock = runner.paths("pilot")
    with legacy.ExecutionLock(lock) as shared:
        runner.create_phase(
            {**base, "phase": "pilot"}, shared,
            clock=lambda: time.time() - 900,
        )
    report = runner.preflight(raw, interpreter=interpreter, phase="pilot")
    assert report["execution_ready"] is False
    assert "insufficient_phase_budget" in report["stop_reasons"]
    assert report["required_seconds"] == 855
    assert 290 <= report["remaining_seconds"] <= 301
    assert report["training_executed"] is False
    assert report["source_kind"] == "directory_or_none"
    assert not (out / "summary.json").exists()


def test_preflight_existing_partial_claim_uses_remaining_reservations(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    config = runner.load_config()
    raw = tmp_path / "raw"
    raw.mkdir()
    base = {"synthetic": True}
    monkeypatch.setattr(runner, "base_binding", lambda interpreter: copy.deepcopy(base))
    monkeypatch.setattr(runner, "load_training_protocol", lambda source: (None, {}))
    monkeypatch.setattr(
        runner.legacy, "preflight",
        lambda c: {"execution_ready": True, "stop_reasons": []},
    )
    monkeypatch.setattr(
        runner.shutil, "disk_usage",
        lambda path: SimpleNamespace(free=config["minimum_disk_free_bytes"] + 1),
    )
    interpreter = tmp_path / "python.exe"
    interpreter.write_bytes(b"synthetic")
    out, claim, lock = runner.paths("pilot")
    with legacy.ExecutionLock(lock) as shared:
        out, bound = runner.create_phase({**base, "phase": "pilot"}, shared)
        with runner.DLBudget(
            out, bound, execution_lock=shared, require_existing=True,
        ) as budget:
            budget.begin("lstm32-f1", 360)
            evidence = out / "lstm32-f1.json"
            legacy.atomic_json(evidence, {
                "status": "PASS", "case": "lstm32", "fold": 1,
                "reproducibility": bound,
            })
            budget.finish("lstm32-f1", "PASS", legacy.byte_hash(evidence))
    probe = Mock(return_value=probe_pass_report())
    monkeypatch.setattr(runner, "startup_probe", probe)
    report = runner.preflight(raw, interpreter=interpreter, phase="pilot")
    assert report["execution_ready"] is True
    assert report["stop_reasons"] == []
    assert report["startup_probe"] == probe.return_value
    probe.assert_called_once_with(interpreter)
    assert report["required_seconds"] == 490
    assert report["remaining_seconds"] == pytest.approx(835, abs=1)
    assert report["phase"] == "pilot"
    assert claim.is_file() and (out / "budget.json").is_file()


def test_worker_transfer_validation_failure_records_stage(tmp_path, monkeypatch):
    state = setup_phase(monkeypatch, tmp_path, phase="pilot", case="lstm32")
    monkeypatch.chdir(state.scratch)
    (state.scratch / "transfer.json").write_bytes(b"{broken")
    with pytest.raises(ValueError, match="Transfer manifest hash/size mismatch"):
        runner.worker(state.scratch, execute_authorized=True)
    record = assert_worker_error_file(state.scratch, "transfer_validation")
    assert record["error_type"] == "ValueError"
    assert "Transfer manifest hash/size mismatch" in record["message"]


def test_worker_diagnostic_write_failure_does_not_mask_original_error(tmp_path, monkeypatch):
    state = setup_phase(monkeypatch, tmp_path, phase="pilot", case="lstm32")
    monkeypatch.chdir(state.scratch)
    (state.scratch / "transfer.json").write_bytes(b"{broken")

    def fail_diagnostic_write(path, value):
        if Path(path).name == "worker-error.json":
            raise OSError("synthetic diagnostic write failure")
        return legacy.atomic_json(path, value)

    monkeypatch.setattr(runner.legacy, "atomic_json", fail_diagnostic_write)
    with pytest.raises(ValueError, match="Transfer manifest hash/size mismatch"):
        runner.worker(state.scratch, execute_authorized=True)
    assert not (state.scratch / "worker-error.json").exists()
    assert not (state.scratch / "worker-error.json.pending").exists()


def test_worker_failure_diagnostic_sanitizes_paths_secrets_and_truncates(tmp_path, monkeypatch):
    import threadpoolctl
    from sklearn import ensemble as sklearn_ensemble
    from reliabilityml import evaluation_supervisor as supervisor

    base = {"main_interpreter_sha256": legacy.byte_hash(sys.executable)}
    state = setup_phase(monkeypatch, tmp_path, phase="pilot", case="rf-matched", base=base)
    monkeypatch.chdir(state.scratch)
    config = runner.load_config()
    monkeypatch.setattr(runner, "runtime", lambda profile: dict(config[profile + "_runtime"]))
    monkeypatch.setattr(supervisor, "process_affinity", lambda: 0b1111)
    monkeypatch.setattr(
        threadpoolctl, "threadpool_info",
        lambda: [{"internal_api": "openblas", "num_threads": 4}],
    )
    monkeypatch.setattr(legacy, "_frozen", lambda: None)
    monkeypatch.setattr(legacy, "preflight", lambda c: {"execution_ready": True})

    class FailingRF:
        def __init__(self, **kwargs):
            pass

        def fit(self, X, y):
            raise RuntimeError(
                "fit failed at C:\\Users\\Secret User\\lab\\sensor rows.csv "
                "token=abc123 PASSWORD=hunter2 " + "z" * 400
            )

    monkeypatch.setattr(sklearn_ensemble, "RandomForestRegressor", FailingRF)
    with pytest.raises(RuntimeError, match="fit failed"):
        runner.worker(state.scratch, execute_authorized=True)
    record = assert_worker_error_file(state.scratch, "training")
    assert record["error_type"] == "RuntimeError"
    assert record["message_truncated"] is True
    assert len(record["message"]) == runner.MAX_ERROR_MESSAGE_CHARS
    message = record["message"]
    assert message.startswith("fit failed at <path>")
    assert "<redacted>" in message
    for leaked in ("C:\\", "Secret User", "sensor rows", "abc123", "hunter2"):
        assert leaked not in message


@pytest.mark.parametrize(
    "diagnostic_state,expected_status",
    [
        ("missing", "missing"),
        ("invalid_json", "invalid"),
        ("invalid_schema", "invalid"),
        ("oversize", "invalid"),
    ],
)
def test_run_case_worker_reads_worker_diagnostic_safely_before_cleanup(
    diagnostic_state, expected_status, tmp_path, monkeypatch,
):
    from reliabilityml import evaluation_supervisor as supervisor

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    arrays = base_arrays()
    identity = make_identity()
    binding = {"phase": "pilot"}
    out = tmp_path / "phase-out"
    out.mkdir()
    clock = Clock()
    captured = {}

    def fake_supervise(command, *, cwd, environment, timeout, threads):
        scratch = Path(cwd)
        captured["scratch"] = scratch
        if diagnostic_state == "invalid_json":
            (scratch / "worker-error.json").write_text("{broken")
        elif diagnostic_state == "invalid_schema":
            legacy.atomic_json(scratch / "worker-error.json", {
                "schema_version": 1, "status": "ERROR", "stage": "training",
                "error_type": "RuntimeError", "message": "synthetic",
                "message_truncated": False, "extra": "unexpected",
            })
        elif diagnostic_state == "oversize":
            (scratch / "worker-error.json").write_text("x" * (runner.MAX_WORKER_DIAGNOSTIC_BYTES + 1))
        return resource(
            cap=360, exit_code=1, wall_seconds=2.5, peak_job_commit_bytes=777,
            affinity_mask=15, total_job_processes=3, job_cpu_seconds=1.25,
        )

    monkeypatch.setattr(supervisor, "supervise", fake_supervise)
    with pytest.raises(RuntimeError, match="Worker deadline/resource/cleanup failure") as caught:
        with run_case_budget(out, binding, clock) as budget:
            budget.begin("lstm32-f1", 360)
            runner.run_case_worker(
                arrays, identity, {"base": True}, binding, "lstm32", 1, out,
                budget, tmp_path / "tf.exe",
            )
    assert not captured["scratch"].exists()
    assert list(out.glob("scratch-*")) == []
    diagnostics = caught.value.fd003_failure_diagnostics
    assert set(diagnostics) == runner.FAILURE_DIAGNOSTIC_FIELDS
    assert diagnostics["stage_source"] == "coordinator"
    assert diagnostics["stage"] == "supervisor_controls"
    assert diagnostics["error_type"] == "RuntimeError"
    assert diagnostics["message"] == "Worker deadline/resource/cleanup failure"
    assert diagnostics["message_truncated"] is False
    assert diagnostics["worker_diagnostic"] == expected_status
    assert diagnostics["coordinator"] == {
        "stage": "supervisor_controls",
        "error_type": "RuntimeError",
        "message": "Worker deadline/resource/cleanup failure",
        "message_truncated": False,
    }
    supervisor_summary = diagnostics["supervisor"]
    assert set(supervisor_summary) == set(runner.SUPERVISOR_FIELDS)
    assert supervisor_summary["exit_code"] == 1
    assert supervisor_summary["timed_out"] is False
    assert supervisor_summary["wall_seconds"] == 2.5
    assert supervisor_summary["timeout_seconds"] == 360
    assert supervisor_summary["peak_job_commit_bytes"] == 777
    assert supervisor_summary["allowed_logical_cpus"] == 4
    assert supervisor_summary["cpu_thread_limit"] == 4
    assert supervisor_summary["affinity_mask"] == 15
    assert supervisor_summary["total_job_processes"] == 3
    assert supervisor_summary["active_processes_after_cleanup"] == 0
    assert supervisor_summary["job_cpu_seconds"] == 1.25
    assert supervisor_summary["memory_enforcement"] == "monitoring-only"


def test_run_case_worker_prefers_sanitized_worker_diagnostic_and_supervisor_fields(
    tmp_path, monkeypatch,
):
    from reliabilityml import evaluation_supervisor as supervisor

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    arrays = base_arrays()
    identity = make_identity()
    binding = {"phase": "pilot"}
    out = tmp_path / "phase-out"
    out.mkdir()
    clock = Clock()
    captured = {}

    def fake_supervise(command, *, cwd, environment, timeout, threads):
        scratch = Path(cwd)
        captured["scratch"] = scratch
        raw_message = "DLL load failed at C:\\Users\\Secret User\\tf\\_pywrap.dll token=abc123 "
        raw_message += "z" * (runner.MAX_ERROR_MESSAGE_CHARS - len(raw_message))
        legacy.atomic_json(scratch / "worker-error.json", {
            "schema_version": 1, "status": "ERROR", "stage": "tensorflow_import",
            "error_type": "ImportError",
            "message": raw_message,
            "message_truncated": True,
        })
        return resource(
            cap=360, exit_code=1, wall_seconds=4.25,
            peak_job_commit_bytes=999999, affinity_mask=7,
            total_job_processes=4, job_cpu_seconds=2.5,
            active_processes_after_cleanup=0,
        )

    monkeypatch.setattr(supervisor, "supervise", fake_supervise)
    with pytest.raises(RuntimeError, match="Worker deadline/resource/cleanup failure") as caught:
        with run_case_budget(out, binding, clock) as budget:
            budget.begin("lstm32-f1", 360)
            runner.run_case_worker(
                arrays, identity, {"base": True}, binding, "lstm32", 1, out,
                budget, tmp_path / "tf.exe",
            )
    assert not captured["scratch"].exists()
    diagnostics = caught.value.fd003_failure_diagnostics
    assert set(diagnostics) == runner.FAILURE_DIAGNOSTIC_FIELDS
    assert diagnostics["stage"] == "tensorflow_import"
    assert diagnostics["stage_source"] == "worker"
    assert diagnostics["error_type"] == "ImportError"
    assert diagnostics["worker_diagnostic"] == "recorded"
    assert diagnostics["message_truncated"] is True
    assert len(diagnostics["message"]) <= runner.MAX_ERROR_MESSAGE_CHARS
    assert diagnostics["message"].startswith("DLL load failed at <path>")
    assert "Secret User" not in diagnostics["message"]
    assert "abc123" not in diagnostics["message"]
    assert "<redacted>" in diagnostics["message"]
    assert diagnostics["coordinator"] == {
        "stage": "supervisor_controls",
        "error_type": "RuntimeError",
        "message": "Worker deadline/resource/cleanup failure",
        "message_truncated": False,
    }
    supervisor_summary = diagnostics["supervisor"]
    assert supervisor_summary["exit_code"] == 1
    assert supervisor_summary["wall_seconds"] == 4.25
    assert supervisor_summary["peak_job_commit_bytes"] == 999999
    assert supervisor_summary["affinity_mask"] == 7
    assert supervisor_summary["total_job_processes"] == 4
    assert supervisor_summary["job_cpu_seconds"] == 2.5
    assert supervisor_summary["active_processes_after_cleanup"] == 0


def test_run_persists_worker_failure_diagnostics_before_scratch_cleanup(
    tmp_path, monkeypatch,
):
    from reliabilityml import evaluation_supervisor as supervisor

    real_run_case_worker = runner.run_case_worker
    state = install_run_harness(monkeypatch, tmp_path)
    monkeypatch.setattr(runner, "run_case_worker", real_run_case_worker)
    captured = {}

    def fake_supervise(command, *, cwd, environment, timeout, threads):
        scratch = Path(cwd)
        captured["scratch"] = scratch
        assert (scratch / "spec.json").is_file()
        assert (scratch / "transfer.json").is_file()
        raw_message = "DLL load failed C:\\Users\\Secret User\\pywrap.dll token=abc123 "
        raw_message += "z" * (runner.MAX_ERROR_MESSAGE_CHARS - len(raw_message))
        legacy.atomic_json(scratch / "worker-error.json", {
            "schema_version": 1, "status": "ERROR", "stage": "tensorflow_import",
            "error_type": "ImportError",
            "message": raw_message,
            "message_truncated": True,
        })
        return resource(
            cap=360, exit_code=1, wall_seconds=3.5,
            peak_job_commit_bytes=555, affinity_mask=15,
            total_job_processes=2, job_cpu_seconds=1.5,
        )

    monkeypatch.setattr(supervisor, "supervise", fake_supervise)
    with pytest.raises(RuntimeError, match="Case failed; no automatic retry"):
        runner.run(state["source"], "pilot", execute_authorized=True, create=True)
    out, claim, _ = runner.paths("pilot")
    assert captured["scratch"].exists() is False
    assert list(out.glob("scratch-*")) == []
    assert claim.is_file()
    report_path = out / "lstm32-f1.json"
    report = json.loads(report_path.read_text())
    assert report["status"] == "FAIL"
    assert report["error_category"] == "worker_or_protocol_failure"
    assert report["error_type"] == "RuntimeError"
    diagnostics = report["failure_diagnostics"]
    assert set(diagnostics) == runner.FAILURE_DIAGNOSTIC_FIELDS
    assert diagnostics["stage"] == "tensorflow_import"
    assert diagnostics["stage_source"] == "worker"
    assert diagnostics["error_type"] == "ImportError"
    assert diagnostics["worker_diagnostic"] == "recorded"
    assert diagnostics["message_truncated"] is True
    assert len(diagnostics["message"]) <= runner.MAX_ERROR_MESSAGE_CHARS
    assert diagnostics["message"].startswith("DLL load failed <path>")
    assert "Secret User" not in report_path.read_text()
    assert "abc123" not in report_path.read_text()
    assert diagnostics["supervisor"]["exit_code"] == 1
    assert diagnostics["supervisor"]["wall_seconds"] == 3.5
    assert diagnostics["supervisor"]["peak_job_commit_bytes"] == 555
    assert diagnostics["supervisor"]["active_processes_after_cleanup"] == 0
    assert len(json.dumps(diagnostics)) <= 4096


def test_startup_probe_child_imports_cpu_tensorflow_and_rechecks_resources(
    tmp_path, monkeypatch,
):
    config = runner.load_config()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr(runner, "runtime", lambda profile: dict(config[profile + "_runtime"]))
    monkeypatch.setattr(
        runner.shutil, "disk_usage",
        lambda path: SimpleNamespace(free=config["minimum_disk_free_bytes"] + 1024),
    )
    tf, calls = make_probe_tf()
    output = tmp_path / "probe-result.json"
    rc = runner.startup_probe_child(
        output, tf_module=tf,
        preflight_func=lambda c: valid_probe_hardware(c),
    )
    assert rc == 0
    payload = json.loads(output.read_text())
    assert payload == probe_payload(config)
    assert set(payload) == runner.PROBE_RESULT_FIELDS
    assert payload["status"] == "PASS" and payload["failure"] is None
    assert payload["post_import"] == valid_post_import(config)
    assert payload["post_import"]["available_ram_bytes"] == config["minimum_available_ram_bytes"]
    calls["set_visible"].assert_called_once_with([], "GPU")
    calls["set_intra"].assert_called_once_with(4)
    calls["set_inter"].assert_called_once_with(1)
    calls["determinism"].assert_called_once_with()
    assert calls["get_visible"].call_count == 2
    assert all(call.args == ("GPU",) for call in calls["get_visible"].call_args_list)
    assert not (tmp_path / "probe-result.json.pending").exists()


@pytest.mark.parametrize(
    "mode,expected_reason",
    [
        ("ram_low", "probe_post_import_low_available_ram"),
        ("cpu_unknown", "probe_post_import_cpu_pressure_or_unknown"),
        ("memory_high", "probe_post_import_memory_pressure"),
        ("cpus_zero", "probe_post_import_no_available_cpu"),
        ("disk_low", "probe_post_import_insufficient_disk"),
        ("preflight_blocked", "probe_post_import_preflight_blocked"),
        ("invalid_readings", "probe_post_import_invalid_readings"),
    ],
)
def test_startup_probe_child_post_import_reading_gates_fail_closed(
    mode, expected_reason, tmp_path, monkeypatch,
):
    config = runner.load_config()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr(runner, "runtime", lambda profile: dict(config[profile + "_runtime"]))
    disk_free = config["minimum_disk_free_bytes"] + 1024
    if mode == "disk_low":
        disk_free = config["minimum_disk_free_bytes"] - 1
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda path: SimpleNamespace(free=disk_free))
    hardware = valid_probe_hardware(config)
    if mode == "ram_low":
        hardware["available_ram_bytes"] = config["minimum_available_ram_bytes"] - 1
    elif mode == "cpu_unknown":
        hardware["cpu_busy_percent"] = None
    elif mode == "memory_high":
        hardware["memory_load_percent"] = config["maximum_memory_load_percent"]
    elif mode == "cpus_zero":
        hardware["available_logical_cpus"] = 0
    elif mode == "preflight_blocked":
        hardware.update(execution_ready=False, stop_reasons=["low_available_ram"])
    elif mode == "invalid_readings":
        hardware["available_ram_bytes"] = "not-a-number"
    tf, _ = make_probe_tf()
    output = tmp_path / "probe-result.json"
    rc = runner.startup_probe_child(
        output, tf_module=tf, preflight_func=lambda c: dict(hardware),
    )
    assert rc == 1
    payload = json.loads(output.read_text())
    assert set(payload) == runner.PROBE_RESULT_FIELDS
    assert payload["status"] == "FAIL"
    assert payload["cpu_build"] is None and payload["visible_gpu_count"] is None
    assert payload["tensorflow_runtime"] is None
    assert payload["failure"]["stage"] == "post_import_resources"
    assert payload["failure"]["error_type"] == "RuntimeError"
    assert expected_reason in payload["failure"]["message"]
    assert isinstance(payload["post_import"], dict)
    assert payload["post_import"]["report_ready"] is (hardware["execution_ready"] is True)
    if mode == "memory_high":
        assert payload["post_import"]["memory_load_percent"] == config["maximum_memory_load_percent"]
    if mode == "ram_low":
        assert payload["post_import"]["available_ram_bytes"] == config["minimum_available_ram_bytes"] - 1
    assert not (tmp_path / "probe-result.json.pending").exists()


@pytest.mark.parametrize(
    "mode,expected_stage,expected_type",
    [
        ("gpu_env", "tensorflow_import", "RuntimeError"),
        ("cuda_build", "gpu_isolation", "RuntimeError"),
        ("visible_gpu", "gpu_isolation", "RuntimeError"),
        ("invalid_report", "post_import_resources", "RuntimeError"),
        ("import_failure", "tensorflow_import", "ModuleNotFoundError"),
        ("sanitized_failure", "post_import_resources", "RuntimeError"),
    ],
)
def test_startup_probe_child_import_isolation_and_invalid_reports_fail_closed(
    mode, expected_stage, expected_type, tmp_path, monkeypatch,
):
    config = runner.load_config()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0" if mode == "gpu_env" else "-1")
    monkeypatch.setattr(runner, "runtime", lambda profile: dict(config[profile + "_runtime"]))
    monkeypatch.setattr(
        runner.shutil, "disk_usage",
        lambda path: SimpleNamespace(free=config["minimum_disk_free_bytes"] + 1024),
    )
    output = tmp_path / "probe-result.json"
    calls = None
    if mode == "import_failure":
        monkeypatch.setitem(sys.modules, "tensorflow", None)
        rc = runner.startup_probe_child(output)
    else:
        tf, calls = make_probe_tf(
            cuda_build=(mode == "cuda_build"),
            visible_gpu=("GPU:0",) if mode == "visible_gpu" else (),
        )
        preflight_func = lambda c: valid_probe_hardware(c)
        if mode == "invalid_report":
            preflight_func = lambda c: None
        elif mode == "sanitized_failure":
            def preflight_func(c):
                raise RuntimeError(
                    "probe read failed at C:\\Users\\Secret User\\hw.py token=abc123 "
                    + "z" * 400
                )
        rc = runner.startup_probe_child(
            output, tf_module=tf, preflight_func=preflight_func,
        )
    assert rc == 1
    payload = json.loads(output.read_text())
    assert payload["status"] == "FAIL"
    assert payload["failure"]["stage"] == expected_stage
    if mode == "import_failure":
        assert payload["failure"]["error_type"] in ("ModuleNotFoundError", "ImportError")
        assert "tensorflow" in payload["failure"]["message"]
    else:
        assert payload["failure"]["error_type"] == expected_type
    if mode == "gpu_env":
        assert "GPU must be disabled before TensorFlow import" in payload["failure"]["message"]
        calls["set_visible"].assert_not_called()
    elif mode == "cuda_build":
        assert "CPU-only TensorFlow build required" in payload["failure"]["message"]
        calls["set_visible"].assert_not_called()
    elif mode == "visible_gpu":
        assert "Unexpected GPU visibility" in payload["failure"]["message"]
        calls["set_visible"].assert_called_once_with([], "GPU")
        calls["get_visible"].assert_called_once_with("GPU")
    elif mode == "invalid_report":
        assert "Invalid post-import hardware report" in payload["failure"]["message"]
        assert payload["post_import"] is None
    elif mode == "sanitized_failure":
        assert payload["failure"]["message_truncated"] is True
        message = payload["failure"]["message"]
        assert len(message) <= runner.MAX_ERROR_MESSAGE_CHARS
        assert message.startswith("probe read failed at <path>")
        assert "Secret User" not in message and "abc123" not in message
        assert "C:\\" not in message
        assert payload["post_import"] is None
    assert not (tmp_path / "probe-result.json.pending").exists()


def test_startup_probe_runs_supervised_cpu_isolation_with_bounded_timeout(
    tmp_path, monkeypatch,
):
    from reliabilityml import evaluation_supervisor as supervisor

    config = runner.load_config()
    seen = {}

    def fake_supervise(command, *, cwd, environment, timeout, threads):
        seen.update(
            command=command, cwd=Path(cwd), environment=dict(environment),
            timeout=timeout, threads=threads,
        )
        assert Path(cwd).is_dir()
        legacy.atomic_json(Path(cwd) / "probe-result.json", probe_payload(config))
        return resource(
            cap=timeout, wall_seconds=1.5, affinity_mask=15,
            total_job_processes=2, job_cpu_seconds=0.5,
        )

    monkeypatch.setattr(supervisor, "supervise", fake_supervise)
    interpreter = tmp_path / "python.exe"
    result = runner.startup_probe(interpreter)
    assert result["status"] == "PASS" and result["execution_ready"] is True
    assert result["executed"] is True and result["stop_reasons"] == []
    assert result["timeout_seconds"] == runner.PROBE_TIMEOUT_SECONDS
    assert result["post_import"] == valid_post_import(config)
    assert result["failure"] is None
    assert seen["timeout"] == runner.PROBE_TIMEOUT_SECONDS
    assert seen["threads"] == 4
    assert seen["command"][0] == str(interpreter)
    assert seen["command"][1:3] == ["-B", "-c"]
    assert "startup_probe_child" in seen["command"][3]
    assert seen["command"][4] == str(seen["cwd"] / "probe-result.json")
    assert not seen["cwd"].exists()
    env = seen["environment"]
    assert env["CUDA_VISIBLE_DEVICES"] == env["HIP_VISIBLE_DEVICES"] == env["ROCR_VISIBLE_DEVICES"] == "-1"
    assert env["TF_NUM_INTRAOP_THREADS"] == "4" and env["TF_NUM_INTEROP_THREADS"] == "1"
    assert env["TF_DETERMINISTIC_OPS"] == "1" and env["PYTHONHASHSEED"] == "42"
    assert env["OMP_NUM_THREADS"] == env["OPENBLAS_NUM_THREADS"] == "4"
    assert env["TEMP"] == str(seen["cwd"]) and env["TMP"] == str(seen["cwd"])
    assert env["PYTHONPATH"] == str(runner.ROOT / "src")
    resources = result["resources"]
    assert set(resources) == set(runner.SUPERVISOR_FIELDS)
    assert resources["exit_code"] == 0 and resources["timed_out"] is False
    assert resources["wall_seconds"] == 1.5
    assert resources["timeout_seconds"] == runner.PROBE_TIMEOUT_SECONDS
    assert resources["peak_job_commit_bytes"] == 123456
    assert resources["allowed_logical_cpus"] == 4
    assert resources["cpu_thread_limit"] == 4
    assert resources["affinity_mask"] == 15
    assert resources["total_job_processes"] == 2
    assert resources["active_processes_after_cleanup"] == 0
    assert resources["job_cpu_seconds"] == 0.5
    assert resources["memory_enforcement"] == "monitoring-only"


@pytest.mark.parametrize(
    "mode",
    ["child_fail", "timeout", "exit_code", "invalid_result", "descendants", "post_import_low_ram"],
)
def test_startup_probe_failures_fail_closed_and_preserve_supervisor_fields(
    mode, tmp_path, monkeypatch,
):
    from reliabilityml import evaluation_supervisor as supervisor

    config = runner.load_config()
    seen = {}
    child_failure = {
        "stage": "tensorflow_import", "error_type": "ImportError",
        "message": "DLL load failed", "message_truncated": False,
    }

    def fake_supervise(command, *, cwd, environment, timeout, threads):
        seen["cwd"] = Path(cwd)
        path = Path(cwd) / "probe-result.json"
        if mode == "child_fail":
            legacy.atomic_json(path, probe_payload(
                config, status="FAIL", failure=child_failure,
                post_import=valid_post_import(config),
            ))
            return resource(cap=timeout, exit_code=1)
        if mode == "invalid_result":
            payload = probe_payload(config)
            payload["extra"] = "unverified"
            legacy.atomic_json(path, payload)
            return resource(cap=timeout)
        if mode == "descendants":
            legacy.atomic_json(path, probe_payload(config))
            return resource(cap=timeout, active_processes_after_cleanup=1)
        if mode == "post_import_low_ram":
            low = valid_post_import(config)
            low["available_ram_bytes"] = config["minimum_available_ram_bytes"] - 1
            legacy.atomic_json(path, probe_payload(config, post_import=low))
            return resource(cap=timeout)
        if mode == "timeout":
            return resource(
                cap=timeout, timed_out=True, exit_code=259, wall_seconds=60.1,
            )
        return resource(cap=timeout, exit_code=2)

    monkeypatch.setattr(supervisor, "supervise", fake_supervise)
    result = runner.startup_probe(tmp_path / "python.exe")
    assert not seen["cwd"].exists()
    assert result["status"] == "FAIL" and result["execution_ready"] is False
    assert result["resources"]["timeout_seconds"] == runner.PROBE_TIMEOUT_SECONDS
    if mode == "child_fail":
        assert "tensorflow_startup_probe_failed" in result["stop_reasons"]
        assert "tensorflow_startup_probe_exit_code" in result["stop_reasons"]
        assert result["failure"] == child_failure
        assert result["resources"]["exit_code"] == 1
        assert result["post_import"] == valid_post_import(config)
    elif mode == "timeout":
        assert "tensorflow_startup_probe_timeout" in result["stop_reasons"]
        assert "tensorflow_startup_probe_diagnostics_missing" in result["stop_reasons"]
        assert result["failure"]["stage"] == "probe_controls"
        assert result["failure"]["error_type"] == "RuntimeError"
        assert "Worker" not in result["failure"]["message"]
        assert result["resources"]["timed_out"] is True
        assert result["resources"]["exit_code"] == 259
        assert result["resources"]["wall_seconds"] == 60.1
    elif mode == "exit_code":
        assert "tensorflow_startup_probe_exit_code" in result["stop_reasons"]
        assert "tensorflow_startup_probe_diagnostics_missing" in result["stop_reasons"]
        assert result["failure"]["stage"] == "probe_controls"
        assert result["resources"]["exit_code"] == 2
    elif mode == "invalid_result":
        assert "tensorflow_startup_probe_diagnostics_invalid" in result["stop_reasons"]
        assert result["failure"]["stage"] == "probe_result"
        assert result["failure"]["error_type"] == "RuntimeError"
        assert result["failure"]["message"] == "Startup probe result invalid"
        assert result["resources"]["exit_code"] == 0
    elif mode == "descendants":
        assert "tensorflow_startup_probe_descendants_active" in result["stop_reasons"]
        assert result["failure"]["stage"] == "probe_controls"
        assert result["resources"]["active_processes_after_cleanup"] == 1
    else:
        assert "probe_post_import_low_available_ram" in result["stop_reasons"]
        assert result["failure"]["stage"] == "post_import_resources"
        assert result["failure"]["error_type"] == "RuntimeError"
        assert result["post_import"]["available_ram_bytes"] == (
            config["minimum_available_ram_bytes"] - 1
        )


def test_startup_probe_supervisor_exception_is_sanitized(tmp_path, monkeypatch):
    from reliabilityml import evaluation_supervisor as supervisor

    seen = {}

    def failing_supervise(command, *, cwd, environment, timeout, threads):
        seen["cwd"] = Path(cwd)
        raise RuntimeError(
            "launch failed C:\\Users\\Secret User\\bin\\python.exe token=abc123 " + "z" * 400
        )

    monkeypatch.setattr(supervisor, "supervise", failing_supervise)
    result = runner.startup_probe(tmp_path / "python.exe")
    assert not seen["cwd"].exists()
    assert result["status"] == "FAIL" and result["execution_ready"] is False
    assert result["stop_reasons"] == ["tensorflow_startup_probe_failed"]
    assert result["resources"] is None and result["post_import"] is None
    assert result["failure"]["stage"] == "probe_controls"
    assert result["failure"]["error_type"] == "RuntimeError"
    assert result["failure"]["message_truncated"] is True
    message = result["failure"]["message"]
    assert len(message) <= runner.MAX_ERROR_MESSAGE_CHARS
    assert message.startswith("launch failed <path>")
    assert "C:\\" not in message and "Secret User" not in message and "abc123" not in message


def test_startup_probe_cleanup_failure_fails_closed(tmp_path, monkeypatch):
    from reliabilityml import evaluation_supervisor as supervisor

    config = runner.load_config()
    real_td = tempfile.TemporaryDirectory
    created = {}

    class BadCleanupDirectory:
        def __init__(self, *args, **kwargs):
            self.inner = real_td(*args, **kwargs)
            self.name = self.inner.name
            created["inner"] = self.inner

        def cleanup(self):
            raise OSError("cleanup failed at C:\\Users\\Secret User\\probe\\scratch token=abc123")

    monkeypatch.setattr(runner.tempfile, "TemporaryDirectory", BadCleanupDirectory)
    monkeypatch.setattr(
        supervisor, "supervise",
        lambda command, *, cwd, environment, timeout, threads: (
            legacy.atomic_json(Path(cwd) / "probe-result.json", probe_payload(config))
            or resource(cap=timeout)
        ),
    )
    try:
        result = runner.startup_probe(tmp_path / "python.exe")
    finally:
        created["inner"].cleanup()
    assert result["status"] == "FAIL" and result["execution_ready"] is False
    assert "tensorflow_startup_probe_cleanup_failed" in result["stop_reasons"]
    assert result["failure"]["stage"] == "probe_cleanup"
    assert result["failure"]["error_type"] == "OSError"
    message = result["failure"]["message"]
    assert "C:\\" not in message and "Secret User" not in message and "abc123" not in message
    assert len(message) <= runner.MAX_ERROR_MESSAGE_CHARS


def install_attempt_1_anchors(root):
    """Copy immutable Attempt 1 audit bytes into an isolated synthetic root."""
    source = Path(__file__).resolve().parents[1] / "evidence"
    evidence = Path(root) / "evidence"
    out = evidence / runner.ATTEMPT_1_DIRECTORY
    out.mkdir(parents=True, exist_ok=True)
    for relative in (
        runner.ATTEMPT_1_CLAIM,
        runner.ATTEMPT_1_DIRECTORY + "/budget.json",
        runner.ATTEMPT_1_DIRECTORY + "/lstm32-f1.json",
    ):
        (evidence / relative).write_bytes((source / relative).read_bytes())
    return out, evidence / runner.ATTEMPT_1_CLAIM


@pytest.mark.local_evidence
def test_attempt_1_reference_verifies_raw_bytes_and_exact_file_set(tmp_path, monkeypatch):
    expected = {
        "namespace": runner.ATTEMPT_1_DIRECTORY,
        "claim_sha256": "37b34351c97a73e7aa1fce6527f4111cd86a0a7ad48af44b5bb78883b0ce3ebd",
        "budget_sha256": "6cf4b3766194b459e337c490dc6dc5652835a7f90826f6a58056b64a45fc62e4",
        "failure_sha256": "26572391f70d66bd1636a76fddd42aad90ef80d599f5253b3953aef9aa901e5f",
        "file_sha256": {
            "budget.json": "6cf4b3766194b459e337c490dc6dc5652835a7f90826f6a58056b64a45fc62e4",
            "lstm32-f1.json": "26572391f70d66bd1636a76fddd42aad90ef80d599f5253b3953aef9aa901e5f",
        },
    }
    assert runner.ATTEMPT_1_CLAIM_SHA256 == expected["claim_sha256"]
    assert runner.ATTEMPT_1_FILE_SHA256 == expected["file_sha256"]
    assert runner.verify_attempt_1_reference() == expected

    out, claim = install_attempt_1_anchors(tmp_path)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    assert runner.verify_attempt_1_reference() == expected
    original_claim = claim.read_bytes()
    original_budget = (out / "budget.json").read_bytes()
    original_failure = (out / "lstm32-f1.json").read_bytes()

    extra = out / "extra.json"
    extra.write_text("{}")
    with pytest.raises(ValueError, match="file set changed"):
        runner.verify_attempt_1_reference()
    extra.unlink()

    (out / "budget.json").unlink()
    with pytest.raises(ValueError, match="file set changed"):
        runner.verify_attempt_1_reference()
    (out / "budget.json").write_bytes(original_budget)

    claim.write_bytes(original_claim + b"\n")
    with pytest.raises(ValueError, match="claim byte integrity mismatch"):
        runner.verify_attempt_1_reference()
    claim.write_bytes(original_claim)

    (out / "budget.json").write_bytes(original_budget + b" ")
    with pytest.raises(ValueError, match="byte integrity mismatch"):
        runner.verify_attempt_1_reference()
    (out / "budget.json").write_bytes(original_budget)

    (out / "lstm32-f1.json").write_bytes(original_failure + b" ")
    with pytest.raises(ValueError, match="byte integrity mismatch"):
        runner.verify_attempt_1_reference()
    (out / "lstm32-f1.json").write_bytes(original_failure)

    assert runner.verify_attempt_1_reference() == expected
    assert claim.read_bytes() == original_claim
    assert (out / "budget.json").read_bytes() == original_budget
    assert (out / "lstm32-f1.json").read_bytes() == original_failure


@pytest.mark.local_evidence
def test_attempt_2_namespace_binding_claim_and_shared_lock(tmp_path, monkeypatch):
    out1, claim1 = install_attempt_1_anchors(tmp_path)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    reference = runner.verify_attempt_1_reference()
    base = {"synthetic": True}
    one_out, one_claim, one_lock = runner.paths("pilot")
    two_out, two_claim, two_lock = runner.paths("pilot", attempt_id="attempt-2")
    full_out, full_claim, full_lock = runner.paths("full")

    assert two_out == tmp_path / "evidence/m02-d-fd003-v1-pilot-attempt-2"
    assert two_claim == tmp_path / "evidence/m02-d-fd003-v1-pilot-attempt-2.claim.json"
    assert two_out.name == runner.ATTEMPT_2_DIRECTORY
    assert one_lock == two_lock == full_lock == tmp_path / "evidence/m02-b-execution.lock"
    assert two_out != one_out and two_out != full_out
    assert two_claim != one_claim and two_claim != full_claim

    with pytest.raises(ValueError, match="limited to the pilot phase"):
        runner.paths("full", "attempt-2")
    for invalid in ("attempt-1", "attempt-4"):
        with pytest.raises(ValueError, match="Only separately authorized attempt-2"):
            runner.paths("pilot", invalid)
    with pytest.raises(ValueError, match="limited to the pilot phase"):
        runner.phase_binding(base, "full", attempt_id="attempt-2")

    binding = runner.phase_binding(base, "pilot", attempt_id="attempt-2")
    assert binding == {
        **base, "phase": "pilot", "attempt_id": "attempt-2",
        "attempt_1_reference": reference,
    }
    assert base == {"synthetic": True}
    attempt1_before = snapshot_phase(out1, claim1)

    other = legacy.ExecutionLock(tmp_path / "other.lock")
    with legacy.ExecutionLock(two_lock) as shared:
        with pytest.raises(RuntimeError, match="Held global execution lock required"):
            runner.create_phase(binding, other, clock=lambda: 1000.0)
        assert not two_out.exists() and not two_claim.exists()
        created, bound = runner.create_phase(binding, shared, clock=lambda: 1000.0)
        assert created == two_out
        assert bound == {**binding, "claim_sha256": legacy.byte_hash(two_claim)}
        assert json.loads(two_claim.read_text()) == {
            "version": 1, "phase": "pilot", "started": 1000.0,
            "budget_seconds": 1200, "binding": binding,
        }
        ledger = json.loads((two_out / "budget.json").read_text())
        assert ledger == {
            "version": 1, "binding": bound, "started": 1000.0,
            "last_seen": 1000.0, "reserved_seconds": 0, "cases": {},
        }
        assert {path.name for path in two_out.iterdir()} == {"budget.json"}
        before = snapshot_phase(two_out, two_claim)
        with pytest.raises(FileExistsError):
            runner.create_phase(binding, shared, clock=lambda: 2000.0)
        assert snapshot_phase(two_out, two_claim) == before
        assert runner.read_phase(binding, clock=lambda: 1000.0) == (
            two_out, bound, ledger,
        )

    assert snapshot_phase(out1, claim1) == attempt1_before
    assert not full_out.exists() and not full_claim.exists()


@pytest.mark.local_evidence
def test_attempt_2_read_phase_fails_closed_for_corrupt_expired_interrupted_and_changed_anchor(
    tmp_path, monkeypatch,
):
    out1, _ = install_attempt_1_anchors(tmp_path)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    base = {"synthetic": True}
    binding = runner.phase_binding(base, "pilot", attempt_id="attempt-2")
    out, claim, lock = runner.paths("pilot", "attempt-2")
    clock = Clock()
    clock.now = 1000.0

    with legacy.ExecutionLock(lock) as shared:
        out, bound = runner.create_phase(binding, shared, clock=clock.wall)
        assert runner.read_phase(binding, clock=lambda: 1000.0)[0] == out
        snapshot = snapshot_phase(out, claim)
        with pytest.raises(FileExistsError):
            runner.create_phase(binding, shared, clock=lambda: 2000.0)
        assert snapshot_phase(out, claim) == snapshot

        with pytest.raises(ValueError, match="Attempt 1 audit reference changed"):
            runner.read_phase({
                **binding,
                "attempt_1_reference": {
                    **binding["attempt_1_reference"], "claim_sha256": "0" * 64,
                },
            }, clock=lambda: 1000.0)
        with pytest.raises(ValueError):
            runner.read_phase({**binding, "phase": "full"}, clock=lambda: 1000.0)

        anchor_budget = out1 / "budget.json"
        original_anchor = anchor_budget.read_bytes()
        anchor_budget.write_bytes(original_anchor + b" ")
        with pytest.raises(ValueError, match="Attempt 1 evidence byte integrity mismatch"):
            runner.read_phase(binding, clock=lambda: 1000.0)
        anchor_budget.write_bytes(original_anchor)

        original_claim = claim.read_bytes()
        claim.write_bytes(original_claim + b" ")
        with pytest.raises(ValueError, match="Ledger/claim mismatch"):
            runner.read_phase(binding, clock=lambda: 1000.0)
        claim.write_bytes(original_claim)

        ledger_path = out / "budget.json"
        original_ledger = ledger_path.read_bytes()
        ledger_path.write_text("{broken")
        with pytest.raises(ValueError):
            runner.read_phase(binding, clock=lambda: 1000.0)
        ledger_path.write_bytes(original_ledger)

        pending = out / "budget.json.pending"
        pending.write_text("partial")
        with pytest.raises(RuntimeError, match="Missing/incomplete phase state"):
            runner.read_phase(binding, clock=lambda: 1000.0)
        pending.unlink()

        with pytest.raises(RuntimeError, match="Phase expired or clock invalid"):
            runner.read_phase(binding, clock=lambda: 2200.0)
        with pytest.raises(RuntimeError, match="Phase expired or clock invalid"):
            runner.read_phase(binding, clock=lambda: 999.0)

        with runner.DLBudget(
            out, bound, execution_lock=shared, require_existing=True,
            clock=clock.wall, monotonic=clock.monotonic,
        ) as budget:
            budget.begin("lstm32-f1", 360)
            with pytest.raises(RuntimeError, match="Failed/interrupted fit blocks restart"):
                runner.read_phase(binding, clock=lambda: 1000.0)
            active = runner.read_phase(
                binding, worker_key="lstm32-f1", clock=lambda: 1000.0,
            )
            assert active[0] == out
            assert active[2]["cases"]["lstm32-f1"]["status"] == "RUNNING"
            budget.finish("lstm32-f1", "FAIL", "b" * 64)
        for worker_key in (None, "lstm32-f1"):
            with pytest.raises(RuntimeError, match="Failed/interrupted fit blocks restart"):
                runner.read_phase(binding, worker_key=worker_key, clock=lambda: 1000.0)


@pytest.mark.local_evidence
def test_run_attempt_2_pilot_is_isolated_bound_and_does_not_unlock_full(
    tmp_path, monkeypatch,
):
    state = install_run_harness(monkeypatch, tmp_path)
    out1, claim1 = install_attempt_1_anchors(tmp_path)
    source, base, config = state["source"], state["base"], state["config"]
    reference = runner.verify_attempt_1_reference()
    attempt1_before = snapshot_phase(out1, claim1)
    two_out, two_claim, _ = runner.paths("pilot", attempt_id="attempt-2")
    full_out, full_claim, _ = runner.paths("full")

    summary = runner.run(
        source, "pilot", execute_authorized=True, create=True, attempt_id="attempt-2",
    )
    expected_binding = {
        **base, "phase": "pilot", "attempt_id": "attempt-2",
        "attempt_1_reference": reference,
    }
    expected_bound = {**expected_binding, "claim_sha256": legacy.byte_hash(two_claim)}
    keys = {f"{case}-f1" for case in runner.CASES}
    assert summary["phase"] == "pilot" and summary["attempt_id"] == "attempt-2"
    assert summary["ranking"] is None
    assert summary["use"] == config["pilot_use"]
    assert summary["evaluation_scope"] == config["evaluation_scope"]
    assert summary["case_count"] == len(runner.CASES)
    assert summary["full_requires_separate_approval_and_resource_review"] is True
    assert summary["reserved_seconds"] == 855
    assert 0 < summary["remaining_at_summary_seconds"] <= 1200
    assert summary["reproducibility"] == expected_bound
    assert set(summary["pilot_result_sha256"]) == keys
    assert set(summary["case_result_sha256"]) == keys
    for key in keys:
        assert summary["case_result_sha256"][key] == legacy.byte_hash(
            two_out / (key + ".json")
        )
        report = json.loads((two_out / (key + ".json")).read_text())
        assert report["status"] == "PASS" and report["phase"] == "pilot"
        assert report["reproducibility"] == expected_bound
    assert {path.name for path in two_out.glob("*.json")} == {
        "budget.json", "summary.json", "finalized.json",
        *(key + ".json" for key in keys),
    }
    assert not list(two_out.glob("*.pending"))
    claim_data = json.loads(two_claim.read_text())
    assert claim_data == {
        "version": 1, "phase": "pilot", "started": claim_data["started"],
        "budget_seconds": 1200, "binding": expected_binding,
    }
    assert json.loads((two_out / "summary.json").read_text()) == summary
    assert snapshot_phase(out1, claim1) == attempt1_before
    assert {path.name for path in out1.iterdir()} == set(runner.ATTEMPT_1_FILE_SHA256)
    assert [call["case"] for call in state["worker_calls"]] == list(runner.CASES)
    for call in state["worker_calls"]:
        assert call["fold"] == 1 and call["binding"] == expected_bound
        assert call["reviewed_pilot"] is None
    assert state["preflight_calls"] == [{
        "raw_dir": source.resolve(), "interpreter": state["interpreter"],
        "phase": "pilot", "reviewed_pilot": None, "attempt_id": "attempt-2",
    }]
    read_out, _, data = runner.read_phase(expected_binding, finalized=True)
    assert read_out == two_out and set(data["cases"]) == keys

    two_before = snapshot_phase(two_out, two_claim)
    with pytest.raises(FileExistsError):
        runner.run(
            source, "pilot", execute_authorized=True, create=True,
            attempt_id="attempt-2",
        )
    assert snapshot_phase(two_out, two_claim) == two_before
    assert len(state["worker_calls"]) == 3

    with pytest.raises(ValueError, match="Attempt 2 is limited to the pilot phase"):
        runner.run(
            source, "full", execute_authorized=True, create=True,
            attempt_id="attempt-2",
        )
    assert not full_out.exists() and not full_claim.exists()
    with pytest.raises((ValueError, RuntimeError)):
        runner.run(
            source, "full", execute_authorized=True, create=True,
            reviewed_pilot=legacy.byte_hash(two_out / "finalized.json"),
        )
    assert not full_out.exists() and not full_claim.exists()
    assert len(state["worker_calls"]) == 3
    assert snapshot_phase(two_out, two_claim) == two_before
    assert snapshot_phase(out1, claim1) == attempt1_before


def test_run_case_worker_attempt_2_propagates_attempt_id_in_spec_only(tmp_path, monkeypatch):
    from reliabilityml import evaluation_supervisor as supervisor

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    arrays = base_arrays()
    identity = make_identity()
    base = {"base": True}
    binding = {"phase": "pilot", "attempt_id": "attempt-2", "synthetic": True}
    out = tmp_path / "phase-out"
    out.mkdir()
    clock = Clock()
    interpreter = tmp_path / "tf-python.exe"
    captured = {}

    def fake_supervise(command, *, cwd, environment, timeout, threads):
        scratch = Path(cwd)
        captured["spec"] = json.loads((scratch / "spec.json").read_text())
        write_fake_worker_output(scratch, "pilot", "lstm32", 1, None)
        return resource(cap=360)

    monkeypatch.setattr(supervisor, "supervise", fake_supervise)
    key = "lstm32-f1"
    with runner.DLBudget(
        out, binding, clock=clock.wall, monotonic=clock.monotonic,
    ) as budget:
        budget.begin(key, 360)
        result, predictions = runner.run_case_worker(
            arrays, identity, base, binding, "lstm32", 1, out, budget,
            interpreter, reviewed_pilot={"reviewed": True},
        )
        digest = budget.data["cases"][key]["transfer_sha256"]
    assert captured["spec"] == {
        "base_binding": base, "phase": "pilot", "key": key,
        "transfer_sha256": digest, "reviewed_pilot": {"reviewed": True},
        "attempt_id": "attempt-2",
    }
    assert result["status"] == "PASS" and predictions is None
    assert list(out.glob("scratch-*")) == []


@pytest.mark.local_evidence
def test_worker_attempt_2_uses_attempt_id_and_bound_reference(tmp_path, monkeypatch):
    install_attempt_1_anchors(tmp_path)
    base = {"tensorflow_interpreter_sha256": legacy.byte_hash(sys.executable)}
    state = setup_phase(
        monkeypatch, tmp_path, phase="pilot", case="lstm32", base=base,
        attempt_id="attempt-2",
    )
    original_binding = runner.phase_binding
    calls = []

    def spy(binding, phase, reviewed=None, attempt_id=None):
        calls.append(attempt_id)
        if attempt_id is None:
            return original_binding(binding, phase, reviewed)
        return original_binding(binding, phase, reviewed, attempt_id=attempt_id)

    monkeypatch.setattr(runner, "phase_binding", spy)
    monkeypatch.chdir(state.scratch)
    (state.scratch / "transfer.json").write_bytes(b"{broken")
    with pytest.raises(ValueError, match="Transfer manifest hash/size mismatch"):
        runner.worker(state.scratch, execute_authorized=True)
    assert calls == ["attempt-2"]
    assert_worker_error_file(state.scratch, "transfer_validation")
    assert state.binding["attempt_id"] == "attempt-2"
    assert state.binding["attempt_1_reference"] == state.attempt_1_reference
    assert state.attempt_1_reference == runner.verify_attempt_1_reference()


def test_startup_probe_only_passes_cpu_and_ram_gates_read_only(tmp_path, monkeypatch):
    config = runner.load_config()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    raw = tmp_path / "raw"
    raw.mkdir()
    interpreter = tmp_path / "python.exe"
    interpreter.write_bytes(b"synthetic")
    hardware = valid_probe_hardware(
        config,
        available_ram_bytes=config["minimum_available_ram_bytes"] + 4096,
        memory_load_percent=10.0, cpu_busy_percent=5.0,
        available_logical_cpus=4, gpu_used=False,
    )
    base_calls, protocol_calls = [], []
    monkeypatch.setattr(
        runner, "base_binding",
        lambda interp: base_calls.append(interp) or {"synthetic": True},
    )
    monkeypatch.setattr(
        runner, "load_training_protocol",
        lambda source: protocol_calls.append(Path(source)) or (None, {}),
    )
    monkeypatch.setattr(runner.legacy, "preflight", lambda c: copy.deepcopy(hardware))
    disk_free = config["minimum_disk_free_bytes"] + 1024
    monkeypatch.setattr(
        runner.shutil, "disk_usage", lambda path: SimpleNamespace(free=disk_free),
    )
    probe_report = probe_pass_report()
    probe = Mock(return_value=probe_report)
    monkeypatch.setattr(runner, "startup_probe", probe)

    result = runner.startup_probe_only(interpreter=interpreter, raw_dir=raw)
    assert base_calls == [interpreter]
    assert protocol_calls == [raw]
    probe.assert_called_once_with(interpreter)
    assert result["execution_ready"] is True
    assert result["stop_reasons"] == []
    assert result["mode"] == "startup_probe_only"
    assert result["training_executed"] is False
    assert result["startup_probe"] == probe_report
    assert result["disk_free_bytes"] == disk_free
    assert result["gpu_used"] is False
    assert result["available_ram_bytes"] == hardware["available_ram_bytes"]
    assert result["ram_enforcement"] == config["ram_enforcement"]
    assert result["evaluation_scope"] == config["evaluation_scope"]
    assert result["feature_selection"] == "fit_fold_nonconstant_v1"
    assert not (tmp_path / "evidence").exists()

    second = runner.startup_probe_only(interpreter=interpreter)
    assert protocol_calls == [raw]
    assert second["execution_ready"] is True
    assert probe.call_count == 2
    assert not (tmp_path / "evidence").exists()


@pytest.mark.parametrize(
    "mode,expected_reason",
    [
        ("low_ram", "low_available_ram"),
        ("unknown_ram", "available_ram_unknown"),
        ("unknown_load", "memory_load_unknown"),
        ("unknown_cpu", "cpu_pressure_or_unknown"),
        ("no_cpu", "no_available_cpu"),
        ("gpu_used", "gpu_isolation_unverified"),
        ("hardware_blocked", "hardware_preflight_blocked"),
        ("hardware_exception", "hardware_controls_unavailable"),
        ("low_disk", "insufficient_disk"),
        ("invalid_disk", "disk_reading_invalid"),
        ("disk_exception", "disk_controls_unavailable"),
        ("integrity_failure", "protocol_runtime_or_integrity_unverified:RuntimeError"),
    ],
)
def test_startup_probe_only_blocks_on_hardware_disk_or_integrity_failures(
    mode, expected_reason, tmp_path, monkeypatch,
):
    config = runner.load_config()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    interpreter = tmp_path / "python.exe"
    interpreter.write_bytes(b"synthetic")
    hardware = valid_probe_hardware(
        config,
        available_ram_bytes=8 * 1024**3,
        available_logical_cpus=4, gpu_used=False,
    )
    if mode == "low_ram":
        hardware["available_ram_bytes"] = config["minimum_available_ram_bytes"] - 1
    elif mode == "unknown_ram":
        hardware["available_ram_bytes"] = None
    elif mode == "unknown_load":
        hardware["memory_load_percent"] = None
    elif mode == "unknown_cpu":
        hardware["cpu_busy_percent"] = None
    elif mode == "no_cpu":
        hardware["available_logical_cpus"] = 0
    elif mode == "gpu_used":
        hardware["gpu_used"] = True
    elif mode == "hardware_blocked":
        hardware = {
            "execution_ready": False, "stop_reasons": ["low_available_ram"],
            "gpu_used": False, "available_ram_bytes": 8 * 1024**3,
        }

    def hardware_gate(c):
        if mode == "hardware_exception":
            raise RuntimeError("hardware controls unavailable")
        return copy.deepcopy(hardware)

    def base_gate(interp):
        if mode == "integrity_failure":
            raise RuntimeError(
                "changed at C:\\Users\\Secret User\\src token=abc123"
            )
        return {"synthetic": True}

    monkeypatch.setattr(runner.legacy, "preflight", hardware_gate)
    monkeypatch.setattr(runner, "base_binding", base_gate)
    monkeypatch.setattr(runner, "load_training_protocol", lambda source: (None, {}))

    if mode == "disk_exception":
        def disk_gate(path):
            raise OSError("disk query failed")
    else:
        free = (
            config["minimum_disk_free_bytes"] - 1 if mode == "low_disk"
            else None if mode == "invalid_disk"
            else config["minimum_disk_free_bytes"] + 1024
        )
        disk_gate = lambda path: SimpleNamespace(free=free)
    monkeypatch.setattr(runner.shutil, "disk_usage", disk_gate)
    probe = Mock(return_value=probe_pass_report())
    monkeypatch.setattr(runner, "startup_probe", probe)

    result = runner.startup_probe_only(interpreter=interpreter)
    assert result["execution_ready"] is False
    assert expected_reason in result["stop_reasons"]
    probe.assert_not_called()
    assert result["startup_probe"]["status"] == "SKIPPED"
    assert result["startup_probe"]["executed"] is False
    assert result["training_executed"] is False
    if mode == "integrity_failure":
        failure = result["integrity_failure"]
        assert failure["stage"] == "probe_preflight"
        assert failure["error_type"] == "RuntimeError"
        assert "C:\\" not in failure["message"]
        assert "Secret User" not in failure["message"]
        assert "abc123" not in failure["message"]
    assert not (tmp_path / "evidence").exists()


@pytest.mark.parametrize(
    "mode",
    [
        "fail_report", "pass_not_ready", "pass_with_stop", "pass_with_failure",
        "invalid_type", "exception",
    ],
)
def test_startup_probe_only_rejects_failed_or_inconsistent_probe_reports(
    mode, tmp_path, monkeypatch,
):
    config = runner.load_config()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    interpreter = tmp_path / "python.exe"
    interpreter.write_bytes(b"synthetic")
    hardware = valid_probe_hardware(
        config,
        available_ram_bytes=8 * 1024**3,
        available_logical_cpus=4, gpu_used=False,
    )
    monkeypatch.setattr(runner.legacy, "preflight", lambda c: copy.deepcopy(hardware))
    monkeypatch.setattr(runner, "base_binding", lambda interp: {"synthetic": True})
    monkeypatch.setattr(
        runner.shutil, "disk_usage",
        lambda path: SimpleNamespace(
            free=config["minimum_disk_free_bytes"] + 1024,
        ),
    )
    base_report = probe_pass_report()
    if mode == "fail_report":
        base_report.update(
            status="FAIL", execution_ready=False,
            stop_reasons=["tensorflow_startup_probe_timeout"],
            failure={
                "stage": "probe_controls", "error_type": "RuntimeError",
                "message": "deadline", "message_truncated": False,
            },
        )
        probe = Mock(return_value=base_report)
    elif mode == "pass_not_ready":
        base_report["execution_ready"] = False
        probe = Mock(return_value=base_report)
    elif mode == "pass_with_stop":
        base_report["stop_reasons"] = ["unexpected_stop"]
        probe = Mock(return_value=base_report)
    elif mode == "pass_with_failure":
        base_report["failure"] = {
            "stage": "probe_controls", "error_type": "RuntimeError",
            "message": "synthetic", "message_truncated": False,
        }
        probe = Mock(return_value=base_report)
    elif mode == "invalid_type":
        probe = Mock(return_value=["not", "a", "report"])
    else:
        probe = Mock(side_effect=RuntimeError(
            "probe setup failed at C:\\Users\\Secret User\\bin token=abc123"
        ))
    monkeypatch.setattr(runner, "startup_probe", probe)

    result = runner.startup_probe_only(interpreter=interpreter)
    assert result["execution_ready"] is False
    assert "tensorflow_startup_probe_failed" in result["stop_reasons"]
    assert not (tmp_path / "evidence").exists()
    if mode == "exception":
        report = result["startup_probe"]
        assert report["status"] == "FAIL"
        assert report["execution_ready"] is False
        assert report["failure"]["stage"] == "probe_setup"
        assert report["failure"]["error_type"] == "RuntimeError"
        assert "C:\\" not in report["failure"]["message"]
        assert "Secret User" not in report["failure"]["message"]
        assert "abc123" not in report["failure"]["message"]
    elif mode == "invalid_type":
        report = result["startup_probe"]
        assert report["failure"]["error_type"] == "ValueError"
        assert report["failure"]["message"] == "Invalid startup probe report"
    else:
        assert result["startup_probe"] == probe.return_value


def test_startup_probe_only_uses_supervised_bounded_CPU_probe_and_cleans_scratch(
    tmp_path, monkeypatch,
):
    from reliabilityml import evaluation_supervisor as supervisor

    config = runner.load_config()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    interpreter = tmp_path / "python.exe"
    interpreter.write_bytes(b"synthetic")
    hardware = valid_probe_hardware(
        config,
        available_ram_bytes=8 * 1024**3,
        available_logical_cpus=4, gpu_used=False,
    )
    monkeypatch.setattr(runner.legacy, "preflight", lambda c: copy.deepcopy(hardware))
    monkeypatch.setattr(runner, "base_binding", lambda interp: {"synthetic": True})
    monkeypatch.setattr(
        runner.shutil, "disk_usage",
        lambda path: SimpleNamespace(
            free=config["minimum_disk_free_bytes"] + 1024,
        ),
    )
    seen = {}

    def fake_supervise(command, *, cwd, environment, timeout, threads):
        seen.update(
            command=command, cwd=Path(cwd), environment=dict(environment),
            timeout=timeout, threads=threads,
        )
        legacy.atomic_json(Path(cwd) / "probe-result.json", probe_payload(config))
        return resource(
            cap=timeout, wall_seconds=1.5, affinity_mask=15,
            total_job_processes=2, job_cpu_seconds=0.5,
        )

    monkeypatch.setattr(supervisor, "supervise", fake_supervise)
    result = runner.startup_probe_only(interpreter=interpreter)
    assert result["execution_ready"] is True
    assert result["startup_probe"]["status"] == "PASS"
    assert seen["timeout"] == runner.PROBE_TIMEOUT_SECONDS == 60
    assert seen["threads"] == 4
    assert seen["command"][0] == str(interpreter)
    environment = seen["environment"]
    assert environment["CUDA_VISIBLE_DEVICES"] == "-1"
    assert environment["HIP_VISIBLE_DEVICES"] == "-1"
    assert environment["ROCR_VISIBLE_DEVICES"] == "-1"
    assert environment["TF_NUM_INTRAOP_THREADS"] == "4"
    assert environment["TF_NUM_INTEROP_THREADS"] == "1"
    assert environment["OMP_NUM_THREADS"] == "4"
    assert environment["OPENBLAS_NUM_THREADS"] == "4"
    assert not seen["cwd"].exists()
    assert result["startup_probe"]["resources"]["active_processes_after_cleanup"] == 0
    assert result["startup_probe"]["resources"]["timeout_seconds"] == 60
    assert not (tmp_path / "evidence").exists()


def test_startup_probe_only_cli_returns_json_status_and_rejects_execution_flags(
    monkeypatch, capsys,
):
    calls = []
    passed = {"execution_ready": True, "synthetic": "pass"}

    def fake_probe(*, raw_dir=None):
        calls.append(raw_dir)
        return passed

    monkeypatch.setattr(runner, "startup_probe_only", fake_probe)
    assert runner.main(["--startup-probe-only"]) == 0
    assert json.loads(capsys.readouterr().out) == passed
    assert calls == [None]
    raw = Path("synthetic-raw")
    assert runner.main(["--startup-probe-only", "--raw-dir", str(raw)]) == 0
    assert json.loads(capsys.readouterr().out) == passed
    assert calls[-1] == raw

    failed = {"execution_ready": False, "stop_reasons": ["synthetic_block"]}
    monkeypatch.setattr(runner, "startup_probe_only", lambda *, raw_dir=None: failed)
    assert runner.main(["--startup-probe-only"]) == 1
    assert json.loads(capsys.readouterr().out) == failed

    invalid = [
        ["--startup-probe-only", "--execute-authorized"],
        ["--startup-probe-only", "--create-attempt"],
        ["--startup-probe-only", "--resume-attempt"],
        ["--startup-probe-only", "--attempt-id", "attempt-2"],
        ["--startup-probe-only", "--review-pilot-sha", "0" * 64],
        ["--startup-probe-only", "--worker", "--execute-authorized"],
    ]
    for argv in invalid:
        with pytest.raises(SystemExit) as caught:
            runner.main(argv)
        assert caught.value.code == 2
    assert capsys.readouterr().out == ""
    assert calls == [None, raw]


def test_cli_attempt_id_propagates_to_preflight_and_run(tmp_path, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(
        runner, "preflight",
        lambda raw_dir=None, interpreter=None, phase="pilot", reviewed_pilot=None,
        attempt_id=None: (
            seen.append(("preflight", phase, reviewed_pilot, attempt_id))
            or {"execution_ready": True, "attempt_id": attempt_id}
        ),
    )
    assert runner.main(["--phase", "pilot", "--attempt-id", "attempt-2"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "execution_ready": True, "attempt_id": "attempt-2",
    }
    assert seen == [("preflight", "pilot", None, "attempt-2")]

    raw = tmp_path / "raw"
    raw.mkdir()
    calls = []

    def fake_run(raw_dir, phase="pilot", *, execute_authorized=False, create=False,
                 resume=False, reviewed_pilot=None, attempt_id=None):
        calls.append((
            Path(raw_dir), phase, execute_authorized, create, resume,
            reviewed_pilot, attempt_id,
        ))
        return {"phase": phase, "attempt_id": attempt_id}

    monkeypatch.setattr(runner, "run", fake_run)
    assert runner.main([
        "--raw-dir", str(raw), "--phase", "pilot", "--attempt-id", "attempt-2",
        "--execute-authorized", "--create-attempt",
    ]) == 0
    assert calls == [(
        raw, "pilot", True, True, False, None, "attempt-2",
    )]
    assert json.loads(capsys.readouterr().out) == {
        "phase": "pilot", "attempt_id": "attempt-2",
    }
