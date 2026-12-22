"""Frozen within-FD003 CPU comparison. Import/default CLI never fit or allocate.

The coordinator alone reads FD003 and runs frozen-runtime/integrity checks.
The TensorFlow worker receives bounded numeric arrays, never outer check labels.
"""

import argparse
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time

from reliabilityml import ablation_runner as legacy
from reliabilityml import fd003_foundation as foundation


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/evaluation/fd003-dl-v1.json"
CONFIG_ANCHOR = "676ce195df51031a516397d10359d26d65a3462ee8003b3b83a6a73665941c46"
CASES = ("lstm32", "gru32", "rf-matched")
SOURCE_FILES = (
    "src/reliabilityml/fd003_runner.py",
    "scripts/run_fd003_dl.py",
    "src/reliabilityml/fd003_foundation.py",
    "src/reliabilityml/ablation_runner.py",
    "src/reliabilityml/evaluation_supervisor.py",
    "src/reliabilityml/evaluation_metrics.py",
)
FROZEN_DIR = ROOT / "configs/evaluation/fd003-v1"
MAX_ERROR_MESSAGE_CHARS = 240
MAX_WORKER_DIAGNOSTIC_BYTES = 8192
MAX_PROBE_RESULT_BYTES = 16384
PROBE_TIMEOUT_SECONDS = 60
ATTEMPT_1_DIRECTORY = "m02-d-fd003-v1-pilot"
ATTEMPT_1_CLAIM = ATTEMPT_1_DIRECTORY + ".claim.json"
ATTEMPT_1_CLAIM_SHA256 = "37b34351c97a73e7aa1fce6527f4111cd86a0a7ad48af44b5bb78883b0ce3ebd"
ATTEMPT_1_FILE_SHA256 = {
    "budget.json": "6cf4b3766194b459e337c490dc6dc5652835a7f90826f6a58056b64a45fc62e4",
    "lstm32-f1.json": "26572391f70d66bd1636a76fddd42aad90ef80d599f5253b3953aef9aa901e5f",
}
ATTEMPT_2_DIRECTORY = "m02-d-fd003-v1-pilot-attempt-2"
ATTEMPT_3_DIRECTORY = "m02-d-fd003-v1-pilot-attempt-3"
ATTEMPT_3_FINALIZED_SHA256 = "46823da6406637129fe695af995a565d1648ae834a13492b5d1c7eda85a6899d"
# Continuation of the interrupted full evaluation: only the five cases that
# never started. Budget is exactly the five case reservations (3 neural x 605
# + 2 RF x 125 = 2065 s) with minimal headroom; the original full claim is
# preserved byte-for-byte and is never reset or reused.
FULL_CONTINUE_DIRECTORY = "m02-d-fd003-v1-full-continue-attempt-2"
FULL_CONTINUE_ORIGINAL_NAMESPACE = "m02-d-fd003-v1-full"
FULL_CONTINUE_BUDGET_SECONDS = 2100
FULL_CONTINUE_CASES = (
    ("gru32", 2),
    ("rf-matched", 2),
    ("lstm32", 3),
    ("gru32", 3),
    ("rf-matched", 3),
)
WORKER_FAILURE_STAGES = frozenset({
    "worker_startup", "transfer_validation", "runtime_validation",
    "cpu_affinity", "tensorflow_import", "resource_check", "training",
    "result_validation",
})
COORDINATOR_FAILURE_STAGES = frozenset({
    "protocol_load", "fold_preparation", "worker_execution",
    "result_recording", "source_verification", "case_setup", "budget_check",
    "transfer_write", "supervisor_launch", "supervisor_controls",
    "worker_result_validation", "prediction_validation", "scratch_cleanup",
})
PROBE_CHILD_STAGES = frozenset({
    "probe_environment", "tensorflow_import", "gpu_isolation",
    "post_import_resources", "probe_result",
})
PROBE_FAILURE_STAGES = PROBE_CHILD_STAGES | {"probe_setup", "probe_controls", "probe_cleanup"}
FAILURE_STAGES = WORKER_FAILURE_STAGES | COORDINATOR_FAILURE_STAGES | PROBE_FAILURE_STAGES
SUPERVISOR_FIELDS = (
    "exit_code", "timed_out", "wall_seconds", "timeout_seconds",
    "peak_job_commit_bytes", "allowed_logical_cpus", "cpu_thread_limit",
    "affinity_mask", "total_job_processes", "active_processes_after_cleanup",
    "job_cpu_seconds", "memory_enforcement",
)
POST_IMPORT_FIELDS = frozenset({
    "available_ram_bytes", "memory_load_percent", "cpu_busy_percent",
    "available_logical_cpus", "disk_free_bytes", "stop_reasons", "report_ready",
})
PROBE_RESULT_FIELDS = frozenset({
    "schema_version", "status", "cpu_build", "visible_gpu_count",
    "tensorflow_runtime", "post_import", "failure",
})
FAILURE_DIAGNOSTIC_FIELDS = frozenset({
    "schema_version", "stage", "stage_source", "error_type", "message",
    "message_truncated", "worker_diagnostic", "coordinator", "supervisor",
})


def load_config():
    value = json.loads(CONFIG.read_text())
    if legacy.canonical_hash(value) != CONFIG_ANCHOR:
        raise ValueError("Unapproved FD003 configuration")
    return value


def phase_budget_seconds(phase):
    """Budget limit for a phase; config-owned for pilot/full, sized for the
    continuation phase so it cannot cover any case outside its five-case set."""
    c = load_config()
    key = phase + "_budget_seconds"
    if key in c:
        return c[key]
    if phase == "full-continue":
        return FULL_CONTINUE_BUDGET_SECONDS
    raise ValueError("Unknown phase budget")


def matrix(phase):
    c = load_config()
    if phase == "pilot":
        return [
            (case, 1, c["pilot_rf_worker_seconds"] if case == CASES[2] else c["pilot_neural_worker_seconds"])
            for case in CASES
        ]
    if phase == "full":
        return [
            (case, fold, c["rf_worker_seconds"] if case == CASES[2] else c["neural_worker_seconds"])
            for fold in c["folds"] for case in CASES
        ]
    if phase == "full-continue":
        return [
            (case, fold, c["rf_worker_seconds"] if case == CASES[2] else c["neural_worker_seconds"])
            for case, fold in FULL_CONTINUE_CASES
        ]
    raise ValueError("Unknown phase")


def case_key(case, fold):
    return f"{case}-f{fold}"


def _sanitize_text(value, limit=MAX_ERROR_MESSAGE_CHARS):
    try:
        text = str(value)
    except Exception:
        text = ""
    text = "".join(character if character.isprintable() and character not in "\r\n\t" else " " for character in text)
    text = re.sub(r"(?i)\bBearer\s+[^\s,;]+", "<redacted>", text)
    sensitive = r"[A-Za-z0-9_.-]*(?:token|secret|password|passwd|api[_-]?key|authorization|credential)[A-Za-z0-9_.-]*"
    text = re.sub(
        rf"(?i)([\"']?{sensitive}[\"']?\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;]+)",
        r"\1<redacted>", text,
    )
    text = re.sub(
        r"\b((?:[A-Z][A-Z0-9_]{2,})|(?:[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+))\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s,;]+)",
        r"\1=<redacted>", text,
    )
    text = re.sub(
        r'''(?i)(?<![A-Za-z0-9])(?:[A-Za-z]:[\\/]|\\\\)[^\r\n"'<>|;,:()\[\]]*''',
        "<path>", text,
    )
    text = re.sub(
        r'''(?<![A-Za-z0-9])/[^\r\n"'<>|;,:()\[\]]+''',
        "<path>", text,
    )
    text = re.sub(r"\s+", " ", text).strip()
    truncated = len(text) > limit
    if truncated:
        text = text[:max(0, limit - 3)].rstrip() + "..."
    return text, truncated


def _error_type_name(error_or_name):
    name = error_or_name if isinstance(error_or_name, str) else type(error_or_name).__name__
    return name if isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", name) else "Exception"


def _safe_resource_value(value):
    if isinstance(value, bool):
        return value
    if type(value) is int:
        return value
    if type(value) is float:
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        text, _ = _sanitize_text(value, 120)
        return text or None
    return None


def _supervisor_summary(resources):
    if not isinstance(resources, dict):
        return None
    return {name: _safe_resource_value(resources.get(name)) for name in SUPERVISOR_FIELDS}


def _record_worker_failure(scratch, stage, error):
    try:
        message, truncated = _sanitize_text(error, MAX_ERROR_MESSAGE_CHARS)
        value = {
            "schema_version": 1,
            "status": "ERROR",
            "stage": stage if stage in WORKER_FAILURE_STAGES else "worker_startup",
            "error_type": _error_type_name(error),
            "message": message,
            "message_truncated": truncated,
        }
        legacy.atomic_json(Path(scratch) / "worker-error.json", value)
    except Exception:
        pass


def _read_worker_failure(scratch):
    if scratch is None:
        return {"recorded": False, "status": "not_applicable"}
    path = Path(scratch) / "worker-error.json"
    try:
        if path.is_symlink():
            return {"recorded": False, "status": "invalid"}
        if not path.exists():
            return {"recorded": False, "status": "missing"}
        if not path.is_file() or path.stat().st_size > MAX_WORKER_DIAGNOSTIC_BYTES:
            return {"recorded": False, "status": "invalid"}
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or set(data) != {
                "schema_version", "status", "stage", "error_type", "message", "message_truncated",
            }
            or type(data["schema_version"]) is not int or data["schema_version"] != 1
            or data["status"] != "ERROR"
            or data["stage"] not in WORKER_FAILURE_STAGES
            or not isinstance(data["error_type"], str)
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", data["error_type"])
            or not isinstance(data["message"], str)
            or len(data["message"]) > MAX_ERROR_MESSAGE_CHARS
            or type(data["message_truncated"]) is not bool
        ):
            return {"recorded": False, "status": "invalid"}
        message, truncated = _sanitize_text(data["message"], MAX_ERROR_MESSAGE_CHARS)
        return {
            "recorded": True, "status": "recorded", "stage": data["stage"],
            "error_type": data["error_type"], "message": message,
            "message_truncated": data["message_truncated"] or truncated,
        }
    except (OSError, ValueError, TypeError):
        return {"recorded": False, "status": "invalid"}


def _build_failure_diagnostics(error, stage, *, resources=None, scratch=None):
    coordinator_stage = stage if stage in COORDINATOR_FAILURE_STAGES else "case_setup"
    coordinator_message, coordinator_truncated = _sanitize_text(error, MAX_ERROR_MESSAGE_CHARS)
    coordinator = {
        "stage": coordinator_stage,
        "error_type": _error_type_name(error),
        "message": coordinator_message,
        "message_truncated": coordinator_truncated,
    }
    worker = _read_worker_failure(scratch)
    if worker.get("recorded"):
        selected_stage = worker["stage"]
        stage_source = "worker"
        error_type = worker["error_type"]
        message = worker["message"]
        message_truncated = worker["message_truncated"]
    else:
        selected_stage = coordinator_stage
        stage_source = "coordinator"
        error_type = coordinator["error_type"]
        message = coordinator["message"]
        message_truncated = coordinator["message_truncated"]
    return {
        "schema_version": 1,
        "stage": selected_stage,
        "stage_source": stage_source,
        "error_type": error_type,
        "message": message,
        "message_truncated": bool(message_truncated),
        "worker_diagnostic": worker.get("status", "invalid"),
        "coordinator": coordinator,
        "supervisor": _supervisor_summary(resources),
    }


def _attach_failure_diagnostics(error, diagnostics):
    try:
        setattr(error, "fd003_failure_diagnostics", diagnostics)
    except Exception:
        pass


def _failure_diagnostics_for_error(error, stage):
    attached = getattr(error, "fd003_failure_diagnostics", None)
    if isinstance(attached, dict) and set(attached) == FAILURE_DIAGNOSTIC_FIELDS:
        return attached
    return _build_failure_diagnostics(error, stage)


def _is_finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _probe_reading_reasons(post_import, config):
    if not isinstance(post_import, dict) or set(post_import) != POST_IMPORT_FIELDS:
        return ["probe_post_import_invalid_readings"]
    reasons = []
    ram = post_import["available_ram_bytes"]
    if not _is_finite_number(ram) or ram < 0:
        reasons.append("probe_post_import_invalid_readings")
    elif ram < config["minimum_available_ram_bytes"]:
        reasons.append("probe_post_import_low_available_ram")
    load = post_import["memory_load_percent"]
    if not _is_finite_number(load) or not 0 <= load <= 100:
        reasons.append("probe_post_import_invalid_readings")
    elif load >= config["maximum_memory_load_percent"]:
        reasons.append("probe_post_import_memory_pressure")
    cpu = post_import["cpu_busy_percent"]
    if not _is_finite_number(cpu) or not 0 <= cpu <= 100 or cpu >= config["maximum_cpu_busy_percent"]:
        reasons.append("probe_post_import_cpu_pressure_or_unknown")
    cpus = post_import["available_logical_cpus"]
    if type(cpus) is not int or cpus <= 0:
        reasons.append("probe_post_import_no_available_cpu")
    disk = post_import["disk_free_bytes"]
    if not _is_finite_number(disk) or disk < 0:
        reasons.append("probe_post_import_invalid_readings")
    elif disk < config["minimum_disk_free_bytes"]:
        reasons.append("probe_post_import_insufficient_disk")
    stop = post_import["stop_reasons"]
    if not isinstance(stop, list) or len(stop) > 8 or any(not isinstance(item, str) for item in stop):
        reasons.append("probe_post_import_invalid_readings")
    elif stop or post_import["report_ready"] is not True:
        reasons.append("probe_post_import_preflight_blocked")
    return list(dict.fromkeys(reasons))


def _normalize_failure_object(value, allowed_stages):
    if not isinstance(value, dict) or set(value) != {"stage", "error_type", "message", "message_truncated"}:
        return None
    if (
        value["stage"] not in allowed_stages
        or not isinstance(value["error_type"], str)
        or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", value["error_type"])
        or not isinstance(value["message"], str)
        or len(value["message"]) > MAX_ERROR_MESSAGE_CHARS
        or type(value["message_truncated"]) is not bool
    ):
        return None
    message, truncated = _sanitize_text(value["message"], MAX_ERROR_MESSAGE_CHARS)
    return {
        "stage": value["stage"],
        "error_type": value["error_type"],
        "message": message,
        "message_truncated": value["message_truncated"] or truncated,
    }


def _normalize_post_import(value):
    if not isinstance(value, dict) or set(value) != POST_IMPORT_FIELDS:
        return None
    stop = value["stop_reasons"]
    if not isinstance(stop, list) or len(stop) > 8 or any(not isinstance(item, str) or len(item) > 80 for item in stop):
        return None
    normalized = {}
    for name, lower, upper in (
        ("available_ram_bytes", 0, None),
        ("memory_load_percent", 0, 100),
        ("cpu_busy_percent", 0, 100),
        ("disk_free_bytes", 0, None),
    ):
        item = value[name]
        if item is not None and (
            not _is_finite_number(item)
            or item < lower or (upper is not None and item > upper)
        ):
            return None
        normalized[name] = item
    cpus = value["available_logical_cpus"]
    if cpus is not None and (type(cpus) is not int or cpus < 0):
        return None
    normalized["available_logical_cpus"] = cpus
    if type(value["report_ready"]) is not bool:
        return None
    normalized["report_ready"] = value["report_ready"]
    normalized["stop_reasons"] = [_sanitize_text(item, 80)[0] for item in stop]
    return normalized


def _read_probe_result(scratch, config):
    if scratch is None:
        return None, "missing"
    path = Path(scratch) / "probe-result.json"
    try:
        if path.is_symlink():
            return None, "invalid"
        if not path.exists():
            return None, "missing"
        if not path.is_file() or path.stat().st_size > MAX_PROBE_RESULT_BYTES:
            return None, "invalid"
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or set(data) != PROBE_RESULT_FIELDS
            or type(data["schema_version"]) is not int or data["schema_version"] != 1
            or data["status"] not in ("PASS", "FAIL")
        ):
            return None, "invalid"
        if not (data["cpu_build"] is None or isinstance(data["cpu_build"], bool)):
            return None, "invalid"
        if not (data["visible_gpu_count"] is None or type(data["visible_gpu_count"]) is int):
            return None, "invalid"
        if not (data["tensorflow_runtime"] is None or isinstance(data["tensorflow_runtime"], dict)):
            return None, "invalid"
        post_import = data["post_import"]
        if post_import is not None:
            post_import = _normalize_post_import(post_import)
            if post_import is None:
                return None, "invalid"
        if data["status"] == "FAIL":
            failure = _normalize_failure_object(data["failure"], PROBE_CHILD_STAGES)
            if failure is None:
                return None, "invalid"
            return {"status": "FAIL", "failure": failure, "post_import": post_import}, "recorded"
        if (
            data["failure"] is not None
            or data["cpu_build"] is not True
            or type(data["visible_gpu_count"]) is not int or data["visible_gpu_count"] != 0
            or data["tensorflow_runtime"] != config["tensorflow_runtime"]
            or post_import is None
        ):
            return None, "invalid"
        return {"status": "PASS", "failure": None, "post_import": post_import}, "recorded"
    except (OSError, ValueError, TypeError, KeyError):
        return None, "invalid"


def startup_probe_child(output, *, tf_module=None, preflight_func=None):
    """Bounded child: import/configure CPU TensorFlow then recheck resources."""
    output = Path(output)
    stage = "probe_environment"
    post_import_value = None
    try:
        config = load_config()
        stage = "tensorflow_import"
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
            raise RuntimeError("GPU must be disabled before TensorFlow import")
        if tf_module is None:
            import tensorflow as tf_module
        tf = tf_module
        stage = "gpu_isolation"
        if tf.sysconfig.get_build_info().get("is_cuda_build") is not False:
            raise RuntimeError("CPU-only TensorFlow build required")
        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.experimental.enable_op_determinism()
        if tf.config.get_visible_devices("GPU"):
            raise RuntimeError("Unexpected GPU visibility")
        stage = "post_import_resources"
        report = legacy.preflight(config) if preflight_func is None else preflight_func(config)
        if not isinstance(report, dict):
            raise RuntimeError("Invalid post-import hardware report")
        disk_free = shutil.disk_usage(ROOT).free
        reasons_raw = report.get("stop_reasons", [])
        if not isinstance(reasons_raw, list):
            reasons_raw = ["invalid_hardware_report"]
        stop_reasons = []
        for item in reasons_raw[:8]:
            text, _ = _sanitize_text(item, 80)
            if text:
                stop_reasons.append(text)
        post_import_value = {
            "available_ram_bytes": report.get("available_ram_bytes") if _is_finite_number(report.get("available_ram_bytes")) else None,
            "memory_load_percent": report.get("memory_load_percent") if _is_finite_number(report.get("memory_load_percent")) else None,
            "cpu_busy_percent": report.get("cpu_busy_percent") if _is_finite_number(report.get("cpu_busy_percent")) else None,
            "available_logical_cpus": report.get("available_logical_cpus") if type(report.get("available_logical_cpus")) is int else None,
            "disk_free_bytes": disk_free if _is_finite_number(disk_free) else None,
            "stop_reasons": stop_reasons,
            "report_ready": report.get("execution_ready") is True,
        }
        reasons = _probe_reading_reasons(post_import_value, config)
        if reasons or report.get("execution_ready") is not True:
            raise RuntimeError("Post-import resource gate blocked: " + (", ".join(reasons) or "preflight not ready"))
        stage = "probe_result"
        payload = {
            "schema_version": 1,
            "status": "PASS",
            "cpu_build": True,
            "visible_gpu_count": len(tf.config.get_visible_devices("GPU")),
            "tensorflow_runtime": runtime("tensorflow"),
            "post_import": post_import_value,
            "failure": None,
        }
        legacy.atomic_json(output, payload)
        return 0
    except Exception as error:
        message, truncated = _sanitize_text(error, MAX_ERROR_MESSAGE_CHARS)
        payload = {
            "schema_version": 1,
            "status": "FAIL",
            "cpu_build": None,
            "visible_gpu_count": None,
            "tensorflow_runtime": None,
            "post_import": post_import_value,
            "failure": {
                "stage": stage if stage in PROBE_CHILD_STAGES else "probe_environment",
                "error_type": _error_type_name(error),
                "message": message,
                "message_truncated": truncated,
            },
        }
        try:
            legacy.atomic_json(output, payload)
        except Exception:
            pass
        return 1


def startup_probe(interpreter):
    """Supervised pre-claim TensorFlow CPU startup/isolation and RAM recheck."""
    probe = {
        "executed": True,
        "status": "FAIL",
        "execution_ready": False,
        "stop_reasons": [],
        "timeout_seconds": PROBE_TIMEOUT_SECONDS,
        "resources": None,
        "post_import": None,
        "failure": None,
    }
    scratch_manager = None
    cleanup_error = None
    deadline = time.monotonic() + PROBE_TIMEOUT_SECONDS + 5
    stage = "probe_setup"
    try:
        config = load_config()
        from reliabilityml.evaluation_supervisor import bounded_environment, supervise

        scratch_manager = tempfile.TemporaryDirectory(prefix="fd003-probe-")
        scratch = Path(scratch_manager.name)
        result_path = scratch / "probe-result.json"
        environment = bounded_environment(ROOT, scratch, threads=4)
        environment.update(
            CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1",
            TF_NUM_INTRAOP_THREADS="4", TF_NUM_INTEROP_THREADS="1", TF_DETERMINISTIC_OPS="1",
            TF_CPP_MIN_LOG_LEVEL="2", PYTHONHASHSEED="42",
        )
        code = (
            "import sys; from reliabilityml.fd003_runner import startup_probe_child; "
            "raise SystemExit(startup_probe_child(sys.argv[1]))"
        )
        command = [str(interpreter), "-B", "-c", code, str(result_path)]
        stage = "probe_controls"
        resources = supervise(
            command, cwd=scratch, environment=environment,
            timeout=PROBE_TIMEOUT_SECONDS, threads=4,
        )
        probe["resources"] = _supervisor_summary(resources)
        stage = "probe_result"
        result, state = _read_probe_result(scratch, config)
        reading_reasons = []
        if state != "recorded":
            probe["stop_reasons"].append("tensorflow_startup_probe_diagnostics_" + state)
        elif result["status"] == "PASS":
            probe["post_import"] = result["post_import"]
            reading_reasons = _probe_reading_reasons(result["post_import"], config)
            probe["stop_reasons"].extend(reading_reasons)
        else:
            probe["failure"] = result["failure"]
            probe["post_import"] = result["post_import"]
            probe["stop_reasons"].append("tensorflow_startup_probe_failed")
        try:
            controls(resources, PROBE_TIMEOUT_SECONDS)
        except Exception as error:
            if isinstance(resources, dict) and resources.get("timed_out") is True:
                probe["stop_reasons"].append("tensorflow_startup_probe_timeout")
            elif isinstance(resources, dict) and resources.get("exit_code") not in (0, None):
                probe["stop_reasons"].append("tensorflow_startup_probe_exit_code")
            elif isinstance(resources, dict) and resources.get("active_processes_after_cleanup") not in (0, None):
                probe["stop_reasons"].append("tensorflow_startup_probe_descendants_active")
            else:
                probe["stop_reasons"].append("tensorflow_startup_probe_controls_failed")
            if probe["failure"] is None:
                probe["failure"] = {
                    "stage": "probe_controls",
                    "error_type": _error_type_name(error),
                    "message": "Supervised startup probe deadline/resource/cleanup check failed",
                    "message_truncated": False,
                }
        if probe["failure"] is None and state != "recorded":
            probe["failure"] = {
                "stage": "probe_result",
                "error_type": "RuntimeError",
                "message": (
                    "Startup probe result missing" if state == "missing"
                    else "Startup probe result invalid"
                ),
                "message_truncated": False,
            }
        if probe["failure"] is None and reading_reasons:
            probe["failure"] = {
                "stage": "post_import_resources",
                "error_type": "RuntimeError",
                "message": "Post-import probe safeguards not met: " + ", ".join(reading_reasons),
                "message_truncated": False,
            }
    except Exception as error:
        message, truncated = _sanitize_text(error, MAX_ERROR_MESSAGE_CHARS)
        probe["failure"] = {
            "stage": stage if stage in PROBE_FAILURE_STAGES else "probe_setup",
            "error_type": _error_type_name(error),
            "message": message,
            "message_truncated": truncated,
        }
        probe["stop_reasons"].append("tensorflow_startup_probe_failed")
    finally:
        if scratch_manager is not None:
            deadline = min(deadline, time.monotonic() + 5)
            while True:
                try:
                    scratch_manager.cleanup()
                    break
                except PermissionError as error:
                    if time.monotonic() >= deadline:
                        cleanup_error = error
                        break
                    time.sleep(min(.02, max(0, deadline - time.monotonic())))
                except Exception as error:
                    cleanup_error = error
                    break
    if cleanup_error is not None:
        probe["stop_reasons"].append("tensorflow_startup_probe_cleanup_failed")
        if probe["failure"] is None:
            message, truncated = _sanitize_text(cleanup_error, MAX_ERROR_MESSAGE_CHARS)
            probe["failure"] = {
                "stage": "probe_cleanup",
                "error_type": _error_type_name(cleanup_error),
                "message": message or "Scratch cleanup could not be verified",
                "message_truncated": truncated,
            }
    probe["stop_reasons"] = list(dict.fromkeys(probe["stop_reasons"]))
    probe["execution_ready"] = not probe["stop_reasons"]
    probe["status"] = "PASS" if probe["execution_ready"] else "FAIL"
    return probe


class DLBudget(legacy.BatchBudget):
    def limit(self):
        return phase_budget_seconds(self.binding["phase"])

    def _allowed_cases(self):
        return {case_key(case, fold): cap for case, fold, cap in matrix(self.binding["phase"])}


def _validate_attempt_selection(phase, attempt_id=None):
    matrix(phase)
    if attempt_id is None:
        return None
    if attempt_id not in ("attempt-2", "attempt-3"):
        raise ValueError("Only separately authorized attempt-2 or attempt-3 is supported")
    if phase != "pilot":
        raise ValueError(f"Attempt {attempt_id[-1]} is limited to the pilot phase")
    return attempt_id


def verify_attempt_1_reference():
    """Verify immutable Attempt 1 audit bytes and exact file set, read-only."""
    evidence = ROOT / "evidence"
    out = evidence / ATTEMPT_1_DIRECTORY
    claim = evidence / ATTEMPT_1_CLAIM
    for path in (out, claim):
        if (
            path.is_symlink()
            or path.resolve() != path
            or not path.resolve().is_relative_to(ROOT)
        ):
            raise ValueError("Unsafe Attempt 1 evidence path")
    if not out.is_dir() or not claim.is_file():
        raise RuntimeError("Missing Attempt 1 evidence")
    if legacy.byte_hash(claim) != ATTEMPT_1_CLAIM_SHA256:
        raise ValueError("Attempt 1 claim byte integrity mismatch")
    entries = list(out.iterdir())
    if {path.name for path in entries} != set(ATTEMPT_1_FILE_SHA256) or any(
        path.is_symlink() or not path.is_file() for path in entries
    ):
        raise ValueError("Attempt 1 evidence file set changed")
    for name, digest in ATTEMPT_1_FILE_SHA256.items():
        path = out / name
        if path.is_symlink() or not path.is_file() or legacy.byte_hash(path) != digest:
            raise ValueError("Attempt 1 evidence byte integrity mismatch")
    return {
        "namespace": ATTEMPT_1_DIRECTORY,
        "claim_sha256": ATTEMPT_1_CLAIM_SHA256,
        "budget_sha256": ATTEMPT_1_FILE_SHA256["budget.json"],
        "failure_sha256": ATTEMPT_1_FILE_SHA256["lstm32-f1.json"],
        "file_sha256": dict(ATTEMPT_1_FILE_SHA256),
    }


def _verify_attempt_2_binding(binding):
    if binding.get("attempt_id") != "attempt-2" or binding.get("phase") != "pilot":
        raise ValueError("Invalid Attempt 2 binding")
    current = verify_attempt_1_reference()
    if binding.get("attempt_1_reference") != current:
        raise ValueError("Attempt 1 audit reference changed")
    return current


def _probe_only_hardware_reasons(hardware, config):
    if not isinstance(hardware, dict):
        return ["hardware_controls_unavailable"]
    reasons = []
    stop = hardware.get("stop_reasons")
    if not isinstance(stop, list) or any(not isinstance(item, str) for item in stop):
        reasons.append("hardware_report_invalid")
    else:
        reasons.extend(stop)
    if hardware.get("execution_ready") is not True:
        reasons.append("hardware_preflight_blocked")
    if hardware.get("gpu_used") is True:
        reasons.append("gpu_isolation_unverified")
    if "available_ram_bytes" in hardware:
        ram = hardware["available_ram_bytes"]
        if not _is_finite_number(ram) or ram < 0:
            reasons.append("available_ram_unknown")
        elif ram < config["minimum_available_ram_bytes"]:
            reasons.append("low_available_ram")
    if "memory_load_percent" in hardware:
        load = hardware["memory_load_percent"]
        if not _is_finite_number(load) or not 0 <= load <= 100:
            reasons.append("memory_load_unknown")
        elif load >= config["maximum_memory_load_percent"]:
            reasons.append("memory_pressure")
    if "cpu_busy_percent" in hardware:
        cpu = hardware["cpu_busy_percent"]
        if not _is_finite_number(cpu) or not 0 <= cpu <= 100:
            reasons.append("cpu_pressure_or_unknown")
        elif cpu >= config["maximum_cpu_busy_percent"]:
            reasons.append("cpu_pressure_or_unknown")
    if "available_logical_cpus" in hardware:
        cpus = hardware["available_logical_cpus"]
        if type(cpus) is not int or cpus <= 0:
            reasons.append("no_available_cpu")
    return list(dict.fromkeys(reasons))


def startup_probe_only(interpreter=None, raw_dir=None):
    """Read-only standalone supervised CPU startup probe; never creates evidence."""
    config = load_config()
    try:
        hardware = legacy.preflight(config)
    except Exception:
        hardware = {
            "execution_ready": False,
            "stop_reasons": ["hardware_controls_unavailable"],
            "gpu_used": False,
            "ram_enforcement": "monitoring-only",
        }
    reasons = _probe_only_hardware_reasons(hardware, config)
    try:
        free = shutil.disk_usage(ROOT).free
    except Exception:
        free = None
        reasons.append("disk_controls_unavailable")
    else:
        if not _is_finite_number(free) or free < 0:
            reasons.append("disk_reading_invalid")
        elif free < config["minimum_disk_free_bytes"]:
            reasons.append("insufficient_disk")
    integrity_failure = None
    probe = None
    try:
        if interpreter is None:
            interpreter = tf_interpreter()
        base_binding(interpreter)
        if raw_dir is not None:
            load_training_protocol(raw_dir)
    except Exception as error:
        message, truncated = _sanitize_text(error, MAX_ERROR_MESSAGE_CHARS)
        reasons.append("protocol_runtime_or_integrity_unverified:" + _error_type_name(error))
        integrity_failure = {
            "stage": "probe_preflight",
            "error_type": _error_type_name(error),
            "message": message,
            "message_truncated": truncated,
        }
    if not reasons:
        try:
            report = startup_probe(interpreter)
            if not isinstance(report, dict):
                raise ValueError("Invalid startup probe report")
            probe = report
        except Exception as error:
            message, truncated = _sanitize_text(error, MAX_ERROR_MESSAGE_CHARS)
            probe = {
                "executed": True, "status": "FAIL", "execution_ready": False,
                "stop_reasons": ["tensorflow_startup_probe_failed"],
                "timeout_seconds": PROBE_TIMEOUT_SECONDS,
                "resources": None, "post_import": None,
                "failure": {
                    "stage": "probe_setup",
                    "error_type": _error_type_name(error),
                    "message": message,
                    "message_truncated": truncated,
                },
            }
        if (
            probe.get("status") != "PASS"
            or probe.get("execution_ready") is not True
            or probe.get("stop_reasons") != []
            or probe.get("failure") is not None
        ):
            reasons.append("tensorflow_startup_probe_failed")
    else:
        probe = {
            "executed": False, "status": "SKIPPED", "execution_ready": False,
            "stop_reasons": ["skipped_due_to_preflight_block"],
            "timeout_seconds": PROBE_TIMEOUT_SECONDS,
            "resources": None, "post_import": None, "failure": None,
        }
    result = {
        **(hardware if isinstance(hardware, dict) else {
            "gpu_used": False, "ram_enforcement": "monitoring-only",
        }),
        "disk_free_bytes": free,
        "stop_reasons": list(dict.fromkeys(reasons)),
        "execution_ready": not reasons,
        "mode": "startup_probe_only",
        "training_executed": False,
        "ram_enforcement": config["ram_enforcement"],
        "evaluation_scope": config["evaluation_scope"],
        "feature_selection": "fit_fold_nonconstant_v1",
        "startup_probe": probe,
    }
    if integrity_failure is not None:
        result["integrity_failure"] = integrity_failure
    return result


def paths(phase, attempt_id=None):
    attempt = _validate_attempt_selection(phase, attempt_id)
    base = ROOT / "evidence"
    name = {
        "attempt-2": ATTEMPT_2_DIRECTORY,
        "attempt-3": ATTEMPT_3_DIRECTORY,
    }.get(attempt, "m02-d-fd003-v1-" + phase)
    if phase == "full-continue":
        name = FULL_CONTINUE_DIRECTORY
    # Shared execution lock prevents concurrent FD001/FD003 training.
    result = (base / name, base / (name + ".claim.json"), base / "m02-b-execution.lock")
    if any(p.resolve() != p or p.is_symlink() or not p.is_relative_to(ROOT) for p in result):
        raise ValueError("Unsafe execution namespace")
    return result


def runtime(profile):
    expected = load_config()[profile + "_runtime"]
    return {
        name: platform.python_version() if name == "python" else version(name)
        for name in expected
    }


def tf_interpreter():
    candidate = (Path(sys.prefix).parent / "reliabilityml-tf/python.exe").resolve()
    if not candidate.is_file() or candidate.is_symlink():
        raise RuntimeError("Existing reliabilityml-tf interpreter required; no installation fallback")
    return candidate


def inspect_tf_runtime(interpreter):
    """Isolated metadata probe only: never imports TensorFlow or computes tensors."""
    code = """import json,sys,pathlib,platform
from importlib.metadata import version
names=('tensorflow','keras','numpy','pandas','scikit-learn','threadpoolctl')
values={n:version(n) for n in names}; values['python']=platform.python_version()
build=pathlib.Path(sys.prefix)/'Lib/site-packages/tensorflow/python/platform/build_info.py'
text=build.read_text()
print(json.dumps({'runtime':values,'cpu_build':"('is_cuda_build', False)" in text}))
"""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    result = subprocess.run(
        [str(interpreter), "-I", "-B", "-c", code], capture_output=True,
        text=True, timeout=30, check=True, env=env,
    )
    info = json.loads(result.stdout)
    if info != {"runtime": load_config()["tensorflow_runtime"], "cpu_build": True}:
        raise ValueError("Unapproved TensorFlow runtime/build")
    return info


def _frozen_artifacts():
    """Verify frozen bytes/sources without imposing the coordinator's runtime."""
    c = load_config()
    checksums_path = FROZEN_DIR / "checksums.json"
    if checksums_path.is_symlink() or foundation.text_hash(checksums_path) != c["frozen_checksums_sha256"]:
        raise ValueError("FD003 frozen checksum anchor changed")
    checksums = json.loads(checksums_path.read_text())
    if set(checksums.get("files", {})) != {"dataset.json", "splits.json", "endpoints.json"}:
        raise ValueError("Unexpected FD003 frozen artifact set")
    values = {}
    for name, expected in checksums["files"].items():
        path = FROZEN_DIR / name
        if path.is_symlink() or foundation.text_hash(path) != expected:
            raise ValueError("FD003 frozen artifact changed")
        values[name] = json.loads(path.read_text())
    provenance = values["dataset.json"].get("provenance", {})
    if provenance.get("runtime") != c["main_runtime"]:
        raise ValueError("FD003 frozen runtime receipt mismatch")
    for name, expected in provenance.get("source_sha256", {}).items():
        path = (ROOT / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(ROOT) or foundation.text_hash(path) != expected:
            raise ValueError("FD003 frozen source mismatch")
    return values


def static_integrity(binding, *, check_main_runtime=True):
    """Verify coordinator receipts; workers check their own runtime after transfer."""
    if binding["config_sha256"] != legacy.byte_hash(CONFIG):
        raise ValueError("Configuration changed")
    c = load_config()
    if set(binding["source_sha256"]) != set(SOURCE_FILES):
        raise ValueError("Source receipt set mismatch")
    if set(binding["frozen_file_sha256"]) != {"checksums.json", "dataset.json", "splits.json", "endpoints.json"}:
        raise ValueError("Frozen FD003 receipt set mismatch")
    for name, digest in binding["source_sha256"].items():
        p = (ROOT / name).resolve()
        if not p.is_relative_to(ROOT) or legacy.byte_hash(p) != digest:
            raise ValueError("Source changed")
    for name, digest in binding["frozen_file_sha256"].items():
        p = (ROOT / "configs/evaluation/fd003-v1" / name).resolve()
        if not p.is_relative_to(ROOT) or p.is_symlink() or legacy.byte_hash(p) != digest:
            raise ValueError("Frozen FD003 artifact changed")
    if binding["main_runtime"] != c["main_runtime"]:
        raise ValueError("Coordinator runtime receipt mismatch")
    frozen = _frozen_artifacts()
    if check_main_runtime:
        # Coordinator/RF provenance remains bound to the strict main runtime.
        foundation.load_frozen(c["frozen_checksums_sha256"])
    dataset = frozen["dataset.json"]
    if binding["dataset_sha256"] != dataset["files"]["train_FD003.txt"]["sha256"]:
        raise ValueError("Training dataset receipt mismatch")


def worker_runtime_integrity(base, kind):
    """Validate the transferred case against its approved process environment."""
    if kind not in CASES:
        raise ValueError("Unknown worker case")
    profile = "main" if kind == CASES[2] else "tensorflow"
    static_integrity(base, check_main_runtime=(profile == "main"))
    expected = load_config()[profile + "_runtime"]
    if (
        base[profile + "_runtime"] != expected
        or runtime(profile) != expected
        or legacy.byte_hash(sys.executable) != base[profile + "_interpreter_sha256"]
    ):
        raise ValueError("Worker interpreter/runtime mismatch")


def base_binding(interpreter):
    legacy._frozen()  # Preserve and verify original FD001 frozen source integrity.
    c = load_config()
    if runtime("main") != c["main_runtime"]:
        raise ValueError("Coordinator runtime mismatch")
    tf_info = inspect_tf_runtime(interpreter)
    frozen_values = foundation.load_frozen(c["frozen_checksums_sha256"])
    dataset = frozen_values["dataset.json"]
    frozen = ROOT / "configs/evaluation/fd003-v1"
    return {
        "protocol": "fd003-dl-v1",
        "config_sha256": legacy.byte_hash(CONFIG),
        "source_sha256": {name: legacy.byte_hash(ROOT / name) for name in SOURCE_FILES},
        "frozen_file_sha256": {
            p.name: legacy.byte_hash(p) for p in sorted(frozen.glob("*.json"))
        },
        "dataset_sha256": dataset["files"]["train_FD003.txt"]["sha256"],
        "main_runtime": runtime("main"),
        "tensorflow_runtime": tf_info["runtime"],
        "main_interpreter_sha256": legacy.byte_hash(sys.executable),
        "tensorflow_interpreter_sha256": legacy.byte_hash(interpreter),
    }


def inner_membership(membership):
    return foundation.inner_membership(membership)


def load_training_protocol(source):
    frozen = foundation.load_frozen(load_config()["frozen_checksums_sha256"])
    return foundation.load_training_protocol(source, frozen)


def verify_training_source_unchanged(source, frozen):
    return foundation.verify_training_source_unchanged(source, frozen)


def prepare_fold(history, membership, context):
    """Main runtime only. Window/RF row keys match; labels stay out of features."""
    return foundation.prepare_fold(history, membership, context)


def selected_arrays(arrays, case, phase):
    if case not in CASES or phase not in ("pilot", "full", "full-continue"):
        raise ValueError("Unknown FD003 case/phase")
    if case == CASES[2]:
        mapping = {"train_x": "rf_x", "train_y": "train_y"}
        if phase in ("full", "full-continue"):
            mapping["eval_x"] = "rf_eval_x"
        return {name: arrays[key] for name, key in mapping.items()}
    names = ["train_x", "train_y", "inner_indices", "stop_x", "stop_y"]
    if phase in ("full", "full-continue"):
        names.append("eval_x")
    return {name: arrays[name] for name in names}


def validate_arrays(arrays, case, phase, identity):
    import numpy as np

    if case not in CASES or phase not in ("pilot", "full", "full-continue"):
        raise ValueError("Unknown FD003 case/phase")
    neural = case != CASES[2]
    expected = (
        {"train_x", "train_y", "inner_indices", "stop_x", "stop_y"}
        if neural else {"train_x", "train_y"}
    )
    if phase in ("full", "full-continue"):
        expected.add("eval_x")
    if set(arrays) != expected:
        raise ValueError("Transfer must exclude outer labels and unexpected arrays")
    n, m = identity.get("fit_rows"), identity.get("sample_count")
    channels, rf_features = identity.get("channels"), identity.get("rf_features")
    if (
        type(n) is not int or type(m) is not int
        or not 0 < n <= 20000 or not 0 < m <= 100
        or not isinstance(channels, list) or not isinstance(rf_features, list)
        or not 0 < len(channels) <= 25 or len(set(channels)) != len(channels)
        or not 0 < len(rf_features) <= 75 or len(set(rf_features)) != len(rf_features)
    ):
        raise ValueError("Transfer identity/limits mismatch")
    for name, value in arrays.items():
        if value.dtype != (np.dtype("int64") if name == "inner_indices" else np.dtype("float32")) or not np.isfinite(value).all():
            raise ValueError("Transfer dtype/nonfinite values")
    shape = (30, len(channels)) if neural else (len(rf_features),)
    if arrays["train_x"].shape != (n, *shape) or arrays["train_y"].shape != (n,) or (arrays["train_y"] < 0).any():
        raise ValueError("Training shape/target mismatch")
    if "eval_x" in arrays and arrays["eval_x"].shape != (m, *shape):
        raise ValueError("Outer evaluation shape mismatch")
    if neural:
        indices = arrays["inner_indices"]
        if (
            indices.ndim != 1 or len(indices) != identity["inner_training_rows"]
            or not 0 < len(indices) < n or len(np.unique(indices)) != len(indices)
            or (indices < 0).any() or (indices >= n).any()
        ):
            raise ValueError("Invalid inner training indices")
        stop = arrays["stop_x"]
        if (
            stop.ndim != 3 or stop.shape[1:] != shape
            or arrays["stop_y"].shape != (len(stop),)
            or not 0 < len(arrays["stop_y"]) <= 20 or (arrays["stop_y"] < 0).any()
        ):
            raise ValueError("Invalid inner stopping endpoints")


def write_transfer(scratch, arrays, binding, case, fold, identity):
    import numpy as np

    phase = binding["phase"]
    validate_arrays(arrays, case, phase, identity)
    descriptions = {}
    for name, value in arrays.items():
        value = np.ascontiguousarray(value)
        p = scratch / (name + ".npy")
        with p.open("xb") as stream:
            np.save(stream, value, allow_pickle=False)
        descriptions[name] = {
            "sha256": legacy.byte_hash(p), "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    manifest = {
        "schema_version": 1, "binding": binding, "case": case, "fold": fold,
        "identity": identity, "arrays": descriptions,
    }
    legacy.atomic_json(scratch / "transfer.json", manifest)
    return legacy.byte_hash(scratch / "transfer.json")


def read_transfer(scratch, expected_sha, binding, key):
    import numpy as np

    c = load_config()
    manifest_path = scratch / "transfer.json"
    if manifest_path.is_symlink() or manifest_path.stat().st_size > 65536 or legacy.byte_hash(manifest_path) != expected_sha:
        raise ValueError("Transfer manifest hash/size mismatch")
    manifest = json.loads(manifest_path.read_text())
    if (
        set(manifest) != {"schema_version", "binding", "case", "fold", "identity", "arrays"}
        or manifest["schema_version"] != 1 or manifest["binding"] != binding
        or case_key(manifest["case"], manifest["fold"]) != key
    ):
        raise ValueError("Transfer identity mismatch")
    arrays = {}
    total = 0
    for name, info in manifest["arrays"].items():
        if name not in {"train_x", "train_y", "inner_indices", "stop_x", "stop_y", "eval_x"}:
            raise ValueError("Unexpected payload name")
        if set(info) != {"sha256", "shape", "dtype"}:
            raise ValueError("Unexpected payload description")
        p = scratch / (name + ".npy")
        total += p.stat().st_size
        if (
            p.is_symlink() or not p.resolve().is_relative_to(scratch)
            or p.stat().st_size > c["maximum_array_bytes"] or total > c["maximum_transfer_bytes"]
            or legacy.byte_hash(p) != info["sha256"]
        ):
            raise ValueError("Transfer bytes/hash mismatch")
        with p.open("rb") as stream:
            v = np.lib.format.read_magic(stream)
            if v not in ((1, 0), (2, 0)):
                raise ValueError("Unsupported numeric format")
            reader = np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0
            shape, fortran, dtype = reader(stream, max_header_size=4096)
            if (
                fortran or list(shape) != info["shape"] or str(dtype) != info["dtype"]
                or dtype not in (np.dtype("float32"), np.dtype("int64"))
                or len(shape) > 3
                or any(type(d) is not int or not 0 < d <= 20000 for d in shape)
                or math.prod(shape) * dtype.itemsize > c["maximum_array_bytes"]
                or stream.tell() + math.prod(shape) * dtype.itemsize != p.stat().st_size
            ):
                raise ValueError("Unsafe/truncated NPY header")
        arrays[name] = np.load(p, allow_pickle=False)
    validate_arrays(arrays, manifest["case"], binding["phase"], manifest["identity"])
    return manifest, arrays


def run_case_worker(arrays, identity, base, binding, case, fold, out, budget, interpreter, reviewed_pilot=None):
    """One supervised fit case; raw arrays/predictions exist only in disposable scratch."""
    import numpy as np
    from reliabilityml.evaluation_supervisor import bounded_environment, supervise

    phase = binding["phase"]
    attempt_id = _validate_attempt_selection(phase, binding.get("attempt_id"))
    key = case_key(case, fold)
    cap = budget._allowed_cases()[key]
    timeout = min(cap, budget.wall_remaining() - 5)
    if timeout <= 0:
        error = RuntimeError("Phase budget exhausted before worker")
        _attach_failure_diagnostics(
            error,
            _build_failure_diagnostics(error, "budget_check"),
        )
        raise error
    scratch_manager = None
    scratch = None
    resources = None
    stage = "case_setup"
    deadline = time.monotonic() + timeout + 5
    try:
        scratch_manager = tempfile.TemporaryDirectory(prefix="scratch-", dir=out)
        scratch = Path(scratch_manager.name)
        stage = "transfer_write"
        digest = write_transfer(scratch, selected_arrays(arrays, case, phase), binding, case, fold, identity)
        budget.data["cases"][key]["transfer_sha256"] = digest
        budget.checkpoint()
        spec = {
            "base_binding": base, "phase": phase, "key": key,
            "transfer_sha256": digest, "reviewed_pilot": reviewed_pilot,
        }
        if attempt_id is not None:
            spec["attempt_id"] = attempt_id
        legacy.atomic_json(scratch / "spec.json", spec)
        env = bounded_environment(ROOT, scratch, threads=4)
        env.update(
            CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1",
            TF_NUM_INTRAOP_THREADS="4", TF_NUM_INTEROP_THREADS="1", TF_DETERMINISTIC_OPS="1",
            TF_CPP_MIN_LOG_LEVEL="2", PYTHONHASHSEED="42",
        )
        command = [
            str(sys.executable if case == CASES[2] else interpreter), "-B", "-m",
            "reliabilityml.fd003_runner", "--worker", "--execute-authorized",
        ]
        stage = "budget_check"
        timeout = min(cap, budget.wall_remaining() - 5)
        if timeout <= 0:
            raise RuntimeError("Phase exhausted during transfer")
        deadline = time.monotonic() + timeout + 5
        stage = "supervisor_launch"
        resources = supervise(command, cwd=scratch, environment=env, timeout=timeout, threads=4)
        stage = "supervisor_controls"
        controls(resources, cap)
        stage = "worker_result_validation"
        p = scratch / "worker.json"
        if p.is_symlink() or p.stat().st_size > 65536:
            raise ValueError("Unsafe worker result")
        result = json.loads(p.read_text())
        allowed = {
            "status", "case", "fold", "training", "threadpools", "runtime",
            "worker_seconds", "predictions_sha256",
        }
        if (
            not set(result).issubset(allowed)
            or not {"training", "threadpools", "runtime", "worker_seconds"}.issubset(result)
        ):
            raise ValueError("Unexpected worker result schema")
        if result.get("status") != "PASS" or (result.get("case"), result.get("fold")) != (case, fold):
            raise ValueError("Worker result identity mismatch")
        predictions = None
        if phase in ("full", "full-continue"):
            stage = "prediction_validation"
            p = scratch / "predictions.npy"
            if p.is_symlink() or p.stat().st_size > 4096 or legacy.byte_hash(p) != result["predictions_sha256"]:
                raise ValueError("Prediction transfer mismatch")
            with p.open("rb") as stream:
                if np.lib.format.read_magic(stream) != (1, 0):
                    raise ValueError("Unexpected prediction format")
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=1024)
                if (
                    fortran or shape != (identity["sample_count"],)
                    or dtype != np.dtype("float32")
                    or stream.tell() + 4 * identity["sample_count"] != p.stat().st_size
                ):
                    raise ValueError("Prediction schema mismatch")
            predictions = np.load(p, allow_pickle=False)
            if not np.isfinite(predictions).all():
                raise ValueError("Nonfinite predictions")
        result.pop("predictions_sha256", None)
        return {**result, "resources": resources}, predictions
    except Exception as error:
        _attach_failure_diagnostics(
            error,
            _build_failure_diagnostics(error, stage, resources=resources, scratch=scratch),
        )
        raise
    finally:
        if scratch_manager is not None:
            deadline = min(deadline, time.monotonic() + 5)
            while True:
                try:
                    scratch_manager.cleanup()
                    break
                except PermissionError:
                    if time.monotonic() >= deadline:
                        cleanup_error = RuntimeError("Scratch cleanup exceeded allowance")
                        _attach_failure_diagnostics(
                            cleanup_error,
                            _build_failure_diagnostics(
                                cleanup_error, "scratch_cleanup",
                                resources=resources, scratch=scratch,
                            ),
                        )
                        raise cleanup_error
                    time.sleep(min(.02, max(0, deadline - time.monotonic())))
                except Exception as cleanup_error:
                    _attach_failure_diagnostics(
                        cleanup_error,
                        _build_failure_diagnostics(
                            cleanup_error, "scratch_cleanup",
                            resources=resources, scratch=scratch,
                        ),
                    )
                    raise


def finalize(out, budget):
    if (out / "finalized.json").exists() or budget.wall_remaining() <= 0:
        raise RuntimeError("Refusing late or duplicate finalization")
    if (
        set(budget.data["cases"]) != set(budget._allowed_cases())
        or any(v["status"] != "PASS" for v in budget.data["cases"].values())
    ):
        raise ValueError("Cannot finalize incomplete phase")
    legacy.atomic_json(out / "finalized.json", {
        "finished": budget.clock(),
        "budget_sha256": legacy.byte_hash(out / "budget.json"),
        "summary_sha256": legacy.byte_hash(out / "summary.json"),
        "case_sha256": {
            key: legacy.byte_hash(out / (key + ".json")) for key in budget.data["cases"]
        },
    })


def summarize_full(records, config):
    import numpy as np

    selected = [record for record in records if record.get("phase") == "full"]
    expected = {(case, fold) for case in CASES for fold in config["folds"]}
    if {(r["case"], r["fold"]) for r in selected} != expected or len(selected) != len(expected):
        raise ValueError("Incomplete matrix: no model comparison is published")
    for record in selected:
        legacy._compatible([o for o in selected if o is not record], record)
        for other in selected:
            if other is not record and other.get("fold") == record.get("fold"):
                if any(
                    other[key] != record[key]
                    for key in (
                        "training_keys_sha256", "endpoint_keys_sha256",
                        "channels_sha256", "rf_features_sha256",
                        "inner_membership_sha256", "inner_endpoint_keys_sha256",
                    )
                ):
                    raise ValueError("Unequal frozen fold protocol")

    def pool(scores):
        count = sum(score["count"] for score in scores)
        if not count:
            return {"count": 0, "mae": None, "rmse": None, "mean_signed_error": None}
        return {
            "count": count,
            "mae": sum(score["mae"] * score["count"] for score in scores if score["count"]) / count,
            "rmse": math.sqrt(sum(score["rmse"] ** 2 * score["count"] for score in scores if score["count"]) / count),
            "mean_signed_error": sum(
                score["mean_signed_error"] * score["count"] for score in scores if score["count"]
            ) / count,
        }

    output = {
        "phase": "full",
        "evaluation_scope": config["evaluation_scope"],
        "assessment": config["assessment"],
        "ranking": None,
        "models": {},
    }
    for case in CASES:
        rows = sorted([record for record in selected if record["case"] == case], key=lambda item: item["fold"])
        ids = [engine for row in rows for engine in row["check_engine_ids"]]
        if len(ids) != 100 or len(set(ids)) != 100:
            raise ValueError("Pooled FD003 folds must contain 100 distinct engines")
        model_summary = {}
        for mode in ("raw", "zero_clipped"):
            scores = [row[mode] for row in rows]
            model_summary[mode] = {
                "pooled": {
                    **pool(scores),
                    "by_actual_rul": {
                        band: pool([score["by_actual_rul"][band] for score in scores])
                        for band in ("0-30", "31-100", ">100")
                    },
                },
                "fold_variation": {
                    metric: {
                        "mean": float(np.mean([score[metric] for score in scores])),
                        "sample_sd": float(np.std([score[metric] for score in scores], ddof=1)),
                    }
                    for metric in ("mae", "rmse", "mean_signed_error")
                },
                "fold_metrics": {"fold_" + str(row["fold"]): row[mode] for row in rows},
            }
        model_summary.update(
            wall_seconds=float(sum(row["resources"]["wall_seconds"] for row in rows)),
            peak_job_commit_bytes=int(max(row["resources"]["peak_job_commit_bytes"] for row in rows)),
            worker_seconds=float(sum(row["worker_seconds"] for row in rows)),
            fit_seconds=float(sum(
                row["training"].get("fit_seconds", row["training"].get("inner_fit_seconds", 0.0))
                for row in rows
            )),
            feature_names=rows[0].get("rf_features"),
            feature_names_sha256=rows[0].get("rf_features_sha256"),
            channels=rows[0].get("channels"),
            channels_sha256=rows[0].get("channels_sha256"),
            runtimes={"fold_" + str(row["fold"]): row.get("runtime") for row in rows},
            threadpools={"fold_" + str(row["fold"]): row.get("threadpools") for row in rows},
        )
        output["models"][case] = model_summary
    return output


def verify_original_full_cases():
    """Bind the continuation to the four completed full-phase cases, read-only."""
    evidence = ROOT / "evidence"
    out = evidence / FULL_CONTINUE_ORIGINAL_NAMESPACE
    claim = evidence / (FULL_CONTINUE_ORIGINAL_NAMESPACE + ".claim.json")
    budget_path = out / "budget.json"
    for path in (out, claim, budget_path):
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError("Unsafe original full-phase path")
    if not out.is_dir() or not claim.is_file() or not budget_path.is_file():
        raise RuntimeError("Interrupted original full phase required")
    data = json.loads(budget_path.read_text())
    result = {}
    for key in ("lstm32-f1", "gru32-f1", "rf-matched-f1", "lstm32-f2"):
        item = data.get("cases", {}).get(key)
        if not item or item.get("status") != "PASS":
            raise ValueError("Original full case missing or not PASS")
        digest = item.get("result_sha256")
        if (
            type(digest) is not str or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("Original full case hash invalid")
        p = out / (key + ".json")
        if p.is_symlink() or not p.is_file() or legacy.byte_hash(p) != digest:
            raise ValueError("Original full case evidence changed")
        result[key] = digest
    return result


def summarize_continue(out, records, budget, config):
    selected = [r for r in records if r.get("phase") == "full-continue"]
    expected = {(case, fold) for case, fold in FULL_CONTINUE_CASES}
    if {(r["case"], r["fold"]) for r in selected} != expected or len(selected) != len(expected):
        raise ValueError("Incomplete continuation matrix: no continuation summary is published")
    for record in selected:
        legacy._compatible([o for o in selected if o is not record], record)
    raw = [r.get("raw") or {} for r in selected]
    bands = ("0-30", "31-100", ">100")

    def pool(field):
        vals = [s.get(field) for s in raw if type(s.get(field)) in (int, float)]
        return float(sum(vals) / len(vals)) if vals else None

    def band_pool(band):
        vals = []
        for s in raw:
            by = s.get("by_actual_rul") or {}
            v = by.get(band) or {}
            if type(v.get("mae")) in (int, float) and type(v.get("rmse")) in (int, float):
                vals.append((float(v["mae"]), float(v["rmse"])))
        if not vals:
            return {"count": 0, "mae": None, "rmse": None}
        return {
            "count": len(vals),
            "mae": float(sum(v[0] for v in vals) / len(vals)),
            "rmse": math.sqrt(sum(v[1] ** 2 for v in vals) / len(vals)),
        }

    output = {
        "phase": "full-continue",
        "evaluation_scope": config["evaluation_scope"],
        "assessment": config["assessment"],
        "ranking": None,
        "continuation_of": FULL_CONTINUE_ORIGINAL_NAMESPACE,
        "reused_case_sha256": verify_original_full_cases(),
        "case_count": len(FULL_CONTINUE_CASES),
        "case_result_sha256": {
            case_key(case, fold): budget.data["cases"][case_key(case, fold)]["result_sha256"]
            for case, fold in FULL_CONTINUE_CASES
        },
        "pooled_raw_mae": pool("mae"),
        "pooled_raw_rmse": pool("rmse"),
        "by_actual_rul": {band: band_pool(band) for band in bands},
        "wall_seconds": float(sum(r.get("resources", {}).get("wall_seconds", 0) for r in selected)),
        "peak_job_commit_bytes": int(max(r.get("resources", {}).get("peak_job_commit_bytes", 0) for r in selected)),
        "worker_seconds": float(sum(r.get("worker_seconds", 0) for r in selected)),
        "fit_seconds": float(sum(r.get("training", {}).get("fit_seconds", r.get("training", {}).get("inner_fit_seconds", 0)) for r in selected)),
        "limitations": [
            "Continuation covers only the five cases the interrupted full phase did not start",
            "Four previously completed full-phase cases are reused unmodified",
            "RAM monitoring-only",
            "CPU affinity/pools limited to four; OS helper threads may exceed four",
            "Within-FD003 development CV only; not cross-dataset transfer",
            "No official-test assessment or outer-100 independent generalization",
        ],
    }
    return output


def run(raw_dir, phase="pilot", *, execute_authorized=False, create=False, resume=False, reviewed_pilot=None, attempt_id=None):
    if not execute_authorized:
        raise PermissionError("Separate CEO phase execution approval required")
    if create == resume:
        raise ValueError("Select exactly exclusive creation or intact unfinished resume")
    attempt = _validate_attempt_selection(phase, attempt_id)
    interpreter = tf_interpreter()
    c = load_config()
    source = Path(raw_dir).resolve()
    out, claim, lock = paths(phase, attempt) if attempt is not None else paths(phase)
    if not source.exists():
        raise ValueError("Approved read-only FD003 source required")
    if source.is_dir():
        if source.is_relative_to(ROOT / "evidence") or (ROOT / "evidence").is_relative_to(source):
            raise ValueError("Separate approved read-only source directory required")
    elif source.is_file() and source.suffix.lower() == ".zip":
        if source.is_relative_to(ROOT / "evidence"):
            raise ValueError("Separate approved read-only archive required")
    else:
        raise ValueError("Approved read-only directory or CMAPSS zip archive required")
    with legacy.ExecutionLock(lock) as shared:
        if create and (out.exists() or claim.exists()):
            raise FileExistsError("Phase allocation already consumed")
        ready = (
            preflight(source, interpreter, phase, reviewed_pilot)
            if attempt is None else
            preflight(source, interpreter, phase, reviewed_pilot, attempt_id=attempt)
        )
        if not ready["execution_ready"]:
            raise RuntimeError("Preflight blocked; no allocation created")
        base = base_binding(interpreter)
        binding = (
            phase_binding(base, phase, reviewed_pilot)
            if attempt is None else
            phase_binding(base, phase, reviewed_pilot, attempt_id=attempt)
        )
        out, bound = create_phase(binding, shared) if create else read_phase(binding)[:2]
        with DLBudget(out, bound, execution_lock=shared, require_existing=True) as budget:
            records = [json.loads((out / (key + ".json")).read_text()) for key in budget.data["cases"]]
            needed = sum(
                cap + 5 for case, fold, cap in matrix(phase)
                if case_key(case, fold) not in budget.data["cases"]
            )
            if needed > min(budget.limit() - budget.data["reserved_seconds"], budget.wall_remaining()):
                raise RuntimeError("Complete planned matrix cannot fit remaining budget")
            for case, fold, cap in matrix(phase):
                key = case_key(case, fold)
                if key in budget.data["cases"]:
                    continue
                hardware = legacy.preflight(c)
                hardware["disk_free_bytes"] = shutil.disk_usage(ROOT).free
                if not hardware["execution_ready"] or hardware["disk_free_bytes"] < c["minimum_disk_free_bytes"]:
                    raise RuntimeError("Resource pressure; execution stopped")
                static_integrity(base)
                if attempt is not None:
                    _verify_attempt_2_binding(bound)
                if phase in ("full", "full-continue"):
                    current = (
                        finalized_pilot(base, attempt_id="attempt-3")
                        if phase == "full-continue" else finalized_pilot(base)
                    )
                    if {k: v for k, v in current.items() if k != "reports"} != bound["pilot_reference"]:
                        raise ValueError("Finalized pilot changed")
                budget.begin(key, cap)
                case_stage = "protocol_load"
                try:
                    history, frozen = load_training_protocol(source)
                    membership = frozen["splits.json"]["folds"][fold - 1]
                    if membership["fold"] != fold:
                        raise ValueError("Frozen fold index mismatch")
                    if inner_membership(membership) != c["inner_memberships"][str(fold)]:
                        raise ValueError("Inner engine memberships changed")
                    context = frozen["endpoints.json"]["contexts"][f"cv_fold_{fold}"]
                    case_stage = "fold_preparation"
                    arrays, targets, identity = prepare_fold(history, membership, context)
                    case_stage = "worker_execution"
                    result, predictions = run_case_worker(
                        arrays, identity, base, bound, case, fold, out, budget, interpreter, reviewed_pilot,
                    )
                    case_stage = "result_recording"
                    if phase in ("full", "full-continue"):
                        import numpy as np
                        from reliabilityml.evaluation_metrics import endpoint_metrics

                        if predictions is None or predictions.shape != targets.shape or not np.isfinite(predictions).all():
                            raise ValueError("Invalid prediction vector")
                        clipped = np.maximum(predictions, 0)
                        result.update(
                            raw=endpoint_metrics(targets, predictions),
                            zero_clipped=endpoint_metrics(targets, clipped),
                            clipping={
                                "changed_count": int((predictions < 0).sum()),
                                "raw_minimum": float(predictions.min()),
                                "maximum_adjustment": float((clipped - predictions).max()),
                            },
                        )
                    result.update(identity)
                    result.update(
                        phase=phase,
                        assessment=c["pilot_use"] if phase == "pilot" else c["assessment"],
                        evaluation_scope=c["evaluation_scope"],
                    )
                    legacy._compatible(records, result)
                    for other in records:
                        if other.get("fold") == fold and any(
                            other[k] != result[k]
                            for k in (
                                "inner_membership_sha256", "inner_endpoint_keys_sha256",
                                "channels_sha256", "rf_features_sha256",
                            )
                        ):
                            raise ValueError("Unequal inner protocol or selected features")
                    case_stage = "source_verification"
                    verify_training_source_unchanged(source, frozen)
                except Exception as error:
                    result = {
                        "status": "FAIL", "case": case, "fold": fold, "phase": phase,
                        "error_category": "worker_or_protocol_failure",
                        "error_type": type(error).__name__,
                        "failure_diagnostics": _failure_diagnostics_for_error(error, case_stage),
                    }
                result.update(reproducibility=bound, preflight=hardware)
                p = out / (key + ".json")
                if p.exists():
                    raise ValueError("Case evidence already exists")
                legacy.atomic_json(p, result)
                budget.finish(key, result["status"], legacy.byte_hash(p))
                if result["status"] != "PASS":
                    raise RuntimeError("Case failed; no automatic retry")
                records.append(result)
            if phase == "pilot":
                summary = {
                    "phase": phase,
                    "use": c["pilot_use"],
                    "evaluation_scope": c["evaluation_scope"],
                    "ranking": None,
                    "case_count": len(CASES),
                    "pilot_result_sha256": {
                        key: state["result_sha256"] for key, state in budget.data["cases"].items()
                    },
                    "full_requires_separate_approval_and_resource_review": True,
                }
            elif phase == "full":
                summary = summarize_full(records, c)
            elif phase == "full-continue":
                summary = summarize_continue(out, records, budget, c)
            else:
                raise ValueError("Unknown phase for summary")
            if attempt is not None:
                summary["attempt_id"] = attempt
            static_integrity(base)
            if attempt is not None:
                _verify_attempt_2_binding(bound)
            summary.update(
                reproducibility=bound,
                reserved_seconds=budget.data["reserved_seconds"],
                remaining_at_summary_seconds=budget.wall_remaining(),
                case_result_sha256={
                    key: legacy.byte_hash(out / (key + ".json")) for key in budget.data["cases"]
                },
                limitations=[
                    "RAM monitoring-only",
                    "CPU affinity/pools limited to four; OS helper threads may exceed four",
                    "Within-FD003 development CV only; not cross-dataset transfer",
                    "No official-test assessment or outer-100 independent generalization",
                    "Pilot is capacity evidence only, not model selection or ranking",
                ],
            )
            legacy.atomic_json(out / "summary.json", summary)
            budget.checkpoint()
            finalize(out, budget)
            return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, help="Approved read-only FD003 directory or CMAPSSData.zip")
    parser.add_argument("--phase", choices=("pilot", "full", "full-continue"), default="pilot")
    parser.add_argument("--execute-authorized", action="store_true")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--create-attempt", action="store_true")
    actions.add_argument("--resume-attempt", action="store_true")
    parser.add_argument("--review-pilot-sha")
    parser.add_argument("--attempt-id", choices=("attempt-2",), help="One separately approved pilot Attempt 2 namespace")
    parser.add_argument(
        "--startup-probe-only", action="store_true",
        help="Run only the supervised CPU TensorFlow startup probe; no claim, budget or evidence",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.startup_probe_only:
        if (
            args.worker or args.execute_authorized or args.create_attempt
            or args.resume_attempt or args.attempt_id is not None
            or args.review_pilot_sha is not None
        ):
            parser.error("--startup-probe-only cannot be combined with execution, allocation or review flags")
        result = startup_probe_only(raw_dir=args.raw_dir)
        print(json.dumps(result, allow_nan=False))
        return 0 if result["execution_ready"] else 1
    if args.worker:
        if not args.execute_authorized:
            parser.error("Explicit supervised worker approval required")
        worker(Path.cwd(), execute_authorized=True)
        return 0
    if not args.execute_authorized:
        if args.create_attempt or args.resume_attempt:
            parser.error("No allocation without execution approval")
        if args.attempt_id is None:
            report = preflight(args.raw_dir, phase=args.phase, reviewed_pilot=args.review_pilot_sha)
        else:
            report = preflight(
                args.raw_dir, phase=args.phase, reviewed_pilot=args.review_pilot_sha,
                attempt_id=args.attempt_id,
            )
        print(json.dumps(report, allow_nan=False))
        return 0
    if args.raw_dir is None:
        parser.error("Approved read-only FD003 source required")
    kwargs = {}
    if args.attempt_id is not None:
        kwargs["attempt_id"] = args.attempt_id
    result = run(
        args.raw_dir, args.phase, execute_authorized=True, create=args.create_attempt,
        resume=args.resume_attempt, reviewed_pilot=args.review_pilot_sha, **kwargs,
    )
    print(json.dumps(result, allow_nan=False))
    return 0


def phase_binding(base, phase, reviewed_pilot=None, attempt_id=None):
    attempt = _validate_attempt_selection(phase, attempt_id)
    result = {**base, "phase": phase}
    if attempt == "attempt-2":
        result.update(
            attempt_id=attempt,
            attempt_1_reference=verify_attempt_1_reference(),
        )
        return result
    if phase == "full":
        reference = finalized_pilot(base)
        if reviewed_pilot != reference["finalized_sha256"]:
            raise PermissionError("Separate full approval and exact finalized pilot resource review required")
        capacity_projection(reference["reports"])
        result["pilot_reference"] = {k: v for k, v in reference.items() if k != "reports"}
    elif phase == "full-continue":
        reference = finalized_pilot(base, attempt_id="attempt-3")
        if reviewed_pilot != reference["finalized_sha256"]:
            raise PermissionError("Separate full approval and exact finalized pilot resource review required")
        capacity_projection(reference["reports"])
        result["pilot_reference"] = {k: v for k, v in reference.items() if k != "reports"}
        result["original_case_sha256"] = verify_original_full_cases()
    return result


def create_phase(binding, shared, *, clock=None):
    phase = binding["phase"]
    attempt = _validate_attempt_selection(phase, binding.get("attempt_id"))
    if attempt == "attempt-2":
        _verify_attempt_2_binding(binding)
    out, claim, lock = paths(phase, attempt) if attempt is not None else paths(phase)
    if not isinstance(shared, legacy.ExecutionLock) or not shared.held or shared.path != lock:
        raise RuntimeError("Held global execution lock required")
    if out.exists() or claim.exists():
        raise FileExistsError("Phase allowance already consumed; never reset")
    if phase in ("full", "full-continue"):
        base = {k: v for k, v in binding.items() if k not in ("phase", "pilot_reference")}
        if phase == "full-continue":
            base.pop("original_case_sha256", None)
            reference = finalized_pilot(base, attempt_id="attempt-3")
        else:
            reference = finalized_pilot(base)
        if binding.get("pilot_reference") != {k: v for k, v in reference.items() if k != "reports"}:
            raise ValueError("Pilot review binding changed")
        capacity_projection(reference["reports"])
    now = time.time() if clock is None else clock()
    if type(now) not in (float, int) or not math.isfinite(now) or now < 0:
        raise ValueError("Invalid allocation clock")
    value = {
        "version": 1, "phase": phase, "started": now,
        "budget_seconds": phase_budget_seconds(phase), "binding": binding,
    }
    with claim.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    out.mkdir()
    bound = {**binding, "claim_sha256": legacy.byte_hash(claim)}
    legacy.atomic_json(out / "budget.json", {
        "version": 1, "binding": bound, "started": now,
        "last_seen": now, "reserved_seconds": 0, "cases": {},
    })
    return out, bound


def read_phase(binding, *, worker_key=None, finalized=False, clock=None):
    phase = binding["phase"]
    attempt = _validate_attempt_selection(phase, binding.get("attempt_id"))
    if attempt == "attempt-2":
        _verify_attempt_2_binding(binding)
    out, claim_path, _ = paths(phase, attempt) if attempt is not None else paths(phase)
    if not out.is_dir() or not claim_path.is_file() or not (out / "budget.json").is_file() or list(out.glob("*.pending")):
        raise RuntimeError("Missing/incomplete phase state; no recreation")
    for p in (claim_path, out / "budget.json"):
        if p.is_symlink():
            raise ValueError("Unsafe phase state")
    claim = json.loads(claim_path.read_text())
    data = json.loads((out / "budget.json").read_text())
    now = time.time() if clock is None else clock()
    started = claim.get("started")
    limit = phase_budget_seconds(phase)
    if (
        type(started) not in (int, float) or not math.isfinite(started)
        or not math.isfinite(now) or now < started
        or (not finalized and now - started >= limit)
    ):
        raise RuntimeError("Phase expired or clock invalid")
    if claim != {
        "version": 1, "phase": phase, "started": started,
        "budget_seconds": limit, "binding": binding,
    }:
        raise ValueError("Changed phase binding")
    bound = {**binding, "claim_sha256": legacy.byte_hash(claim_path)}
    if data["binding"] != bound or data["started"] != started or data["version"] != 1:
        raise ValueError("Ledger/claim mismatch")
    checker = DLBudget(out, bound, clock=lambda: now)
    checker.data = data
    checker._validate()
    unfinished = [k for k, v in data["cases"].items() if v["status"] != "PASS"]
    if unfinished and (unfinished != [worker_key] or data["cases"][worker_key]["status"] != "RUNNING"):
        raise RuntimeError("Failed/interrupted fit blocks restart")
    if worker_key is not None and unfinished != [worker_key]:
        raise RuntimeError("Worker lacks active reservation")
    for key, state in data["cases"].items():
        if state["status"] == "PASS":
            p = out / (key + ".json")
            if p.is_symlink() or not p.is_file() or legacy.byte_hash(p) != state["result_sha256"]:
                raise ValueError("Completed evidence changed")
            r = json.loads(p.read_text())
            if (
                r["status"] != "PASS" or r["reproducibility"] != bound
                or case_key(r["case"], r["fold"]) != key
            ):
                raise ValueError("Completed evidence identity mismatch")
    complete = set(data["cases"]) == set(checker._allowed_cases()) and not unfinished
    if finalized:
        final_path = out / "finalized.json"
        summary_path = out / "summary.json"
        if not complete or not final_path.is_file() or final_path.is_symlink() or not summary_path.is_file() or summary_path.is_symlink():
            raise RuntimeError("Finalized complete phase required")
        receipt = json.loads(final_path.read_text())
        finished = receipt["finished"]
        if (
            type(finished) not in (int, float) or not math.isfinite(finished)
            or not started <= data["last_seen"] <= finished < started + limit
            or finished > now
        ):
            raise ValueError("Invalid phase finalization time")
        expected = {
            "finished": finished,
            "budget_sha256": legacy.byte_hash(out / "budget.json"),
            "summary_sha256": legacy.byte_hash(summary_path),
            "case_sha256": {k: legacy.byte_hash(out / (k + ".json")) for k in data["cases"]},
        }
        if receipt != expected:
            raise ValueError("Finalized hashes changed")
    elif complete and worker_key is None:
        raise RuntimeError("Complete/finalization-interrupted phase cannot reactivate")
    return out, bound, data


def finalized_pilot(base, *, attempt_id=None):
    if attempt_id is None:
        binding = {**base, "phase": "pilot"}
        claim_path = paths("pilot")[1]
    else:
        if attempt_id != "attempt-3":
            raise ValueError("Only finalized Attempt 3 may be selected explicitly")
        out, claim_path, _ = paths("pilot", attempt_id=attempt_id)
        expected = {"budget.json", "summary.json", "finalized.json"} | {
            case_key(case, fold) + ".json" for case, fold, _ in matrix("pilot")
        }
        if not out.is_dir() or not claim_path.is_file():
            raise RuntimeError("Finalized Attempt 3 pilot required")
        entries = list(out.iterdir())
        if {p.name for p in entries} != expected or any(p.is_symlink() or not p.is_file() for p in entries):
            raise ValueError("Attempt 3 evidence file set changed")
        if legacy.byte_hash(out / "finalized.json") != ATTEMPT_3_FINALIZED_SHA256:
            raise ValueError("Attempt 3 finalized receipt changed")
        binding = json.loads(claim_path.read_text())["binding"]
        if binding.get("phase") != "pilot" or binding.get("attempt_id") != attempt_id:
            raise ValueError("Attempt 3 identity changed")
        historical_base = {
            k: v for k, v in binding.items()
            if k not in ("phase", "attempt_id", "attempt_1_reference", "attempt_2_reference")
        }
        static_integrity(base, check_main_runtime=False)
        # Retain historical receipts. Only this runner's implementation may differ.
        if (
            {k: v for k, v in base.items() if k != "source_sha256"}
            != {k: v for k, v in historical_base.items() if k != "source_sha256"}
            or {k: v for k, v in base["source_sha256"].items() if k != SOURCE_FILES[0]}
            != {k: v for k, v in historical_base["source_sha256"].items() if k != SOURCE_FILES[0]}
        ):
            raise ValueError("Attempt 3 source/runtime binding mismatch")
    out, historical_bound, data = read_phase(binding, finalized=True)
    caps = {case_key(case, fold): cap for case, fold, cap in matrix("pilot")}
    reports = [
        json.loads((out / (case_key(case, fold) + ".json")).read_text())
        for case, fold, _ in matrix("pilot")
    ]
    for report in reports:
        controls(report["resources"], caps[case_key(report["case"], report["fold"])])
    return {
        "finalized_sha256": legacy.byte_hash(out / "finalized.json"),
        "budget_sha256": legacy.byte_hash(out / "budget.json"),
        "summary_sha256": legacy.byte_hash(out / "summary.json"),
        "claim_sha256": legacy.byte_hash(claim_path),
        "case_sha256": {k: v["result_sha256"] for k, v in data["cases"].items()},
        **({
            "namespace": ATTEMPT_3_DIRECTORY, "attempt_id": attempt_id,
            "historical_reproducibility": historical_bound,
        } if attempt_id is not None else {}),
        "reports": reports,
    }


def capacity_projection(reports):
    if (
        {r.get("case") for r in reports} != set(CASES)
        or len(reports) != len(CASES)
        or any(r.get("fold") != 1 or r.get("status") != "PASS" for r in reports)
    ):
        raise ValueError("Three successful fold-1 pilot reports required")
    c = load_config()
    estimates = {}
    for r in reports:
        case = r["case"]
        stage = r.get("training", {})
        resources = r.get("resources", {})
        wall = resources.get("wall_seconds")
        if type(wall) not in (int, float) or not math.isfinite(wall) or wall < 0:
            raise ValueError("Invalid pilot resource timing")
        if case == CASES[2]:
            seconds = stage.get("fit_seconds")
            if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("Invalid RF pilot timing")
            estimate = (
                c["projection_safety_factor"] * seconds
                + max(0, wall - seconds) + 5
            )
            if not math.isfinite(estimate) or estimate > c["rf_worker_seconds"]:
                raise RuntimeError("Pilot projection exceeds full RF-case deadline")
        else:
            epochs, seconds = stage.get("epochs_ran"), stage.get("inner_fit_seconds")
            if type(epochs) is not int or not 0 < epochs <= c["pilot_epochs"] or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("Invalid neural pilot timing")
            fit_rows, inner_rows = r.get("fit_rows"), r.get("inner_training_rows")
            if (
                type(fit_rows) is not int or type(inner_rows) is not int
                or not 0 < inner_rows < fit_rows <= 20000
            ):
                raise ValueError("Invalid pilot eligibility counts")
            ratio = fit_rows / inner_rows
            estimate = (
                c["projection_safety_factor"] * (seconds / epochs) * c["maximum_epochs"] * (1 + ratio)
                + max(0, wall - seconds) + 5
            )
            if not math.isfinite(estimate) or estimate > c["neural_worker_seconds"]:
                raise RuntimeError("Pilot projection exceeds full neural-case deadline")
        estimates[case] = estimate
    total = len(c["folds"]) * sum(estimates.values()) + c["projection_coordinator_reserve_seconds"]
    if not math.isfinite(total) or total > c["full_budget_seconds"]:
        raise RuntimeError("Pilot projection exceeds complete full budget")
    return {"cases": estimates, "projected_full_total_seconds": total}


def controls(resources, cap):
    numbers = [
        resources[k] for k in (
            "wall_seconds", "timeout_seconds", "allowed_logical_cpus",
            "peak_job_commit_bytes",
        )
    ]
    if (
        any(type(n) not in (int, float) or not math.isfinite(n) for n in numbers)
        or resources["timed_out"] or resources["exit_code"] != 0
        or resources["active_processes_after_cleanup"] != 0
        or not 0 < resources["timeout_seconds"] <= cap
        or not 0 <= resources["wall_seconds"] <= cap + 5
        or not 0 < resources["allowed_logical_cpus"] <= 4
        or resources["peak_job_commit_bytes"] <= 0
        or resources["cpu_thread_limit"] != 4
    ):
        raise RuntimeError("Worker deadline/resource/cleanup failure")


def preflight(raw_dir=None, interpreter=None, phase="pilot", reviewed_pilot=None, attempt_id=None):
    c = load_config()
    attempt = _validate_attempt_selection(phase, attempt_id)
    hardware = legacy.preflight(c)
    reasons = list(hardware["stop_reasons"])
    free = shutil.disk_usage(ROOT).free
    if free < c["minimum_disk_free_bytes"]:
        reasons.append("insufficient_disk")
    base = None
    startup_probe_report = None
    try:
        if interpreter is None:
            interpreter = tf_interpreter()
        base = base_binding(interpreter)
        if raw_dir is None:
            reasons.append("training_dataset_not_supplied")
        else:
            load_training_protocol(raw_dir)
        binding = (
            phase_binding(base, phase, reviewed_pilot)
            if attempt is None else
            phase_binding(base, phase, reviewed_pilot, attempt_id=attempt)
        )
        out, claim, _ = paths(phase, attempt) if attempt is not None else paths(phase)
        remaining = phase_budget_seconds(phase)
        required = sum(cap + 5 for _, _, cap in matrix(phase))
        if out.exists() or claim.exists():
            _, _, data = read_phase(binding)
            remaining = min(
                remaining - data["reserved_seconds"],
                remaining - (time.time() - data["started"]),
            )
            required = sum(
                cap + 5 for case, fold, cap in matrix(phase)
                if case_key(case, fold) not in data["cases"]
            )
        if required > remaining:
            reasons.append("insufficient_phase_budget")
    except (OSError, ValueError, RuntimeError, KeyError, ImportError, subprocess.SubprocessError) as error:
        reasons.append("protocol_runtime_or_phase_unverified:" + type(error).__name__)
        remaining = None
        required = None
    if not reasons:
        try:
            startup_probe_report = startup_probe(interpreter)
        except Exception as error:
            message, truncated = _sanitize_text(error, MAX_ERROR_MESSAGE_CHARS)
            startup_probe_report = {
                "executed": True, "status": "FAIL", "execution_ready": False,
                "stop_reasons": ["tensorflow_startup_probe_failed"],
                "timeout_seconds": PROBE_TIMEOUT_SECONDS,
                "resources": None, "post_import": None,
                "failure": {
                    "stage": "probe_setup",
                    "error_type": _error_type_name(error),
                    "message": message,
                    "message_truncated": truncated,
                },
            }
        if not startup_probe_report.get("execution_ready"):
            reasons.append("tensorflow_startup_probe_failed")
    else:
        startup_probe_report = {
            "executed": False, "status": "SKIPPED", "execution_ready": False,
            "stop_reasons": ["skipped_due_to_preflight_block"],
            "timeout_seconds": PROBE_TIMEOUT_SECONDS,
            "resources": None, "post_import": None, "failure": None,
        }
    return {
        **hardware, "disk_free_bytes": free, "stop_reasons": reasons,
        "execution_ready": not reasons, "phase": phase,
        **({"attempt_id": attempt} if attempt is not None else {}),
        "remaining_seconds": remaining, "required_seconds": required,
        "startup_probe": startup_probe_report,
        "training_executed": False, "ram_enforcement": "monitoring-only",
        "evaluation_scope": c["evaluation_scope"],
        "feature_selection": "fit_fold_nonconstant_v1",
        "source_kind": "zip" if raw_dir is not None and Path(raw_dir).suffix.lower() == ".zip" else "directory_or_none",
    }


def make_model(tf, kind, training_windows):
    """Only called inside an authorized TensorFlow worker; no legacy edits."""
    c = load_config()
    if kind not in CASES[:2]:
        raise ValueError("Unknown recurrent cell")
    if getattr(training_windows, "ndim", None) != 3 or training_windows.shape[1] != c["window"] or training_windows.shape[2] < 1:
        raise ValueError("Invalid training windows for neural model")
    channels = int(training_windows.shape[2])
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(c["seed"])
    normalizer = tf.keras.layers.Normalization(axis=-1)
    normalizer.adapt(training_windows.reshape(-1, channels))
    cell = tf.keras.layers.LSTM if kind == "lstm32" else tf.keras.layers.GRU
    recurrent = cell(c["hidden_units"], dropout=0., recurrent_dropout=0.)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(c["window"], channels)), normalizer, recurrent,
        tf.keras.layers.Dense(c["dense_units"], activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=c["learning_rate"]), loss=c["loss"])
    return model


def training_resource_check():
    """Fresh RAM/CPU gate after runtime import and before each fit/refit."""
    try:
        report = legacy.preflight(load_config())
    except Exception as error:
        error.fd003_failure_stage = "resource_check"
        raise
    if not isinstance(report, dict) or report.get("execution_ready") is not True:
        error = RuntimeError("Fresh training resource gate blocked")
        error.fd003_failure_stage = "resource_check"
        raise error
    return report


def train_neural(arrays, kind, phase, *, execute_authorized=False, tf_module=None, fold=None):
    if not execute_authorized:
        raise PermissionError("Explicit supervised execution required")
    if kind not in CASES[:2] or phase not in ("pilot", "full", "full-continue"):
        raise ValueError("Unapproved neural case/phase")
    if phase == "full-continue" and (type(fold) is not int or (kind, fold) not in FULL_CONTINUE_CASES):
        raise ValueError("Unapproved continuation case/fold")
    import numpy as np

    if tf_module is None:
        import tensorflow as tf_module
    tf = tf_module
    c = load_config()
    indices = arrays["inner_indices"]
    inner_x = arrays["train_x"][indices]
    inner_y = arrays["train_y"][indices]
    inner_preflight = training_resource_check()
    model = make_model(tf, kind, inner_x)
    callback = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", mode="min", patience=c["patience"],
        min_delta=c["min_delta"], restore_best_weights=True,
    )
    cap = c["pilot_epochs"] if phase == "pilot" else c["maximum_epochs"]
    started = time.monotonic()
    history = model.fit(
        inner_x, inner_y, validation_data=(arrays["stop_x"], arrays["stop_y"]),
        epochs=cap, batch_size=c["batch_size"], shuffle=True, verbose=0,
        callbacks=[callback],
    )
    inner_seconds = time.monotonic() - started
    losses = np.asarray(history.history.get("val_loss", []), dtype=float)
    training_losses = np.asarray(history.history.get("loss", []), dtype=float)
    if (
        losses.ndim != 1 or not 0 < len(losses) <= cap
        or not np.isfinite(losses).all()
        or training_losses.shape != losses.shape
        or not np.isfinite(training_losses).all()
    ):
        raise ValueError("Nonfinite/incomplete inner validation")
    best_loss = math.inf
    best_epoch = 0
    for epoch, loss in enumerate(losses, 1):
        if loss < best_loss - c["min_delta"]:
            best_loss = float(loss)
            best_epoch = epoch
    result = {
        "epochs_ran": len(losses), "best_epoch": best_epoch,
        "inner_fit_seconds": inner_seconds,
        "inner_normalization_sha256": hashlib.sha256(inner_x.tobytes()).hexdigest(),
        "refit_performed": False, "refit_epochs": 0,
        "inner_preflight": inner_preflight,
    }
    if phase == "pilot":
        return result, None
    del model
    result["refit_preflight"] = training_resource_check()
    final = make_model(tf, kind, arrays["train_x"])
    start = time.monotonic()
    refit_history = final.fit(
        arrays["train_x"], arrays["train_y"], epochs=best_epoch,
        batch_size=c["batch_size"], shuffle=True, verbose=0,
    )
    refit_losses = np.asarray(refit_history.history.get("loss", []), dtype=float)
    if refit_losses.shape != (best_epoch,) or not np.isfinite(refit_losses).all():
        raise ValueError("Incomplete/nonfinite final refit")
    result.update(
        refit_performed=True, refit_epochs=best_epoch,
        refit_seconds=time.monotonic() - start,
        refit_normalization_sha256=hashlib.sha256(arrays["train_x"].tobytes()).hexdigest(),
    )
    predictions = np.asarray(
        final.predict(arrays["eval_x"], batch_size=c["batch_size"], verbose=0),
        dtype=np.float32,
    ).reshape(-1)
    if predictions.shape != (len(arrays["eval_x"]),) or not np.isfinite(predictions).all():
        raise ValueError("Invalid outer predictions")
    return result, predictions


def worker(scratch, *, execute_authorized=False):
    """Child does no CSV/pandas protocol preparation; no outer targets transferred."""
    if not execute_authorized:
        raise PermissionError("Authorized worker flag required")
    scratch = Path(scratch)
    stage = "worker_startup"
    try:
        scratch = scratch.resolve()
        spec_path = scratch / "spec.json"
        if spec_path.is_symlink() or spec_path.stat().st_size > 65536:
            raise ValueError("Unsafe worker specification")
        spec = json.loads(spec_path.read_text())
        base = spec["base_binding"]
        phase = spec["phase"]
        reviewed = spec.get("reviewed_pilot")
        attempt_id = spec.get("attempt_id")
        static_integrity(base, check_main_runtime=False)
        bound_base = (
            phase_binding(base, phase, reviewed)
            if attempt_id is None else
            phase_binding(base, phase, reviewed, attempt_id=attempt_id)
        )
        out, binding, ledger = read_phase(bound_base, worker_key=spec["key"])
        if scratch.parent != out or Path.cwd().resolve() != scratch:
            raise ValueError("Worker outside its claimed private directory")
        stage = "transfer_validation"
        if ledger["cases"][spec["key"]].get("transfer_sha256") != spec["transfer_sha256"]:
            raise ValueError("Transfer lacks coordinator's active ledger receipt")
        manifest, arrays = read_transfer(scratch, spec["transfer_sha256"], binding, spec["key"])
        kind = manifest["case"]
        if phase == "full-continue" and (kind, manifest["fold"]) not in FULL_CONTINUE_CASES:
            raise ValueError("Unapproved continuation case/fold")
        stage = "runtime_validation"
        worker_runtime_integrity(base, kind)
        profile = "main" if kind == CASES[2] else "tensorflow"
        import numpy as np
        from reliabilityml.evaluation_supervisor import process_affinity
        from threadpoolctl import threadpool_limits, threadpool_info

        stage = "cpu_affinity"
        if process_affinity().bit_count() > 4:
            raise RuntimeError("Worker affinity unavailable")
        random.seed(42)
        np.random.seed(42)
        start = time.monotonic()
        with threadpool_limits(limits=4):
            if kind == CASES[2]:
                stage = "runtime_validation"
                legacy._frozen()
                from sklearn.ensemble import RandomForestRegressor

                stage = "resource_check"
                fit_preflight = training_resource_check()
                stage = "training"
                model = RandomForestRegressor(**load_config()["rf"])
                model.fit(arrays["train_x"], arrays["train_y"])
                predictions = None
                if phase in ("full", "full-continue"):
                    predictions = np.asarray(model.predict(arrays["eval_x"]), dtype=np.float32)
                    if predictions.shape != (manifest["identity"]["sample_count"],) or not np.isfinite(predictions).all():
                        raise ValueError("Invalid RF predictions")
                training = {
                    "fit_seconds": time.monotonic() - start,
                    "matched_training_rows": int(len(arrays["train_y"])),
                    "fit_preflight": fit_preflight,
                }
            else:
                stage = "tensorflow_import"
                if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
                    raise RuntimeError("GPU must be disabled before TensorFlow import")
                import tensorflow as tf

                if tf.sysconfig.get_build_info().get("is_cuda_build") is not False:
                    raise RuntimeError("CPU-only TensorFlow build required")
                tf.config.set_visible_devices([], "GPU")
                tf.config.threading.set_intra_op_parallelism_threads(4)
                tf.config.threading.set_inter_op_parallelism_threads(1)
                tf.config.experimental.enable_op_determinism()
                if tf.config.get_visible_devices("GPU"):
                    raise RuntimeError("Unexpected GPU visibility")
                stage = "training"
                training, predictions = train_neural(
                    arrays, kind, phase, execute_authorized=True, tf_module=tf,
                    **({"fold": manifest["fold"]} if phase == "full-continue" else {}),
                )
            stage = "result_validation"
            pools = [
                {"internal_api": p.get("internal_api"), "num_threads": p["num_threads"]}
                for p in threadpool_info()
            ]
            if any(p["num_threads"] > 4 for p in pools):
                raise RuntimeError("Worker numerical thread pools exceed limit")
        result = {
            "status": "PASS", "case": kind, "fold": manifest["fold"],
            "training": training, "threadpools": pools, "runtime": runtime(profile),
            "worker_seconds": time.monotonic() - start,
        }
        if phase in ("full", "full-continue"):
            if (
                predictions is None
                or predictions.shape != (manifest["identity"]["sample_count"],)
                or not np.isfinite(predictions).all()
            ):
                raise ValueError("Invalid predictions")
            with (scratch / "predictions.npy").open("xb") as stream:
                np.save(stream, predictions, allow_pickle=False)
            result["predictions_sha256"] = legacy.byte_hash(scratch / "predictions.npy")
        legacy.atomic_json(scratch / "worker.json", result)
        return result
    except Exception as error:
        _record_worker_failure(
            scratch, getattr(error, "fd003_failure_stage", stage), error,
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
