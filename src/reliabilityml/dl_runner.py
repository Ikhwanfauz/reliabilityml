"""Frozen CPU sequence comparison. Import/default CLI never fit or activate budgets.

The coordinator alone reads FD001 and runs the original frozen-runtime checks.
The TensorFlow worker receives bounded numeric arrays, never outer-check labels.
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
import shutil
import subprocess
import sys
import tempfile
import time

from reliabilityml import ablation_runner as legacy

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/evaluation/fd001-dl-v1.json"
CONFIG_ANCHOR = "801f5443c857162e59554cdd96f1c7471132a04e13b7241c488ad1741f4fe4ec"
CASES = ("lstm32", "gru32", "rf48-matched")
SOURCE_FILES = ("src/reliabilityml/dl_runner.py", "scripts/run_fd001_dl.py",
                "src/reliabilityml/ablation_runner.py", "src/reliabilityml/evaluation_supervisor.py")


def load_config():
    value = json.loads(CONFIG.read_text())
    if legacy.canonical_hash(value) != CONFIG_ANCHOR:
        raise ValueError("Unapproved deep-learning configuration")
    return value


def matrix(phase):
    c = load_config()
    if phase == "pilot":
        return [(case, 1, c["pilot_worker_seconds"]) for case in CASES[:2]]
    if phase == "full":
        return [(case, fold, c["rf_worker_seconds"] if case == CASES[2] else c["neural_worker_seconds"])
                for fold in (1, 2, 3) for case in CASES]
    raise ValueError("Unknown phase")


def case_key(case, fold):
    return f"{case}-f{fold}"


class DLBudget(legacy.BatchBudget):
    def limit(self):
        return load_config()[self.binding["phase"] + "_budget_seconds"]

    def _allowed_cases(self):
        return {case_key(case, fold): cap for case, fold, cap in matrix(self.binding["phase"])}


def paths(phase):
    matrix(phase)
    base = ROOT / "evidence"
    name = "m02-c-v1-" + phase
    result = (base / name, base / (name + ".claim.json"), base / "m02-b-execution.lock")
    if any(p.resolve() != p or p.is_symlink() or not p.is_relative_to(ROOT) for p in result):
        raise ValueError("Unsafe execution namespace")
    return result


def run_case_worker(arrays, identity, base, binding, case, fold, out, budget, interpreter, reviewed_pilot=None):
    """One supervised fit case; raw arrays/predictions exist only in disposable scratch."""
    import numpy as np
    from reliabilityml.evaluation_supervisor import bounded_environment, supervise
    phase = binding["phase"]; key = case_key(case, fold)
    cap = budget._allowed_cases()[key]
    timeout = min(cap, budget.wall_remaining()-5)
    if timeout <= 0:
        raise RuntimeError("Phase budget exhausted before worker")
    scratch_manager = tempfile.TemporaryDirectory(prefix="scratch-", dir=out)
    deadline = time.monotonic()+timeout+5
    try:
        scratch = Path(scratch_manager.name)
        digest = write_transfer(scratch, selected_arrays(arrays, case, phase), binding, case, fold, identity)
        budget.data["cases"][key]["transfer_sha256"] = digest; budget.checkpoint()
        legacy.atomic_json(scratch / "spec.json", {"base_binding": base, "phase": phase, "key": key,
                           "transfer_sha256": digest, "reviewed_pilot": reviewed_pilot})
        env = bounded_environment(ROOT, scratch, threads=4)
        env.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1",
                   TF_NUM_INTRAOP_THREADS="4", TF_NUM_INTEROP_THREADS="1", TF_DETERMINISTIC_OPS="1",
                   TF_CPP_MIN_LOG_LEVEL="2", PYTHONHASHSEED="42")
        command = [str(sys.executable if case == CASES[2] else interpreter), "-B", "-m",
                   "reliabilityml.dl_runner", "--worker", "--execute-authorized"]
        timeout = min(cap, budget.wall_remaining()-5)
        if timeout <= 0:
            raise RuntimeError("Phase exhausted during transfer")
        deadline = time.monotonic()+timeout+5
        resources = supervise(command, cwd=scratch, environment=env, timeout=timeout, threads=4)
        controls(resources, cap)
        p = scratch / "worker.json"
        if p.is_symlink() or p.stat().st_size > 65536:
            raise ValueError("Unsafe worker result")
        result = json.loads(p.read_text())
        allowed = {"status", "case", "fold", "training", "threadpools", "runtime", "worker_seconds", "predictions_sha256"}
        if not set(result).issubset(allowed) or not {"training", "threadpools", "runtime", "worker_seconds"}.issubset(result):
            raise ValueError("Unexpected worker result schema")
        if result.get("status") != "PASS" or (result.get("case"), result.get("fold")) != (case, fold):
            raise ValueError("Worker result identity mismatch")
        predictions = None
        if phase == "full":
            p = scratch / "predictions.npy"
            if p.is_symlink() or p.stat().st_size > 4096 or legacy.byte_hash(p) != result["predictions_sha256"]:
                raise ValueError("Prediction transfer mismatch")
            with p.open("rb") as stream:
                if np.lib.format.read_magic(stream) != (1, 0):
                    raise ValueError("Unexpected prediction format")
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=1024)
                if fortran or shape != (identity["sample_count"],) or dtype != np.dtype("float32") or stream.tell()+4*identity["sample_count"] != p.stat().st_size:
                    raise ValueError("Prediction schema mismatch")
            predictions = np.load(p, allow_pickle=False)
            if not np.isfinite(predictions).all():
                raise ValueError("Nonfinite predictions")
        result.pop("predictions_sha256", None)
        return {**result, "resources": resources}, predictions
    finally:
        deadline = min(deadline, time.monotonic()+5)
        while True:
            try:
                scratch_manager.cleanup(); break
            except PermissionError:
                if time.monotonic() >= deadline:
                    raise RuntimeError("Scratch cleanup exceeded allowance")
                time.sleep(min(.02, max(0, deadline-time.monotonic())))


def finalize(out, budget):
    if (out / "finalized.json").exists() or budget.wall_remaining() <= 0:
        raise RuntimeError("Refusing late or duplicate finalization")
    if set(budget.data["cases"]) != set(budget._allowed_cases()) or any(v["status"] != "PASS" for v in budget.data["cases"].values()):
        raise ValueError("Cannot finalize incomplete phase")
    legacy.atomic_json(out / "finalized.json", {"finished": budget.clock(),
                       "budget_sha256": legacy.byte_hash(out / "budget.json"),
                       "summary_sha256": legacy.byte_hash(out / "summary.json"),
                       "case_sha256": {key: legacy.byte_hash(out / (key + ".json")) for key in budget.data["cases"]}})


def run(raw_dir, phase="pilot", *, execute_authorized=False, create=False, resume=False, reviewed_pilot=None):
    if not execute_authorized:
        raise PermissionError("Separate CEO phase execution approval required")
    if create == resume:
        raise ValueError("Select exactly exclusive creation or intact unfinished resume")
    interpreter = tf_interpreter(); c = load_config()
    raw = Path(raw_dir).resolve(); out, claim, lock = paths(phase)
    if not raw.is_dir() or raw.is_relative_to(ROOT / "evidence") or (ROOT / "evidence").is_relative_to(raw):
        raise ValueError("Separate approved read-only raw directory required")
    with legacy.ExecutionLock(lock) as shared:
        if create and (out.exists() or claim.exists()):
            raise FileExistsError("Phase allocation already consumed")
        ready = preflight(raw, interpreter, phase, reviewed_pilot)
        if not ready["execution_ready"]:
            raise RuntimeError("Preflight blocked; no allocation created")
        base = base_binding(interpreter); binding = phase_binding(base, phase, reviewed_pilot)
        out, bound = create_phase(binding, shared) if create else read_phase(binding)[:2]
        with DLBudget(out, bound, execution_lock=shared, require_existing=True) as budget:
            records = [json.loads((out / (key + ".json")).read_text()) for key in budget.data["cases"]]
            needed = sum(cap+5 for case, fold, cap in matrix(phase) if case_key(case, fold) not in budget.data["cases"])
            if needed > min(budget.limit()-budget.data["reserved_seconds"], budget.wall_remaining()):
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
                if phase == "full":
                    current = finalized_pilot(base)
                    if {k: v for k, v in current.items() if k != "reports"} != bound["pilot_reference"]:
                        raise ValueError("Finalized pilot changed")
                budget.begin(key, cap)
                try:
                    history, frozen = legacy.load_training_protocol(raw)
                    membership = frozen["splits.json"]["folds"][fold-1]
                    if inner_membership(membership) != c["inner_memberships"][str(fold)]:
                        raise ValueError("Inner engine memberships changed")
                    arrays, targets, identity = prepare_fold(history, membership, frozen["endpoints.json"]["contexts"][f"cv_fold_{fold}"])
                    result, predictions = run_case_worker(arrays, identity, base, bound, case, fold, out, budget, interpreter, reviewed_pilot)
                    if phase == "full":
                        import numpy as np
                        from reliabilityml.evaluation_metrics import endpoint_metrics
                        if predictions is None or predictions.shape != targets.shape or not np.isfinite(predictions).all():
                            raise ValueError("Invalid prediction vector")
                        clipped = np.maximum(predictions, 0)
                        result.update(raw=endpoint_metrics(targets, predictions), zero_clipped=endpoint_metrics(targets, clipped),
                                      clipping={"changed_count": int((predictions < 0).sum()), "raw_minimum": float(predictions.min()), "maximum_adjustment": float((clipped-predictions).max())})
                    result.update(identity)
                    result.update(phase=phase, assessment=c["pilot_use"] if phase == "pilot" else c["assessment"])
                    legacy._compatible(records, result)
                    for other in records:
                        if other["fold"] == fold and any(other[k] != result[k] for k in ("inner_membership_sha256", "inner_endpoint_keys_sha256")):
                            raise ValueError("Unequal inner protocol")
                    if legacy.byte_hash(raw / "train_FD001.txt") != base["dataset_sha256"]:
                        raise ValueError("Training dataset changed")
                except Exception as error:
                    result = {"status": "FAIL", "case": case, "fold": fold, "phase": phase,
                              "error_category": "worker_or_protocol_failure", "error_type": type(error).__name__}
                result.update(reproducibility=bound, preflight=hardware)
                p = out / (key + ".json")
                if p.exists():
                    raise ValueError("Case evidence already exists")
                legacy.atomic_json(p, result); budget.finish(key, result["status"], legacy.byte_hash(p))
                if result["status"] != "PASS":
                    raise RuntimeError("Case failed; no automatic retry")
                records.append(result)
            if phase == "pilot":
                summary = {"phase": phase, "use": c["pilot_use"], "ranking": None, "case_count": 2,
                           "pilot_result_sha256": {key: state["result_sha256"] for key, state in budget.data["cases"].items()},
                           "full_requires_separate_approval_and_resource_review": True}
            else:
                summary = legacy.summarize(records, "full", cases=CASES)
                summary["historical_all_cycle_rf48_context_only"] = json.loads((ROOT / "evidence/m02-b-batch1-attempt-2/full-summary.json").read_text())["models"]["rf48"]
                summary["comparison_note"] = "Matched cycle>=30 RF48 is the fair comparator; historical all-cycle RF48 is context only"
            static_integrity(base)
            summary.update(reproducibility=bound, reserved_seconds=budget.data["reserved_seconds"],
                           remaining_at_summary_seconds=budget.wall_remaining(),
                           limitations=["RAM monitoring-only", "Reused CV selection bias; not independent generalization", "No official-test or outer-20 assessment", "CPU affinity/pools limited to four; helper threads can exceed four"])
            legacy.atomic_json(out / "summary.json", summary); budget.checkpoint(); finalize(out, budget)
            return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--execute-authorized", action="store_true")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--create-attempt", action="store_true")
    actions.add_argument("--resume-attempt", action="store_true")
    parser.add_argument("--review-pilot-sha")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        if not args.execute_authorized:
            parser.error("Explicit supervised worker approval required")
        worker(Path.cwd(), execute_authorized=True)
        return 0
    if not args.execute_authorized:
        if args.create_attempt or args.resume_attempt:
            parser.error("No allocation without execution approval")
        print(json.dumps(preflight(args.raw_dir, phase=args.phase, reviewed_pilot=args.review_pilot_sha), allow_nan=False))
        return 0
    if args.raw_dir is None:
        parser.error("Approved read-only training directory required")
    result = run(args.raw_dir, args.phase, execute_authorized=True, create=args.create_attempt,
                 resume=args.resume_attempt, reviewed_pilot=args.review_pilot_sha)
    print(json.dumps(result, allow_nan=False))
    return 0


def runtime(profile):
    expected = load_config()[profile + "_runtime"]
    return {name: platform.python_version() if name == "python" else version(name) for name in expected}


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
    result = subprocess.run([str(interpreter), "-I", "-B", "-c", code], capture_output=True,
                            text=True, timeout=30, check=True, env=env)
    info = json.loads(result.stdout)
    if info != {"runtime": load_config()["tensorflow_runtime"], "cpu_build": True}:
        raise ValueError("Unapproved TensorFlow runtime/build")
    return info


def static_integrity(binding):
    """Worker proof of coordinator protocol; does not waive its runtime check."""
    if binding["config_sha256"] != legacy.byte_hash(CONFIG):
        raise ValueError("Configuration changed")
    load_config()
    for name, digest in binding["source_sha256"].items():
        p = (ROOT / name).resolve()
        if not p.is_relative_to(ROOT) or legacy.byte_hash(p) != digest:
            raise ValueError("Source changed")
    for name, digest in binding["frozen_file_sha256"].items():
        if legacy.byte_hash(ROOT / "configs/evaluation/fd001-v1" / name) != digest:
            raise ValueError("Frozen artifact changed")
    if binding["main_runtime"] != load_config()["main_runtime"]:
        raise ValueError("Coordinator runtime receipt mismatch")
    dataset = json.loads((ROOT / "configs/evaluation/fd001-v1/dataset.json").read_text())
    if binding["dataset_sha256"] != dataset["files"]["train_FD001.txt"]["sha256"]:
        raise ValueError("Training dataset receipt mismatch")
    for name, digest in dataset["provenance"]["source_sha256"].items():
        if legacy.text_hash(ROOT / name) != digest:
            raise ValueError("Frozen feature/protocol source changed")


def base_binding(interpreter):
    legacy._frozen()  # exact original Python/numpy/pandas/sklearn environment
    if runtime("main") != load_config()["main_runtime"]:
        raise ValueError("Coordinator runtime mismatch")
    tf_info = inspect_tf_runtime(interpreter)
    frozen = ROOT / "configs/evaluation/fd001-v1"
    dataset = json.loads((frozen / "dataset.json").read_text())
    return {"protocol": "fd001-dl-v1", "config_sha256": legacy.byte_hash(CONFIG),
            "source_sha256": {name: legacy.byte_hash(ROOT / name) for name in SOURCE_FILES},
            "frozen_file_sha256": {p.name: legacy.byte_hash(p) for p in frozen.glob("*.json")},
            "dataset_sha256": dataset["files"]["train_FD001.txt"]["sha256"],
            "main_runtime": runtime("main"), "tensorflow_runtime": tf_info["runtime"],
            "main_interpreter_sha256": legacy.byte_hash(sys.executable),
            "tensorflow_interpreter_sha256": legacy.byte_hash(interpreter)}


def inner_membership(membership):
    import numpy as np
    ids = np.random.default_rng(42 + membership["fold"]).permutation(sorted(membership["fit_ids"])).tolist()
    n = math.ceil(len(ids) * .2)
    return {"training_ids": sorted(ids[n:]), "stopping_ids": sorted(ids[:n])}


def prepare_fold(history, membership, context):
    """Main runtime only. Window/RF row keys match; labels stay out of features."""
    import numpy as np
    import pandas as pd
    from reliabilityml.evaluation_foundation import observation_inputs, truncate_at_endpoints
    from reliabilityml.evaluation import select_observation_rows
    from reliabilityml.windows import build_windows
    from reliabilityml.features import build_std_features
    if context["dataset_partition"] != "train" or set(membership["fit_ids"]) & set(membership["check_ids"]):
        raise ValueError("Overlapping/invalid outer partitions")
    inner = inner_membership(membership)
    clean = observation_inputs(history)
    fit = clean.loc[clean.engine_id.isin(membership["fit_ids"])].copy()
    if len(fit) != membership["fit_rows"] or sorted(fit.engine_id.unique().tolist()) != sorted(membership["fit_ids"]):
        raise ValueError("Outer training eligibility mismatch")
    keys = pd.DataFrame(context["endpoints"])[["engine_id", "cycle"]]
    if keys.engine_id.duplicated().any() or set(keys.engine_id) != set(membership["check_ids"]):
        raise ValueError("Incomplete outer endpoints")
    check = truncate_at_endpoints(clean.loc[clean.engine_id.isin(membership["check_ids"])], keys)
    x, ends = build_windows(fit, 30)
    training_keys = fit.loc[ends, ["engine_id", "cycle"]]
    identity = {"training_keys_sha256": legacy.canonical_hash(training_keys.to_dict(orient="records")),
                "endpoint_keys_sha256": legacy.canonical_hash(keys.to_dict(orient="records")),
                "fit_rows": len(ends), "sample_count": len(keys), "check_engine_ids": keys.engine_id.tolist(),
                "inner_membership_sha256": legacy.canonical_hash(inner)}
    if context["common_training_window_rows"] != len(ends) or context["common_training_window_keys_sha256"] != identity["training_keys_sha256"]:
        raise ValueError("Frozen common training-window keys changed")
    if context["common_30_cycle_count"] != len(keys) or context["common_30_cycle_keys_sha256"] != identity["endpoint_keys_sha256"]:
        raise ValueError("Frozen common evaluation endpoints changed")
    final = history.groupby("engine_id").cycle.max()
    y = (fit.loc[ends].engine_id.map(final) - fit.loc[ends].cycle).to_numpy(dtype=np.float32)
    stopping = fit.loc[fit.engine_id.isin(inner["stopping_ids"])].copy()
    # Inner endpoints are derived solely from inner-stopping engines, never outer check.
    stopping["rul"] = stopping.engine_id.map(final) - stopping.cycle
    stop_keys = select_observation_rows(stopping, seed=42 + membership["fold"])[["engine_id", "cycle"]]
    lookup = {tuple(k): i for i, k in enumerate(training_keys.itertuples(index=False, name=None))}
    stop_positions = np.asarray([lookup[k] for k in stop_keys.itertuples(index=False, name=None)], dtype=np.int64)
    inner_positions = np.flatnonzero(training_keys.engine_id.isin(inner["training_ids"]).to_numpy()).astype(np.int64)
    xc, check_ends = build_windows(check, 30)
    check_rows = check.loc[check_ends, ["engine_id", "cycle"]]
    check_lookup = {tuple(k): i for i, k in enumerate(check_rows.itertuples(index=False, name=None))}
    positions = [check_lookup[k] for k in keys.itertuples(index=False, name=None)]
    rf_fit = build_std_features(fit).loc[ends].to_numpy(dtype=np.float32)
    rf_all = build_std_features(check).loc[check_ends].to_numpy(dtype=np.float32)
    identity.update(inner_training_rows=len(inner_positions), inner_endpoint_keys_sha256=legacy.canonical_hash(stop_keys.to_dict(orient="records")))
    arrays = {"train_x": x, "train_y": y, "inner_indices": inner_positions,
              "stop_x": x[stop_positions], "stop_y": y[stop_positions],
              "eval_x": xc[positions], "rf_x": rf_fit, "rf_eval_x": rf_all[positions]}
    targets = (keys.engine_id.map(final) - keys.cycle).to_numpy(dtype=np.float64)
    return arrays, targets, identity


def selected_arrays(arrays, case, phase):
    if case == "rf48-matched":
        return {name: arrays[key] for name, key in (("train_x", "rf_x"), ("train_y", "train_y"), ("eval_x", "rf_eval_x"))}
    names = ["train_x", "train_y", "inner_indices", "stop_x", "stop_y"]
    if phase == "full":
        names.append("eval_x")
    return {name: arrays[name] for name in names}


def validate_arrays(arrays, case, phase, identity):
    import numpy as np
    neural = case != "rf48-matched"
    expected = {"train_x", "train_y", "inner_indices", "stop_x", "stop_y"} if neural else {"train_x", "train_y", "eval_x"}
    if phase == "full" and neural:
        expected.add("eval_x")
    if set(arrays) != expected:
        raise ValueError("Transfer must exclude outer labels and unexpected arrays")
    n = identity["fit_rows"]; m = identity["sample_count"]
    if not 0 < n <= 20000 or not 0 < m <= 100:
        raise ValueError("Transfer row limits")
    for name, value in arrays.items():
        if value.dtype != (np.dtype("int64") if name == "inner_indices" else np.dtype("float32")) or not np.isfinite(value).all():
            raise ValueError("Transfer dtype/nonfinite values")
    shape = (30, 18) if neural else (48,)
    if arrays["train_x"].shape != (n, *shape) or arrays["train_y"].shape != (n,) or (arrays["train_y"] < 0).any():
        raise ValueError("Training shape/target mismatch")
    if "eval_x" in arrays and arrays["eval_x"].shape != (m, *shape):
        raise ValueError("Outer evaluation shape mismatch")
    if neural:
        indices = arrays["inner_indices"]
        if indices.ndim != 1 or len(indices) != identity["inner_training_rows"] or not 0 < len(indices) < n or len(np.unique(indices)) != len(indices) or (indices < 0).any() or (indices >= n).any():
            raise ValueError("Invalid inner training indices")
        if arrays["stop_x"].ndim != 3 or arrays["stop_x"].shape[1:] != shape or arrays["stop_y"].shape != (len(arrays["stop_x"]),) or not 0 < len(arrays["stop_y"]) <= 20 or (arrays["stop_y"] < 0).any():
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
        descriptions[name] = {"sha256": legacy.byte_hash(p), "shape": list(value.shape), "dtype": str(value.dtype)}
    manifest = {"schema_version": 1, "binding": binding, "case": case, "fold": fold,
                "identity": identity, "arrays": descriptions}
    legacy.atomic_json(scratch / "transfer.json", manifest)
    return legacy.byte_hash(scratch / "transfer.json")


def read_transfer(scratch, expected_sha, binding, key):
    import numpy as np
    c = load_config(); manifest_path = scratch / "transfer.json"
    if manifest_path.is_symlink() or manifest_path.stat().st_size > 65536 or legacy.byte_hash(manifest_path) != expected_sha:
        raise ValueError("Transfer manifest hash/size mismatch")
    manifest = json.loads(manifest_path.read_text())
    if set(manifest) != {"schema_version", "binding", "case", "fold", "identity", "arrays"} or manifest["schema_version"] != 1 or manifest["binding"] != binding or case_key(manifest["case"], manifest["fold"]) != key:
        raise ValueError("Transfer identity mismatch")
    arrays = {}; total = 0
    for name, info in manifest["arrays"].items():
        if name not in {"train_x", "train_y", "inner_indices", "stop_x", "stop_y", "eval_x"}:
            raise ValueError("Unexpected payload name")
        if set(info) != {"sha256", "shape", "dtype"}:
            raise ValueError("Unexpected payload description")
        p = scratch / (name + ".npy"); total += p.stat().st_size
        if p.is_symlink() or not p.resolve().is_relative_to(scratch) or p.stat().st_size > c["maximum_array_bytes"] or total > c["maximum_transfer_bytes"] or legacy.byte_hash(p) != info["sha256"]:
            raise ValueError("Transfer bytes/hash mismatch")
        # Validate the header and actual byte length BEFORE any array allocation.
        with p.open("rb") as stream:
            v = np.lib.format.read_magic(stream)
            if v not in ((1, 0), (2, 0)):
                raise ValueError("Unsupported numeric format")
            reader = np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0
            shape, fortran, dtype = reader(stream, max_header_size=4096)
            if fortran or list(shape) != info["shape"] or str(dtype) != info["dtype"] or dtype not in (np.dtype("float32"), np.dtype("int64")) or len(shape) > 3 or any(type(d) is not int or not 0 < d <= 20000 for d in shape) or math.prod(shape)*dtype.itemsize > c["maximum_array_bytes"] or stream.tell()+math.prod(shape)*dtype.itemsize != p.stat().st_size:
                raise ValueError("Unsafe/truncated NPY header")
        arrays[name] = np.load(p, allow_pickle=False)
    validate_arrays(arrays, manifest["case"], binding["phase"], manifest["identity"])
    return manifest, arrays


def phase_binding(base, phase, reviewed_pilot=None):
    matrix(phase)
    result = {**base, "phase": phase}
    if phase == "full":
        reference = finalized_pilot(base)
        if reviewed_pilot != reference["finalized_sha256"]:
            raise PermissionError("Separate full approval and exact finalized pilot resource review required")
        capacity_projection(reference["reports"])
        result["pilot_reference"] = {k: v for k, v in reference.items() if k != "reports"}
    return result


def create_phase(binding, shared, *, clock=None):
    phase = binding["phase"]; out, claim, lock = paths(phase)
    if not isinstance(shared, legacy.ExecutionLock) or not shared.held or shared.path != lock:
        raise RuntimeError("Held global execution lock required")
    if out.exists() or claim.exists():
        raise FileExistsError("Phase allowance already consumed; never reset")
    if phase == "full":
        reference = finalized_pilot({k: v for k, v in binding.items() if k not in ("phase", "pilot_reference")})
        if binding.get("pilot_reference") != {k: v for k, v in reference.items() if k != "reports"}:
            raise ValueError("Pilot review binding changed")
        capacity_projection(reference["reports"])
    now = time.time() if clock is None else clock()
    if type(now) not in (float, int) or not math.isfinite(now) or now < 0:
        raise ValueError("Invalid allocation clock")
    value = {"version": 1, "phase": phase, "started": now,
             "budget_seconds": load_config()[phase + "_budget_seconds"], "binding": binding}
    with claim.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, allow_nan=False); stream.flush(); os.fsync(stream.fileno())
    out.mkdir()
    bound = {**binding, "claim_sha256": legacy.byte_hash(claim)}
    legacy.atomic_json(out / "budget.json", {"version": 1, "binding": bound, "started": now,
                       "last_seen": now, "reserved_seconds": 0, "cases": {}})
    return out, bound


def read_phase(binding, *, worker_key=None, finalized=False, clock=None):
    phase = binding["phase"]; out, claim_path, _ = paths(phase)
    if not out.is_dir() or not claim_path.is_file() or not (out / "budget.json").is_file() or list(out.glob("*.pending")):
        raise RuntimeError("Missing/incomplete phase state; no recreation")
    for p in (claim_path, out / "budget.json"):
        if p.is_symlink():
            raise ValueError("Unsafe phase state")
    claim = json.loads(claim_path.read_text()); data = json.loads((out / "budget.json").read_text())
    now = time.time() if clock is None else clock(); started = claim.get("started")
    limit = load_config()[phase + "_budget_seconds"]
    if type(started) not in (int, float) or not math.isfinite(started) or not math.isfinite(now) or now < started or (not finalized and now-started >= limit):
        raise RuntimeError("Phase expired or clock invalid")
    if claim != {"version": 1, "phase": phase, "started": started, "budget_seconds": limit, "binding": binding}:
        raise ValueError("Changed phase binding")
    bound = {**binding, "claim_sha256": legacy.byte_hash(claim_path)}
    if data["binding"] != bound or data["started"] != started or data["version"] != 1:
        raise ValueError("Ledger/claim mismatch")
    checker = DLBudget(out, bound, clock=lambda: now); checker.data = data; checker._validate()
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
            if r["status"] != "PASS" or r["reproducibility"] != bound or case_key(r["case"], r["fold"]) != key:
                raise ValueError("Completed evidence identity mismatch")
    complete = set(data["cases"]) == set(checker._allowed_cases()) and not unfinished
    if finalized:
        final_path = out / "finalized.json"; summary_path = out / "summary.json"
        if not complete or not final_path.is_file() or final_path.is_symlink() or not summary_path.is_file() or summary_path.is_symlink():
            raise RuntimeError("Finalized complete phase required")
        receipt = json.loads(final_path.read_text()); finished = receipt["finished"]
        if type(finished) not in (int, float) or not math.isfinite(finished) or not started <= data["last_seen"] <= finished < started + limit or finished > now:
            raise ValueError("Invalid phase finalization time")
        expected = {"finished": finished, "budget_sha256": legacy.byte_hash(out / "budget.json"),
                    "summary_sha256": legacy.byte_hash(summary_path),
                    "case_sha256": {k: legacy.byte_hash(out / (k + ".json")) for k in data["cases"]}}
        if receipt != expected:
            raise ValueError("Finalized hashes changed")
    elif complete and worker_key is None:
        raise RuntimeError("Complete/finalization-interrupted phase cannot reactivate")
    return out, bound, data


def finalized_pilot(base):
    out, _, data = read_phase({**base, "phase": "pilot"}, finalized=True)
    reports = [json.loads((out / (case_key(case, fold) + ".json")).read_text()) for case, fold, _ in matrix("pilot")]
    for report in reports:
        controls(report["resources"], 360)
    return {"finalized_sha256": legacy.byte_hash(out / "finalized.json"),
            "budget_sha256": legacy.byte_hash(out / "budget.json"),
            "claim_sha256": legacy.byte_hash(paths("pilot")[1]),
            "case_sha256": {k: v["result_sha256"] for k, v in data["cases"].items()}, "reports": reports}


def capacity_projection(reports):
    if {r["case"] for r in reports} != set(CASES[:2]) or len(reports) != 2:
        raise ValueError("Two engineering pilot reports required")
    estimates = {}
    for r in reports:
        stage = r["training"]
        epochs = stage["epochs_ran"]; seconds = stage["inner_fit_seconds"]
        if type(epochs) is not int or not 0 < epochs <= 5 or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Invalid pilot timing")
        if type(r["fit_rows"]) is not int or type(r["inner_training_rows"]) is not int or not 0 < r["inner_training_rows"] < r["fit_rows"] <= 20000:
            raise ValueError("Invalid pilot eligibility counts")
        ratio = r["fit_rows"] / r["inner_training_rows"]
        estimate = 1.5 * seconds/epochs * 20 * (1+ratio) + max(0, r["resources"]["wall_seconds"]-seconds) + 5
        if not math.isfinite(estimate) or estimate > 600:
            raise RuntimeError("Pilot projection exceeds full neural-case deadline")
        estimates[r["case"]] = estimate
    if 3 * sum(estimates.values()) + 375 > 4500:
        raise RuntimeError("Pilot projection exceeds complete full budget")
    return estimates


def controls(resources, cap):
    numbers = [resources[k] for k in ("wall_seconds", "timeout_seconds", "allowed_logical_cpus", "peak_job_commit_bytes")]
    if any(type(n) not in (int, float) or not math.isfinite(n) for n in numbers) or resources["timed_out"] or resources["exit_code"] != 0 or resources["active_processes_after_cleanup"] != 0 or not 0 < resources["timeout_seconds"] <= cap or not 0 <= resources["wall_seconds"] <= cap + 5 or not 0 < resources["allowed_logical_cpus"] <= 4 or resources["peak_job_commit_bytes"] <= 0 or resources["cpu_thread_limit"] != 4:
        raise RuntimeError("Worker deadline/resource/cleanup failure")


def preflight(raw_dir=None, interpreter=None, phase="pilot", reviewed_pilot=None):
    c = load_config()
    hardware = legacy.preflight(c)
    reasons = list(hardware["stop_reasons"])
    free = shutil.disk_usage(ROOT).free
    if free < c["minimum_disk_free_bytes"]:
        reasons.append("insufficient_disk")
    base = None
    try:
        if interpreter is None:
            interpreter = tf_interpreter()
        base = base_binding(interpreter)
        legacy.verify_batch1_reference(); legacy.verify_pilot_reference()
        legacy.read_batch2(legacy.batch2_phase_binding("full", "69755bf74917db16fac747e43b0152a5416ba6aeb8f7b911aa09a1843158612a"), phase="full", finalized=True)
        if raw_dir is None:
            reasons.append("training_dataset_not_supplied")
        else:
            legacy.load_training_protocol(raw_dir)
        binding = phase_binding(base, phase, reviewed_pilot)
        out, claim, _ = paths(phase)
        remaining = c[phase + "_budget_seconds"]
        required = sum(cap+5 for _, _, cap in matrix(phase))
        if out.exists() or claim.exists():
            _, _, data = read_phase(binding)
            remaining = min(remaining-data["reserved_seconds"], remaining-(time.time()-data["started"]))
            required = sum(cap+5 for case, fold, cap in matrix(phase) if case_key(case, fold) not in data["cases"])
        if required > remaining:
            reasons.append("insufficient_phase_budget")
    except (OSError, ValueError, RuntimeError, KeyError, ImportError, subprocess.SubprocessError) as error:
        reasons.append("protocol_runtime_or_phase_unverified:" + type(error).__name__)
        remaining = None; required = None
    return {**hardware, "disk_free_bytes": free, "stop_reasons": reasons, "execution_ready": not reasons,
            "phase": phase, "remaining_seconds": remaining, "required_seconds": required,
            "training_executed": False, "ram_enforcement": "monitoring-only"}


def make_model(tf, kind, training_windows):
    """Only called inside an authorized TensorFlow worker; no legacy edits."""
    c = load_config()
    if kind not in CASES[:2]:
        raise ValueError("Unknown recurrent cell")
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(c["seed"])
    normalizer = tf.keras.layers.Normalization(axis=-1)
    normalizer.adapt(training_windows.reshape(-1, 18))
    cell = tf.keras.layers.LSTM if kind == "lstm32" else tf.keras.layers.GRU
    recurrent = cell(32, dropout=0., recurrent_dropout=0.)
    model = tf.keras.Sequential([tf.keras.Input(shape=(30, 18)), normalizer, recurrent,
                                 tf.keras.layers.Dense(16, activation="relu"), tf.keras.layers.Dense(1)])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001), loss="mae")
    return model


def training_resource_check():
    """Fresh RAM/CPU gate after runtime import and before each fit/refit."""
    report = legacy.preflight(load_config())
    if not report["execution_ready"]:
        raise RuntimeError("Fresh training resource gate blocked")
    return report


def train_neural(arrays, kind, phase, *, execute_authorized=False, tf_module=None):
    if not execute_authorized:
        raise PermissionError("Explicit supervised execution required")
    if kind not in CASES[:2] or phase not in ("pilot", "full"):
        raise ValueError("Unapproved neural case/phase")
    import numpy as np
    if tf_module is None:
        import tensorflow as tf_module
    tf = tf_module; c = load_config()
    indices = arrays["inner_indices"]; inner_x = arrays["train_x"][indices]; inner_y = arrays["train_y"][indices]
    inner_preflight = training_resource_check()
    model = make_model(tf, kind, inner_x)
    callback = tf.keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=3, min_delta=.1, restore_best_weights=True)
    cap = c["pilot_epochs"] if phase == "pilot" else c["maximum_epochs"]
    started = time.monotonic()
    history = model.fit(inner_x, inner_y, validation_data=(arrays["stop_x"], arrays["stop_y"]),
                        epochs=cap, batch_size=256, shuffle=True, verbose=0, callbacks=[callback])
    inner_seconds = time.monotonic()-started
    losses = np.asarray(history.history.get("val_loss", []), dtype=float)
    training_losses = np.asarray(history.history.get("loss", []), dtype=float)
    if losses.ndim != 1 or not 0 < len(losses) <= cap or not np.isfinite(losses).all() or training_losses.shape != losses.shape or not np.isfinite(training_losses).all():
        raise ValueError("Nonfinite/incomplete inner validation")
    # Match EarlyStopping's min_delta rule, not a fresh search over outer outcomes.
    best_loss = math.inf; best_epoch = 0
    for epoch, loss in enumerate(losses, 1):
        if loss < best_loss - .1:
            best_loss = float(loss); best_epoch = epoch
    result = {"epochs_ran": len(losses), "best_epoch": best_epoch, "inner_fit_seconds": inner_seconds,
              "inner_normalization_sha256": hashlib.sha256(inner_x.tobytes()).hexdigest(),
              "refit_performed": False, "refit_epochs": 0, "inner_preflight": inner_preflight}
    if phase == "pilot":
        return result, None  # No outer-evaluation predictions or scores during resource pilot.
    del model
    result["refit_preflight"] = training_resource_check()
    final = make_model(tf, kind, arrays["train_x"])
    start = time.monotonic()
    refit_history = final.fit(arrays["train_x"], arrays["train_y"], epochs=best_epoch, batch_size=256,
                              shuffle=True, verbose=0)  # no validation_data; fixed count
    refit_losses = np.asarray(refit_history.history.get("loss", []), dtype=float)
    if refit_losses.shape != (best_epoch,) or not np.isfinite(refit_losses).all():
        raise ValueError("Incomplete/nonfinite final refit")
    result.update(refit_performed=True, refit_epochs=best_epoch, refit_seconds=time.monotonic()-start,
                  refit_normalization_sha256=hashlib.sha256(arrays["train_x"].tobytes()).hexdigest())
    predictions = np.asarray(final.predict(arrays["eval_x"], batch_size=256, verbose=0), dtype=np.float32).reshape(-1)
    return result, predictions


def worker(scratch, *, execute_authorized=False):
    """Child does no CSV/pandas protocol preparation; no outer targets transferred."""
    if not execute_authorized:
        raise PermissionError("Authorized worker flag required")
    scratch = Path(scratch).resolve()
    spec_path = scratch / "spec.json"
    if spec_path.is_symlink() or spec_path.stat().st_size > 65536:
        raise ValueError("Unsafe worker specification")
    spec = json.loads(spec_path.read_text()); base = spec["base_binding"]; phase = spec["phase"]
    reviewed = spec.get("reviewed_pilot")
    # Current source/config/static frozen integrity plus distinct native-runtime checks.
    static_integrity(base)
    bound_base = phase_binding(base, phase, reviewed)
    out, binding, ledger = read_phase(bound_base, worker_key=spec["key"])
    if scratch.parent != out or Path.cwd().resolve() != scratch:
        raise ValueError("Worker outside its claimed private directory")
    if ledger["cases"][spec["key"]].get("transfer_sha256") != spec["transfer_sha256"]:
        raise ValueError("Transfer lacks coordinator's active ledger receipt")
    manifest, arrays = read_transfer(scratch, spec["transfer_sha256"], binding, spec["key"])
    kind = manifest["case"]; profile = "main" if kind == CASES[2] else "tensorflow"
    if runtime(profile) != load_config()[profile + "_runtime"] or legacy.byte_hash(sys.executable) != base[profile + "_interpreter_sha256"]:
        raise ValueError("Worker interpreter/runtime mismatch")
    import numpy as np
    from reliabilityml.evaluation_supervisor import process_affinity
    from threadpoolctl import threadpool_limits, threadpool_info
    if process_affinity().bit_count() > 4:
        raise RuntimeError("Worker affinity unavailable")
    random.seed(42); np.random.seed(42)
    start = time.monotonic()
    with threadpool_limits(limits=4):
        if kind == CASES[2]:
            legacy._frozen()
            from sklearn.ensemble import RandomForestRegressor
            fit_preflight = training_resource_check()
            model = RandomForestRegressor(**load_config()["rf"])
            model.fit(arrays["train_x"], arrays["train_y"])
            predictions = np.asarray(model.predict(arrays["eval_x"]), dtype=np.float32)
            training = {"fit_seconds": time.monotonic()-start, "matched_training_rows": len(arrays["train_y"]), "fit_preflight": fit_preflight}
        else:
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
            training, predictions = train_neural(arrays, kind, phase, execute_authorized=True, tf_module=tf)
        pools = [{"internal_api": p.get("internal_api"), "num_threads": p["num_threads"]} for p in threadpool_info()]
        if any(p["num_threads"] > 4 for p in pools):
            raise RuntimeError("Worker numerical thread pools exceed limit")
    result = {"status": "PASS", "case": kind, "fold": manifest["fold"], "training": training,
              "threadpools": pools, "runtime": runtime(profile), "worker_seconds": time.monotonic()-start}
    if phase == "full":
        if predictions.shape != (manifest["identity"]["sample_count"],) or not np.isfinite(predictions).all():
            raise ValueError("Invalid predictions")
        with (scratch / "predictions.npy").open("xb") as stream:
            np.save(stream, predictions, allow_pickle=False)
        result["predictions_sha256"] = legacy.byte_hash(scratch / "predictions.npy")
    legacy.atomic_json(scratch / "worker.json", result)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
