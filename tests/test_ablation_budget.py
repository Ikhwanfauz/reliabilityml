import copy
import json
import os
from pathlib import Path
from unittest.mock import Mock
import sys

import pytest

from reliabilityml import ablation_runner as runner


class Clock:
    def __init__(self):
        self.now, self.mono = 1000.0, 0.0
    def wall(self): return self.now
    def monotonic(self): return self.mono
    def advance(self, seconds):
        self.now += seconds
        self.mono += seconds


def budget(tmp_path, clock):
    return runner.BatchBudget(tmp_path, {"synthetic_binding": 1}, clock=clock.wall, monotonic=clock.monotonic)


def test_reservations_persist_without_refund_and_no_duplicate_case(tmp_path):
    clock = Clock()
    with budget(tmp_path, clock) as ledger:
        ledger.begin("pilot-rf33-f1", 60)
        clock.advance(1)
        ledger.finish("pilot-rf33-f1", "PASS", "a"*64)
        assert ledger.data["reserved_seconds"] == 65
    clock.advance(10)
    with budget(tmp_path, clock) as ledger:
        assert ledger.data["reserved_seconds"] == 65
        assert ledger.wall_remaining() == 3589
        with pytest.raises(ValueError): ledger.begin("pilot-rf33-f1", 60)


def test_real_os_concurrent_lock_rejected_and_released(tmp_path):
    clock = Clock()
    with budget(tmp_path, clock):
        with pytest.raises(OSError):
            with budget(tmp_path, clock): pass
    with budget(tmp_path, clock): pass


@pytest.mark.parametrize("state", ["RUNNING", "FAIL"])
def test_interrupted_or_failed_case_blocks_restart(tmp_path, state):
    clock = Clock()
    with budget(tmp_path, clock) as ledger:
        ledger.begin("pilot-rf33-f1", 60)
        if state == "FAIL": ledger.finish("pilot-rf33-f1", "FAIL", "a"*64)
    with pytest.raises(RuntimeError, match="interrupted"):
        with budget(tmp_path, clock): pass
    assert json.loads((tmp_path / "budget.json").read_text())["reserved_seconds"] == 65


def test_restart_cannot_reset_absolute_deadline(tmp_path):
    clock = Clock()
    with budget(tmp_path, clock): pass
    clock.advance(3550)
    with budget(tmp_path, clock) as ledger:
        with pytest.raises(RuntimeError, match="exhausted"):
            ledger.begin("pilot-rf33-f1", 60)


def test_monotonic_deadline_survives_frozen_wall_clock(tmp_path):
    clock = Clock()
    with budget(tmp_path, clock) as ledger:
        clock.mono += 3550
        with pytest.raises(RuntimeError, match="exhausted"):
            ledger.begin("pilot-rf33-f1", 60)


@pytest.mark.parametrize("kind", ["clock_rollback", "binding", "reservation", "corrupt", "pending", "missing_ledger"])
def test_budget_tampering_or_uncertain_restart_fails_closed(tmp_path, kind):
    clock = Clock()
    with budget(tmp_path, clock): pass
    path = tmp_path / "budget.json"
    data = json.loads(path.read_text())
    if kind == "clock_rollback": clock.now -= 1
    elif kind == "binding": data["binding"] = {"other": 2}
    elif kind == "reservation": data["reserved_seconds"] = -1
    elif kind == "corrupt": path.write_text("not json")
    elif kind == "pending": (tmp_path / "budget.json.pending").write_text("incomplete")
    else:
        path.unlink()
        (tmp_path / "pilot-rf33-f1.json").write_text("{}")
    if kind in ("binding", "reservation"): path.write_text(json.dumps(data))
    with pytest.raises((ValueError, RuntimeError)):
        with budget(tmp_path, clock): pass


@pytest.mark.parametrize("key,seconds", [("pilot-rf33-f1", 240), ("full-rf33-f1", 60), ("pilot-rf33-f2", 60), ("unapproved", 60)])
def test_unapproved_reservations_rejected(tmp_path, key, seconds):
    with budget(tmp_path, Clock()) as ledger:
        with pytest.raises(ValueError): ledger.begin(key, seconds)
        assert ledger.data["reserved_seconds"] == 0


def report(phase, case, fold):
    ids = {1: list(range(1, 28)), 2: list(range(28, 54)), 3: list(range(54, 81))}[fold]
    count = len(ids)
    metric = {"count": count, "mae": float(fold), "rmse": float(fold), "mean_signed_error": -float(fold), "by_actual_rul": {
        "0-30": {"count": count, "mae": float(fold), "rmse": float(fold), "mean_signed_error": -float(fold)},
        **{band: {"count": 0, "mae": None, "rmse": None, "mean_signed_error": None} for band in ("31-100", ">100")},
    }}
    return {"status": "PASS", "phase": phase, "case": case, "fold": fold,
            "training_keys_sha256": "same-fit-"+str(fold), "endpoint_keys_sha256": "same-check-"+str(fold),
            "fit_rows": 70, "sample_count": count, "check_engine_ids": ids,
            "raw": metric, "zero_clipped": copy.deepcopy(metric),
            "resources": {"wall_seconds": 1, "peak_job_commit_bytes": 12345}}


@pytest.fixture
def mocked_batch(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "EVIDENCE", tmp_path / "evidence/original")
    monkeypatch.setattr(runner, "bindings", lambda: {"synthetic_binding": 1})
    monkeypatch.setattr(runner, "preflight", lambda config: {"execution_ready": True, "gpu_used": False})
    worker = Mock(side_effect=lambda raw, phase, case, fold, *args, **kwargs: report(phase, case, fold))
    monkeypatch.setattr(runner, "run_worker", worker)
    return raw, worker


def test_pilot_resume_skips_completed_and_full_matrix_is_identical(mocked_batch):
    raw, worker = mocked_batch
    pilot = runner.run_batch(raw, execute_authorized=True)
    assert pilot["use"] == "engineering_capacity_only_not_model_selection"
    assert pilot["ranking"] is None and worker.call_count == 4
    runner.run_batch(raw, execute_authorized=True)
    assert worker.call_count == 4
    summary = runner.run_batch(raw, "full", execute_authorized=True)
    assert worker.call_count == 16 and summary["reserved_seconds"] == 3200
    assert summary["ranking"] is None
    for model in summary["models"].values():
        assert model["raw"]["pooled"]["count"] == 80
        assert model["raw"]["pooled"]["mae"] == pytest.approx(2)
        assert model["raw"]["fold_variation"]["mae"] == {"mean": 2, "sample_sd": 1}
    assert all(call.args[-2] <= (60 if call.args[1] == "pilot" else 240) for call in worker.call_args_list)


def test_full_requires_successful_pilot(mocked_batch):
    raw, worker = mocked_batch
    with pytest.raises(ValueError, match="Incomplete"):
        runner.run_batch(raw, "full", execute_authorized=True)
    worker.assert_not_called()


def test_changed_eligibility_stops_without_publishing_comparison(mocked_batch):
    raw, worker = mocked_batch
    def different(raw, phase, case, fold, *args, **kwargs):
        value = report(phase, case, fold)
        if case == "rf48": value["training_keys_sha256"] = "different"
        return value
    worker.side_effect = different
    with pytest.raises(RuntimeError, match="Case failed"):
        runner.run_batch(raw, execute_authorized=True)
    assert worker.call_count == 2
    assert not (runner.EVIDENCE / "pilot-summary.json").exists()


def test_changed_completed_evidence_prevents_restart(mocked_batch):
    raw, _ = mocked_batch
    runner.run_batch(raw, execute_authorized=True)
    (runner.EVIDENCE / "pilot-rf33-f1.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        runner.run_batch(raw, execute_authorized=True)


def test_resource_pressure_blocks_before_worker(mocked_batch, monkeypatch):
    raw, worker = mocked_batch
    monkeypatch.setattr(runner, "preflight", lambda config: {"execution_ready": False})
    with pytest.raises(RuntimeError, match="pressure"):
        runner.run_batch(raw, execute_authorized=True)
    worker.assert_not_called()


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object containment")
def test_safe_synthetic_timeout_cleans_descendants_not_training(tmp_path, monkeypatch):
    from reliabilityml import evaluation_supervisor as supervisor
    original = supervisor.supervise
    results = []
    child = "import time; time.sleep(60)"
    code = f"import subprocess,sys,time; subprocess.Popen([sys.executable,'-B','-c',{child!r}]); time.sleep(60)"
    def safe_supervisor(command, **kwargs):
        # Replace the entire training worker with sleeping synthetic processes.
        assert "reliabilityml.ablation_runner" in command
        assert kwargs["environment"]["CUDA_VISIBLE_DEVICES"] == "-1"
        assert kwargs["threads"] == 4
        value = original([sys.executable, "-B", "-c", code], **kwargs)
        results.append(value)
        return value
    monkeypatch.setattr(supervisor, "supervise", safe_supervisor)
    value = runner.run_worker(tmp_path, "pilot", "rf33", 1, tmp_path, 1.5, {}, execute_authorized=True)
    assert value["status"] == "FAIL" and value["error_category"] == "timeout"
    assert results[0]["total_job_processes"] >= 2
    assert results[0]["active_processes_after_cleanup"] == 0
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def mocked_attempt(tmp_path, monkeypatch):
    """Synthetic historical pilot and mocked full workers: no FD001 reads/fits."""
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    original = tmp_path / "evidence/original"
    original.mkdir(parents=True)
    monkeypatch.setattr(runner, "EVIDENCE", original)
    base = {
        "config_sha256": runner.text_hash(runner.CONFIG), "frozen_checksums_sha256": runner.ANCHOR,
        "source_sha256": {"src/reliabilityml/ablation_runner.py": "new-reviewed-code", "scripts/run_fd001_ablation.py": "same-cli", "src/reliabilityml/evaluation_supervisor.py": "same-supervisor"},
        "runtime": {"synthetic_runtime": 1},
    }
    monkeypatch.setattr(runner, "bindings", lambda: copy.deepcopy(base))
    old = copy.deepcopy(base)
    old["source_sha256"]["src/reliabilityml/ablation_runner.py"] = "historical-code"
    states = {}
    for case in runner.CASES:
        key = runner.case_key("pilot", case, 1)
        value = report("pilot", case, 1)
        value.update(threadpools=[{"num_threads": 4}], reproducibility=old)
        value["resources"].update(timed_out=False, exit_code=0, timeout_seconds=60, allowed_logical_cpus=4, active_processes_after_cleanup=0)
        runner.atomic_json(original / (key + ".json"), value)
        states[key] = {"status": "PASS", "reserved_seconds": 65, "result_sha256": runner.text_hash(original / (key + ".json"))}
    runner.atomic_json(original / "budget.json", {"version": 1, "binding": old, "started": 1, "last_seen": 38.4, "reserved_seconds": 260, "cases": states})
    runner.atomic_json(original / "pilot-summary.json", {"phase": "pilot", "use": "engineering_capacity_only_not_model_selection", "case_count": 4, "ranking": None, "reproducibility": old})
    anchors = {path.name: runner.byte_hash(path) for path in original.iterdir()}
    monkeypatch.setattr(runner, "PILOT_ANCHORS", anchors)
    monkeypatch.setattr(runner, "preflight", lambda config: {"execution_ready": True, "gpu_used": False})
    raw = tmp_path / "raw"
    raw.mkdir()
    worker = Mock(side_effect=lambda raw, phase, case, fold, *args, **kwargs: report(phase, case, fold))
    monkeypatch.setattr(runner, "run_worker", worker)
    return raw, worker, anchors


def test_verified_pilot_is_read_only_even_when_old_budget_expired(mocked_attempt):
    _, worker, anchors = mocked_attempt
    reference = runner.verify_pilot_reference()
    assert reference["file_sha256"] == anchors
    assert {path.name: runner.byte_hash(path) for path in runner.EVIDENCE.iterdir()} == anchors
    worker.assert_not_called()


@pytest.mark.parametrize("name", ["budget.json", "pilot-summary.json", "pilot-rf33-f1.json"])
def test_pilot_reference_byte_tampering_rejected(mocked_attempt, name):
    path = runner.EVIDENCE / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="byte integrity"):
        runner.verify_pilot_reference()


def test_exclusive_creation_and_explicit_resume_preserve_birth_time(mocked_attempt):
    _, worker, anchors = mocked_attempt
    clock = Clock()
    reference = runner.verify_pilot_reference()
    paths = runner.attempt_paths()
    with runner.ExecutionLock(paths[2]) as shared:
        output, binding = runner.create_attempt_2(runner.bindings(), reference, shared, clock=clock.wall)
        claim_before = paths[1].read_bytes()
        budget_before = (output / "budget.json").read_bytes()
        with pytest.raises(FileExistsError):
            runner.create_attempt_2(runner.bindings(), reference, shared, clock=clock.wall)
        assert paths[1].read_bytes() == claim_before
        assert (output / "budget.json").read_bytes() == budget_before
        clock.advance(200)
        resumed_output, resumed_binding = runner.read_attempt_2(runner.bindings(), reference, clock=clock.wall)
        assert (resumed_output, resumed_binding) == (output, binding)
        with runner.BatchBudget(output, binding, clock=clock.wall, monotonic=clock.monotonic, execution_lock=shared, require_existing=True) as budget:
            assert budget.data["started"] == 1000
            assert budget.wall_remaining() == 3400
    assert paths[1].read_bytes() == claim_before
    assert {path.name: runner.byte_hash(path) for path in runner.EVIDENCE.iterdir()} == anchors
    worker.assert_not_called()


@pytest.mark.parametrize("kind", ["expired", "claim_corrupt", "ledger_corrupt", "missing_budget", "missing_directory", "binding_changed", "start_refreshed", "pending_write", "reservation_tamper"])
def test_uncertain_attempt_state_never_recreates_or_resets(mocked_attempt, kind):
    _, _, _ = mocked_attempt
    clock = Clock()
    reference = runner.verify_pilot_reference()
    output, claim, shared_path = runner.attempt_paths()
    with runner.ExecutionLock(shared_path) as shared:
        _, binding = runner.create_attempt_2(runner.bindings(), reference, shared, clock=clock.wall)
        path = output / "budget.json"
        if kind == "expired": clock.advance(3600)
        elif kind == "claim_corrupt": claim.write_text("corrupt synthetic receipt")
        elif kind == "ledger_corrupt": path.write_text("corrupt synthetic ledger")
        elif kind == "missing_budget": path.unlink()
        elif kind == "missing_directory":
            path.unlink()
            output.rmdir()
        elif kind == "binding_changed":
            value = json.loads(path.read_text()); value["binding"]["attempt_id"] = "other"; path.write_text(json.dumps(value))
        elif kind == "start_refreshed":
            value = json.loads(path.read_text()); value["started"] += 1; path.write_text(json.dumps(value))
        elif kind == "pending_write": (output / "budget.json.pending").write_text("incomplete")
        else:
            value = json.loads(path.read_text()); value["reserved_seconds"] = 0.5; path.write_text(json.dumps(value))
        before = claim.read_bytes(), path.read_bytes() if path.exists() else None
        with pytest.raises((ValueError, RuntimeError)):
            runner.read_attempt_2(runner.bindings(), reference, clock=clock.wall)
        with pytest.raises(FileExistsError):
            runner.create_attempt_2(runner.bindings(), reference, shared, clock=clock.wall)
        assert before == (claim.read_bytes(), path.read_bytes() if path.exists() else None)


def test_partial_creation_crash_consumes_claim_and_blocks_recreation(mocked_attempt, monkeypatch):
    _, _, _ = mocked_attempt
    reference = runner.verify_pilot_reference()
    output, claim, shared_path = runner.attempt_paths()
    monkeypatch.setattr(runner, "atomic_json", Mock(side_effect=OSError("synthetic interrupted initialization")))
    with runner.ExecutionLock(shared_path) as shared:
        with pytest.raises(OSError): runner.create_attempt_2(runner.bindings(), reference, shared)
        assert claim.is_file() and output.is_dir() and not (output / "budget.json").exists()
        before = claim.read_bytes()
        with pytest.raises(FileExistsError): runner.create_attempt_2(runner.bindings(), reference, shared)
        with pytest.raises(RuntimeError, match="Missing"): runner.read_attempt_2(runner.bindings(), reference)
        assert claim.read_bytes() == before


def test_shared_lock_blocks_both_attempt_paths_without_side_effects(mocked_attempt):
    raw, worker, anchors = mocked_attempt
    output, claim, shared_path = runner.attempt_paths()
    with runner.ExecutionLock(shared_path):
        with pytest.raises(OSError): runner.run_batch(raw, execute_authorized=True)
        with pytest.raises(OSError):
            runner.run_batch(raw, "full", execute_authorized=True, attempt_id="attempt-2", create_attempt=True)
    assert not output.exists() and not claim.exists()
    assert {path.name: runner.byte_hash(path) for path in runner.EVIDENCE.iterdir()} == anchors
    worker.assert_not_called()


def test_new_attempt_full_matrix_uses_reference_not_copied_pilot(mocked_attempt):
    raw, worker, anchors = mocked_attempt
    summary = runner.run_batch(raw, "full", execute_authorized=True, attempt_id="attempt-2", create_attempt=True)
    output, claim, _ = runner.attempt_paths()
    assert summary["attempt_id"] == "attempt-2" and summary["reserved_seconds"] == 2940
    assert worker.call_count == 12 and all(call.args[1] == "full" for call in worker.call_args_list)
    assert len(list(output.glob("full-*-f*.json"))) == 12
    assert not list(output.glob("pilot*"))
    assert {path.name: runner.byte_hash(path) for path in runner.EVIDENCE.iterdir()} == anchors
    state_before = (output / "budget.json").read_bytes(), claim.read_bytes()
    with pytest.raises(FileExistsError):
        runner.run_batch(raw, "full", execute_authorized=True, attempt_id="attempt-2", create_attempt=True)
    with pytest.raises(RuntimeError, match="completed"):
        runner.run_batch(raw, "full", execute_authorized=True, attempt_id="attempt-2", resume_attempt=True)
    assert state_before == ((output / "budget.json").read_bytes(), claim.read_bytes())
    assert worker.call_count == 12


def test_clean_restart_resumes_remaining_cases_without_refresh(mocked_attempt, monkeypatch):
    raw, worker, anchors = mocked_attempt
    calls = 0
    def interrupt_between_cases(config):
        nonlocal calls
        calls += 1
        if calls == 3: raise KeyboardInterrupt("synthetic stop between cases")
        return {"execution_ready": True}
    monkeypatch.setattr(runner, "preflight", interrupt_between_cases)
    with pytest.raises(KeyboardInterrupt):
        runner.run_batch(raw, "full", execute_authorized=True, attempt_id="attempt-2", create_attempt=True)
    output, claim, _ = runner.attempt_paths()
    first = json.loads((output / "budget.json").read_text())
    assert len(first["cases"]) == 1 and first["reserved_seconds"] == 245
    receipt = claim.read_bytes()
    monkeypatch.setattr(runner, "preflight", lambda config: {"execution_ready": True})
    runner.run_batch(raw, "full", execute_authorized=True, attempt_id="attempt-2", resume_attempt=True)
    after = json.loads((output / "budget.json").read_text())
    assert after["started"] == first["started"] and claim.read_bytes() == receipt
    assert worker.call_count == 12 and after["reserved_seconds"] == 2940
    assert {path.name: runner.byte_hash(path) for path in runner.EVIDENCE.iterdir()} == anchors


def test_inflight_crash_keeps_reservation_and_blocks_resume(mocked_attempt):
    raw, worker, _ = mocked_attempt
    worker.side_effect = KeyboardInterrupt("synthetic process interruption")
    with pytest.raises(KeyboardInterrupt):
        runner.run_batch(raw, "full", execute_authorized=True, attempt_id="attempt-2", create_attempt=True)
    output, claim, _ = runner.attempt_paths()
    before = (output / "budget.json").read_bytes(), claim.read_bytes()
    state = json.loads(before[0])
    assert state["reserved_seconds"] == 245 and list(state["cases"].values())[0]["status"] == "RUNNING"
    with pytest.raises(RuntimeError, match="interrupted"):
        runner.run_batch(raw, "full", execute_authorized=True, attempt_id="attempt-2", resume_attempt=True)
    assert before == ((output / "budget.json").read_bytes(), claim.read_bytes())


def test_insufficient_resume_budget_stops_before_worker(mocked_attempt):
    raw, worker, _ = mocked_attempt
    import time
    reference = runner.verify_pilot_reference()
    output, _, shared_path = runner.attempt_paths()
    with runner.ExecutionLock(shared_path) as shared:
        runner.create_attempt_2(runner.bindings(), reference, shared, clock=lambda: time.time() - 700)
    before_started = json.loads((output / "budget.json").read_text())["started"]
    with pytest.raises(RuntimeError, match="complete planned matrix"):
        runner.run_batch(raw, "full", execute_authorized=True, attempt_id="attempt-2", resume_attempt=True)
    assert json.loads((output / "budget.json").read_text())["started"] == before_started
    worker.assert_not_called()


def test_creation_requires_held_shared_lock(mocked_attempt):
    _, worker, _ = mocked_attempt
    output, claim, shared_path = runner.attempt_paths()
    with pytest.raises(RuntimeError, match="shared execution lock"):
        runner.create_attempt_2(runner.bindings(), runner.verify_pilot_reference(), runner.ExecutionLock(shared_path))
    assert not output.exists() and not claim.exists()
    worker.assert_not_called()


def test_attempt_worker_checks_receipt_and_active_reservation(mocked_attempt, monkeypatch):
    raw, _, anchors = mocked_attempt
    reference = runner.verify_pilot_reference()
    output, _, shared_path = runner.attempt_paths()
    with runner.ExecutionLock(shared_path) as shared:
        _, binding = runner.create_attempt_2(runner.bindings(), reference, shared)
        with runner.BatchBudget(output, binding, execution_lock=shared, require_existing=True) as budget:
            budget.begin("full-rf33-f1", 240)
            scratch = output / "scratch-synthetic"
            scratch.mkdir()
            spec_path = scratch / "spec.json"
            runner.atomic_json(spec_path, {"raw_dir": str(raw), "phase": "full", "case": "rf33", "fold": 1, "binding": binding, "execute_authorized": True})
            execute = Mock(return_value={"status": "PASS"})
            monkeypatch.setattr(runner, "execute_case", execute)
            monkeypatch.chdir(scratch)
            assert runner.main(["--worker-spec", str(spec_path), "--execute-authorized"]) == 0
            execute.assert_called_once()
    assert {path.name: runner.byte_hash(path) for path in runner.EVIDENCE.iterdir()} == anchors


def test_delayed_scratch_handle_release_retries_without_skipping_cleanup(tmp_path, monkeypatch):
    from reliabilityml import evaluation_supervisor as supervisor
    original = runner.tempfile.TemporaryDirectory
    instances = []
    class DelayedCleanup:
        def __init__(self, **kwargs):
            self.directory = original(**kwargs)
            self.name = self.directory.name
            self.calls = 0
            instances.append(self)
        def cleanup(self):
            self.calls += 1
            if self.calls == 1:
                raise PermissionError("synthetic delayed Windows handle release")
            self.directory.cleanup()
    monkeypatch.setattr(runner.tempfile, "TemporaryDirectory", DelayedCleanup)
    monkeypatch.setattr(supervisor, "supervise", lambda *args, **kwargs: {"active_processes_after_cleanup": 0, "peak_job_commit_bytes": 1, "timed_out": False, "exit_code": 1})
    result = runner.run_worker(tmp_path, "full", "rf33", 1, tmp_path, 1, {}, execute_authorized=True)
    assert result["status"] == "FAIL" and instances[0].calls == 2
    assert list(tmp_path.iterdir()) == []


def test_attempt_budget_rejects_pilot_reservations_and_unreserved_workers(mocked_attempt):
    _, worker, _ = mocked_attempt
    reference = runner.verify_pilot_reference()
    output, _, shared_path = runner.attempt_paths()
    with runner.ExecutionLock(shared_path) as shared:
        _, binding = runner.create_attempt_2(runner.bindings(), reference, shared)
        with runner.BatchBudget(output, binding, execution_lock=shared, require_existing=True) as ledger:
            before = (output / "budget.json").read_bytes()
            with pytest.raises(ValueError): ledger.begin("pilot-rf33-f1", 60)
            with pytest.raises(RuntimeError, match="active reservation"):
                runner.read_attempt_2(runner.bindings(), reference, worker_case="full-rf33-f1")
            assert ledger.data["reserved_seconds"] == 0
            assert (output / "budget.json").read_bytes() == before
    worker.assert_not_called()
