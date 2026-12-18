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
    monkeypatch.setattr(runner, "EVIDENCE", tmp_path / "evidence")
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
