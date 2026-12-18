"""Batch 2 tests use synthetic histories and mocked predictive fitting only."""
import copy
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from reliabilityml import ablation_runner as runner
from test_ablation_budget import Clock, report
from test_ablation_runner import fixture_history, fixture_protocol


@pytest.mark.parametrize("case,override", [("rf48-l8", {"min_samples_leaf": 8}), ("rf48-d10", {"max_depth": 10}), ("rf48-mf07", {"max_features": 0.7})])
def test_rf_exact_single_parameter_change_without_fit(case, override):
    config = runner.load_batch2_config()
    model = runner.make_model(case, "full", config)
    params = model.get_params()
    assert {key: params[key] for key in config["rf"]} == {**config["rf"], **override}
    assert not hasattr(model, "estimators_")


def test_xgb_native_compatibility_and_parameters_without_fit():
    assert runner.xgb_compatibility() == {"version": "3.2.0", "use_cuda": False, "use_openmp": True, "training_tested": False}
    config = runner.load_batch2_config()
    model = runner.make_model("xgb48", "pilot", config)
    assert {key: model.get_params()[key] for key in config["xgb"]} == config["xgb"]
    assert not hasattr(model, "_Booster")


@pytest.mark.parametrize("kind", ["version", "module_version", "cuda", "openmp"])
def test_xgb_incompatible_build_fails_before_construction(monkeypatch, kind):
    monkeypatch.setattr(runner, "version", lambda _: "0.0" if kind == "version" else "3.2.0")
    module = SimpleNamespace(__version__="0.0" if kind == "module_version" else "3.2.0", build_info=lambda: {"USE_CUDA": kind == "cuda", "USE_OPENMP": kind != "openmp"})
    monkeypatch.setitem(sys.modules, "xgboost", module)
    with pytest.raises(RuntimeError):
        runner.xgb_compatibility()


@pytest.mark.parametrize("field,value", [("batch_seconds", 3600), ("threads", 8), ("full_seconds", 121), ("pilot_folds", [2]), ("features", 93), ("device", "cuda")])
def test_config_tampering_fails_closed(tmp_path, monkeypatch, field, value):
    config = runner.load_batch2_config()
    config[field] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(runner, "B2_CONFIG", path)
    with pytest.raises(ValueError):
        runner.load_batch2_config()


def test_real_finalized_references_are_verified_read_only():
    assert len(runner.verify_batch1_reference()["file_sha256"]) == 15


def test_reference_manifest_tampering_is_anchored(tmp_path, monkeypatch):
    config = runner.load_batch2_config()
    config["reference_sha256"]["evidence/m02-b-batch1-attempt-2/full-rf48-f1.json"] = "a"*64
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(runner, "B2_CONFIG", path)
    with pytest.raises(ValueError): runner.load_batch2_config()


@pytest.fixture
def batch(tmp_path, monkeypatch):
    """All state and claims live in disposable synthetic directories."""
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "EVIDENCE", tmp_path / "evidence/original")
    reference = {"synthetic_reference": 1}
    base = {"batch_id": "batch-2", "batch1_reference": reference, "source": "synthetic"}
    monkeypatch.setattr(runner, "batch2_bindings", lambda: copy.deepcopy(base))
    monkeypatch.setattr(runner, "verify_batch1_reference", lambda: copy.deepcopy(reference))
    monkeypatch.setattr(runner, "batch2_preflight", lambda raw=None: {"execution_ready": True})
    monkeypatch.setattr(runner, "preflight", lambda config: {"execution_ready": True, "gpu_used": False})
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))
    raw = tmp_path / "raw"
    raw.mkdir()
    historical = tmp_path / "evidence/m02-b-batch1-attempt-2"
    historical.mkdir(parents=True)
    models = runner.summarize([report("full", case, fold) for case in runner.CASES for fold in (1, 2, 3)], "full")
    runner.atomic_json(historical / "full-summary.json", models)
    old = historical / "budget.json"
    old.write_bytes(b"original ledger remains untouched")
    def worker(raw, phase, case, fold, *args, **kwargs):
        result = report(phase, case, fold)
        result["resources"].update(timed_out=False, exit_code=0, timeout_seconds=120, allowed_logical_cpus=4, active_processes_after_cleanup=0)
        return result
    work = Mock(side_effect=worker)
    monkeypatch.setattr(runner, "run_worker", work)
    return SimpleNamespace(raw=raw, worker=work, base=base, old=old, output=runner.batch2_paths()[0])


def pilot(batch):
    return runner.run_batch(batch.raw, batch_id="batch-2", execute_authorized=True, create_attempt=True)


def full(batch, digest):
    return runner.run_batch(batch.raw, "full", batch_id="batch-2", execute_authorized=True, resume_attempt=True, pilot_resource_review=digest)


def test_mocked_pilot_review_full_and_no_pilot_in_selection(batch):
    before = batch.old.read_bytes()
    summary = pilot(batch)
    assert summary["case_count"] == 1 and summary["ranking"] is None
    assert summary["reserved_seconds"] == 125
    assert batch.worker.call_count == 1
    assert batch.worker.call_args.args[1:4] == ("pilot", "xgb48", 1)
    digest = summary["pilot_result_sha256"]
    with pytest.raises(PermissionError):
        full(batch, None)
    with pytest.raises(ValueError, match="exact pilot"):
        full(batch, "wrong")
    assert batch.worker.call_count == 1
    result = full(batch, digest)
    assert batch.worker.call_count == 13
    assert result["reserved_seconds"] == 1625
    assert set(result["models"]) == set(runner.B2_CASES)
    assert len(result["comparison_deltas"]) == 4
    for model in result["models"].values():
        assert model["zero_clipped"]["pooled"]["count"] == 80
        assert model["raw"]["fold_variation"]["mae"]["sample_sd"] == 1
    assert all(call.args[-2] <= 120 for call in batch.worker.call_args_list)
    assert batch.old.read_bytes() == before
    with pytest.raises(RuntimeError, match="complete"):
        full(batch, digest)
    assert batch.worker.call_count == 13


def test_pilot_restart_skips_completed_and_duplicate_creation_rejected(batch):
    result = pilot(batch)
    claim = runner.batch2_paths()[1].read_bytes()
    with pytest.raises(FileExistsError):
        pilot(batch)
    again = runner.run_batch(batch.raw, batch_id="batch-2", execute_authorized=True, resume_attempt=True)
    assert again["pilot_result_sha256"] == result["pilot_result_sha256"]
    assert batch.worker.call_count == 1
    assert runner.batch2_paths()[1].read_bytes() == claim


@pytest.mark.parametrize("kind", ["receipt_tamper", "receipt_missing", "receipt_without_checkpoint"])
def test_review_receipt_failures_block_restart(batch, kind):
    digest = pilot(batch)["pilot_result_sha256"]
    with runner.ExecutionLock(runner.batch2_paths()[2]) as shared:
        _, binding = runner.read_batch2(batch.base)
        with runner.BatchBudget(batch.output, binding, execution_lock=shared, require_existing=True) as budget:
            runner.approve_pilot_resources(batch.output, budget, digest)
    receipt = batch.output / "pilot-resource-review.json"
    if kind == "receipt_tamper": receipt.write_text("{}")
    elif kind == "receipt_missing": receipt.unlink()
    else:
        path = batch.output / "budget.json"
        ledger = json.loads(path.read_text())
        del ledger["pilot_resource_review_sha256"]
        path.write_text(json.dumps(ledger))
    with pytest.raises(RuntimeError, match="review"):
        runner.read_batch2(batch.base)
    assert batch.worker.call_count == 1


def test_review_receipt_survives_restart_and_full_worker_needs_review(batch):
    digest = pilot(batch)["pilot_result_sha256"]
    with runner.ExecutionLock(runner.batch2_paths()[2]) as shared:
        _, binding = runner.read_batch2(batch.base)
        with runner.BatchBudget(batch.output, binding, execution_lock=shared, require_existing=True) as budget:
            runner.approve_pilot_resources(batch.output, budget, digest)
    before = (batch.output / "pilot-resource-review.json").read_bytes()
    full(batch, digest)
    assert (batch.output / "pilot-resource-review.json").read_bytes() == before


def test_failed_preflight_prevents_claim_creation(batch, monkeypatch):
    monkeypatch.setattr(runner, "batch2_preflight", lambda raw: {"execution_ready": False})
    with pytest.raises(RuntimeError, match="no allocation"):
        pilot(batch)
    assert not runner.batch2_paths()[1].exists()
    batch.worker.assert_not_called()


@pytest.mark.parametrize("kind", ["corrupt", "pending", "missing_ledger", "binding", "result", "expired", "rollback", "claim"])
def test_state_corruption_and_expiration_never_refresh_budget(batch, kind, monkeypatch):
    pilot(batch)
    path = batch.output / "budget.json"
    state = json.loads(path.read_text())
    original_claim = runner.batch2_paths()[1].read_bytes()
    if kind == "corrupt": path.write_text("invalid")
    elif kind == "pending": (batch.output / "interrupted.pending").write_text("partial")
    elif kind == "missing_ledger": path.unlink()
    elif kind == "binding": state["binding"]["source"] = "tampered"; path.write_text(json.dumps(state))
    elif kind == "result": (batch.output / "pilot-xgb48-f1.json").write_text("{}")
    elif kind == "expired": monkeypatch.setattr(runner.time, "time", lambda: state["started"] + 1800)
    elif kind == "rollback": monkeypatch.setattr(runner.time, "time", lambda: state["started"] - 1)
    else: runner.batch2_paths()[1].write_text("{}")
    with pytest.raises((RuntimeError, ValueError, KeyError)):
        runner.read_batch2(batch.base)
    with pytest.raises(FileExistsError):
        pilot(batch)
    if kind != "claim": assert runner.batch2_paths()[1].read_bytes() == original_claim
    assert batch.worker.call_count == 1


def test_global_lock_shared_with_prior_attempts_and_no_claim_on_contention(batch):
    assert runner.batch2_paths()[2] == runner.attempt_paths()[2]
    with runner.ExecutionLock(runner.attempt_paths()[2]):
        with pytest.raises(OSError): pilot(batch)
    assert not runner.batch2_paths()[1].exists()
    batch.worker.assert_not_called()


def test_explicit_authorization_and_pilot_only_first_creation(batch):
    with pytest.raises(PermissionError): runner.run_batch2(batch.raw, "pilot", create_attempt=True)
    with pytest.raises(ValueError): runner.run_batch2(batch.raw, "full", execute_authorized=True, create_attempt=True)
    assert not runner.batch2_paths()[1].exists()
    batch.worker.assert_not_called()


def test_atomic_creation_partial_failure_is_consumed_not_recreated(batch, monkeypatch):
    monkeypatch.setattr(runner, "atomic_json", Mock(side_effect=OSError("synthetic crash")))
    with runner.ExecutionLock(runner.batch2_paths()[2]) as shared:
        with pytest.raises(OSError): runner.create_batch2(batch.base, shared)
        claim = runner.batch2_paths()[1].read_bytes()
        with pytest.raises(FileExistsError): runner.create_batch2(batch.base, shared)
        with pytest.raises(RuntimeError): runner.read_batch2(batch.base)
        assert runner.batch2_paths()[1].read_bytes() == claim


def test_idle_review_time_cannot_extend_allowance(batch, monkeypatch):
    result = pilot(batch)
    state = json.loads((batch.output / "budget.json").read_text())
    monkeypatch.setattr(runner.time, "time", lambda: state["started"] + 301)
    with pytest.raises(RuntimeError, match="remaining budget"):
        full(batch, result["pilot_result_sha256"])
    assert not (batch.output / "pilot-resource-review.json").exists()
    assert batch.worker.call_count == 1


@pytest.mark.parametrize("failure", ["FAIL", "RUNNING"])
def test_failed_or_interrupted_worker_blocks_restart(batch, failure):
    with runner.ExecutionLock(runner.batch2_paths()[2]) as shared:
        output, binding = runner.create_batch2(batch.base, shared)
        with runner.BatchBudget(output, binding, execution_lock=shared, require_existing=True) as budget:
            budget.begin("pilot-xgb48-f1", 120)
            if failure == "FAIL": budget.finish("pilot-xgb48-f1", "FAIL", "a"*64)
    with pytest.raises(RuntimeError, match="interrupted"):
        runner.read_batch2(batch.base)
    batch.worker.assert_not_called()


def test_1800_budget_and_120_plus_5_reservation_persist(tmp_path):
    clock = Clock()
    binding = {"batch_id": "batch-2"}
    with runner.BatchBudget(tmp_path, binding, clock=clock.wall, monotonic=clock.monotonic) as budget:
        assert budget.wall_remaining() == 1800
        with pytest.raises(ValueError): budget.begin("pilot-rf48-l8-f1", 120)
        with pytest.raises(ValueError): budget.begin("full-xgb48-f1", 121)
        budget.begin("pilot-xgb48-f1", 120)
        budget.finish("pilot-xgb48-f1", "PASS", "a"*64)
    clock.advance(1700)
    with runner.BatchBudget(tmp_path, binding, clock=clock.wall, monotonic=clock.monotonic) as budget:
        assert budget.data["reserved_seconds"] == 125 and budget.wall_remaining() == 100
        with pytest.raises(RuntimeError, match="exhausted"): budget.begin("full-xgb48-f1", 120)


def test_altered_eligibility_stops_full_without_comparison(batch):
    digest = pilot(batch)["pilot_result_sha256"]
    original = batch.worker.side_effect
    def mismatch(*args, **kwargs):
        value = original(*args, **kwargs)
        if args[2] == "rf48-d10": value["training_keys_sha256"] = "changed"
        return value
    batch.worker.side_effect = mismatch
    with pytest.raises(RuntimeError, match="Case failed"): full(batch, digest)
    assert not (batch.output / "full-summary.json").exists()


@pytest.mark.parametrize("field,value", [("timed_out", True), ("active_processes_after_cleanup", 1), ("allowed_logical_cpus", 8), ("peak_job_commit_bytes", 0)])
def test_unsafe_pilot_cannot_pass_review(batch, field, value):
    original = batch.worker.side_effect
    def unsafe(*args, **kwargs):
        result = original(*args, **kwargs)
        result["resources"][field] = value
        return result
    batch.worker.side_effect = unsafe
    with pytest.raises(ValueError, match="Pilot resource"):
        pilot(batch)
    assert batch.worker.call_count == 1
    assert not (batch.output / "pilot-resource-review.json").exists()


def test_default_batch2_cli_preflight_never_claims_or_dispatches(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    work = Mock()
    monkeypatch.setattr(runner, "run_batch", work)
    monkeypatch.setattr(runner, "batch2_preflight", lambda raw=None: {"execution_ready": False})
    assert runner.main(["--batch-id", "batch-2"]) == 0
    assert json.loads(capsys.readouterr().out)["training_executed"] is False
    work.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failure", ["ram", "disk", "dataset", "reference", "budget"])
def test_real_preflight_checks_read_only_without_allocation(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "preflight", lambda cfg: {"execution_ready": failure != "ram", "stop_reasons": ["low_ram"] if failure == "ram" else []})
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda _: SimpleNamespace(free=0 if failure == "disk" else 10**10))
    for name in ("verify_batch1_reference", "verify_pilot_reference", "_frozen", "xgb_compatibility", "load_training_protocol"):
        bad = (failure == "reference" and name == "verify_batch1_reference") or (failure == "dataset" and name == "load_training_protocol")
        monkeypatch.setattr(runner, name, Mock(side_effect=ValueError("synthetic mismatch")) if bad else Mock(return_value={}))
    if failure == "budget":
        (tmp_path / "evidence").mkdir()
        runner.batch2_paths()[1].write_text("invalid")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    result = runner.batch2_preflight(tmp_path)
    assert not result["execution_ready"] and result["stop_reasons"]
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("case", runner.B2_CASES)
def test_mocked_fit_uses_reference48_and_causal_inputs_only(tmp_path, monkeypatch, case):
    history = fixture_history()
    membership, context = fixture_protocol()
    (tmp_path / "train_FD001.txt").write_bytes(b"synthetic")
    digest = hashlib.sha256(b"synthetic").hexdigest()
    frozen = {"splits.json": {"folds": [membership]}, "endpoints.json": {"contexts": {"cv_fold_1": context}}, "dataset.json": {"files": {"train_FD001.txt": {"sha256": digest}}}}
    prepared = runner.prepare_fold(history, membership, context, 48)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    refdir = tmp_path / "evidence/m02-b-batch1-attempt-2"
    refdir.mkdir(parents=True)
    runner.atomic_json(refdir / "full-rf48-f1.json", {**prepared[4], "feature_names": prepared[0].columns.tolist()})
    monkeypatch.setattr(runner, "verify_batch1_reference", lambda: {})
    monkeypatch.setattr(runner, "load_training_protocol", lambda _: (history, frozen))
    from reliabilityml import evaluation_supervisor as supervisor
    import threadpoolctl
    monkeypatch.setattr(supervisor, "process_affinity", lambda: 15)
    monkeypatch.setattr(threadpoolctl, "threadpool_limits", lambda **kw: nullcontext())
    monkeypatch.setattr(threadpoolctl, "threadpool_info", lambda: [{"num_threads": 4}])
    model = Mock()
    model.predict.return_value = [-2]
    monkeypatch.setattr(runner, "make_model", lambda *args: model)
    result = runner.execute_case(tmp_path, "full", case, 1, batch_id="batch-2", execute_authorized=True)
    assert model.fit.call_args.kwargs == {}  # no evaluation set / future labels
    pd.testing.assert_frame_equal(model.fit.call_args.args[0], prepared[0])
    assert result["zero_clipped"]["mae"] == 4 and result["raw"]["mae"] == 6
    history.loc[(history.engine_id == 3) & (history.cycle > 31), "sensor_2"] = 1e12
    pd.testing.assert_frame_equal(prepared[2], runner.prepare_fold(history, membership, context, 48)[2])
    reference = json.loads((refdir / "full-rf48-f1.json").read_text())
    reference["endpoint_keys_sha256"] = "tampered"
    (refdir / "full-rf48-f1.json").write_text(json.dumps(reference))
    model.fit.reset_mock()
    with pytest.raises(ValueError, match="eligibility/schema"):
        runner.execute_case(tmp_path, "full", case, 1, batch_id="batch-2", execute_authorized=True)
    model.fit.assert_not_called()


@pytest.mark.skipif(os.name != "nt", reason="Windows Job containment")
def test_batch2_safe_timeout_kills_synthetic_descendant(tmp_path, monkeypatch):
    from reliabilityml import evaluation_supervisor as supervisor
    original = supervisor.supervise
    resources = []
    child = "import time; time.sleep(30)"
    code = f"import subprocess,sys,time; subprocess.Popen([sys.executable,'-B','-c',{child!r}]); time.sleep(30)"
    def safe(command, **kwargs):
        assert kwargs["threads"] == 4 and kwargs["environment"]["CUDA_VISIBLE_DEVICES"] == "-1"
        result = original([sys.executable, "-B", "-c", code], **kwargs)
        resources.append(result)
        return result
    monkeypatch.setattr(supervisor, "supervise", safe)
    result = runner.run_worker(tmp_path, "pilot", "xgb48", 1, tmp_path, 1.5, {"batch_id": "batch-2"}, execute_authorized=True)
    assert result["status"] == "FAIL" and result["error_category"] == "timeout"
    assert resources[0]["active_processes_after_cleanup"] == 0
    assert resources[0]["total_job_processes"] >= 2
    assert list(tmp_path.iterdir()) == []
