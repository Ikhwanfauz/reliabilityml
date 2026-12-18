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


def test_separate_budget_config_preserves_original_matrix():
    budgets = runner.load_batch2_budget_config()
    config = runner.load_batch2_config()
    assert budgets["pilot_budget_seconds"] + budgets["full_budget_seconds"] == budgets["combined_budget_seconds"] == 1800
    assert config["cases"] == list(runner.B2_CASES) and config["features"] == 48
    assert config["full_folds"] == [1, 2, 3] and config["pilot_folds"] == [1]
    assert runner.byte_hash(runner.B2_CONFIG) == "30b1b8eaf08bc30fa187b8fa898cb138aab3dd6bdc9f124ff4360674d92709ca"


@pytest.mark.parametrize("field,value", [("pilot_budget_seconds", 181), ("full_budget_seconds", 1800), ("combined_budget_seconds", 2000), ("threads", 8), ("legacy_state_policy", "migrate")])
def test_budget_configuration_tampering_rejected(tmp_path, monkeypatch, field, value):
    config = runner.load_batch2_budget_config()
    config[field] = value
    path = tmp_path / "budgets.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(runner, "B2_BUDGET_CONFIG", path)
    with pytest.raises(ValueError): runner.load_batch2_budget_config()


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
    monkeypatch.setattr(runner, "batch2_preflight", lambda *args: {"execution_ready": True})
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
    return runner.run_batch(batch.raw, "full", batch_id="batch-2", execute_authorized=True, create_attempt=True, pilot_resource_review=digest)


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
    with pytest.raises(PermissionError, match="exact finalized pilot"):
        full(batch, "wrong")
    assert batch.worker.call_count == 1
    result = full(batch, digest)
    assert batch.worker.call_count == 13
    assert result["reserved_seconds"] == 1500
    assert set(result["models"]) == set(runner.B2_CASES)
    assert len(result["comparison_deltas"]) == 4
    for model in result["models"].values():
        assert model["zero_clipped"]["pooled"]["count"] == 80
        assert model["raw"]["fold_variation"]["mae"]["sample_sd"] == 1
    assert all(call.args[-2] <= 120 for call in batch.worker.call_args_list)
    assert batch.old.read_bytes() == before
    with pytest.raises(FileExistsError):
        full(batch, digest)
    assert batch.worker.call_count == 13


def test_completed_pilot_cannot_restart_or_recreate(batch):
    result = pilot(batch)
    claim = runner.batch2_paths()[1].read_bytes()
    with pytest.raises(FileExistsError): pilot(batch)
    with pytest.raises(RuntimeError, match="complete"):
        runner.run_batch(batch.raw, batch_id="batch-2", execute_authorized=True, resume_attempt=True)
    assert runner.finalized_batch2_pilot()["result_sha256"] == result["pilot_result_sha256"]
    assert batch.worker.call_count == 1
    assert runner.batch2_paths()[1].read_bytes() == claim


@pytest.mark.parametrize("kind", ["receipt_tamper", "receipt_missing", "budget_changed", "summary_changed"])
def test_finalization_failures_block_full_creation(batch, kind):
    digest = pilot(batch)["pilot_result_sha256"]
    receipt = batch.output / "finalized.json"
    if kind == "receipt_tamper": receipt.write_text("{}")
    elif kind == "receipt_missing": receipt.unlink()
    elif kind == "summary_changed": (batch.output / "pilot-summary.json").write_text("{}")
    else:
        path = batch.output / "budget.json"
        ledger = json.loads(path.read_text())
        ledger["last_seen"] += 0.001
        path.write_text(json.dumps(ledger))
    with pytest.raises((RuntimeError, ValueError, KeyError)):
        full(batch, digest)
    assert not runner.batch2_paths("full")[1].exists()
    assert batch.worker.call_count == 1


def test_failed_preflight_prevents_claim_creation(batch, monkeypatch):
    monkeypatch.setattr(runner, "batch2_preflight", lambda *args: {"execution_ready": False})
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
        runner.read_batch2(runner.batch2_phase_binding("pilot"))
    with pytest.raises(FileExistsError):
        pilot(batch)
    if kind != "claim": assert runner.batch2_paths()[1].read_bytes() == original_claim
    assert batch.worker.call_count == 1


def test_global_lock_shared_with_prior_attempts_and_no_claim_on_contention(batch):
    assert runner.batch2_paths()[2] == runner.batch2_paths("full")[2] == runner.attempt_paths()[2]
    with runner.ExecutionLock(runner.attempt_paths()[2]):
        with pytest.raises(OSError): pilot(batch)
    assert not runner.batch2_paths()[1].exists()
    batch.worker.assert_not_called()


@pytest.mark.parametrize("name", ["m02-b-batch2", "m02-b-batch2.claim.json", "m02-b-batch2.claim.json.pending"])
def test_legacy_state_blocks_new_claims_without_migration(batch, name):
    path = runner.ROOT / "evidence" / name
    if name == "m02-b-batch2":
        path.mkdir()
        (path / "budget.json").write_bytes(b"expired legacy allocation")
        preserved = (path / "budget.json").read_bytes()
    else:
        path.write_bytes(b"corrupt legacy allocation")
        preserved = path.read_bytes()
    with pytest.raises(RuntimeError, match="Legacy"):
        pilot(batch)
    assert (path / "budget.json").read_bytes() == preserved if path.is_dir() else path.read_bytes() == preserved
    assert not (runner.ROOT / "evidence/m02-b-batch2-v2-pilot.claim.json").exists()
    batch.worker.assert_not_called()


@pytest.mark.parametrize("phase,limit", [("pilot", 180), ("full", 1620)])
def test_phase_claim_expiration_and_missing_state_fail_closed(batch, monkeypatch, phase, limit):
    digest = pilot(batch)["pilot_result_sha256"] if phase == "full" else None
    base = runner.batch2_phase_binding(phase, digest)
    with runner.ExecutionLock(runner.batch2_paths(phase)[2]) as shared:
        output, binding = runner.create_batch2(base, shared, phase=phase)
        state = json.loads((output / "budget.json").read_text())
        original = runner.batch2_paths(phase)[1].read_bytes()
        monkeypatch.setattr(runner.time, "time", lambda: state["started"] + limit)
        with pytest.raises(RuntimeError, match="expired"):
            runner.read_batch2(base, phase=phase)
        with pytest.raises(FileExistsError):
            runner.create_batch2(base, shared, phase=phase)
        assert runner.batch2_paths(phase)[1].read_bytes() == original


def test_full_resume_preserves_budget_and_skips_intact_completed_fit(batch):
    digest = pilot(batch)["pilot_result_sha256"]
    base = runner.batch2_phase_binding("full", digest)
    with runner.ExecutionLock(runner.batch2_paths("full")[2]) as shared:
        output, binding = runner.create_batch2(base, shared, phase="full")
        with runner.BatchBudget(output, binding, execution_lock=shared, require_existing=True) as budget:
            started = budget.data["started"]
            key = "full-rf48-l8-f1"
            budget.begin(key, 120)
            value = report("full", "rf48-l8", 1)
            value["reproducibility"] = binding
            path = output / (key + ".json")
            runner.atomic_json(path, value)
            budget.finish(key, "PASS", runner.text_hash(path))
    summary = runner.run_batch(batch.raw, "full", batch_id="batch-2", execute_authorized=True, resume_attempt=True, pilot_resource_review=digest)
    assert batch.worker.call_count == 12  # one pilot plus eleven remaining full fits
    assert summary["reserved_seconds"] == 1500
    assert json.loads((output / "budget.json").read_text())["started"] == started


def test_full_insufficient_remaining_time_blocks_all_fits(batch):
    digest = pilot(batch)["pilot_result_sha256"]
    base = runner.batch2_phase_binding("full", digest)
    with runner.ExecutionLock(runner.batch2_paths("full")[2]) as shared:
        output, _ = runner.create_batch2(base, shared, phase="full", clock=lambda: runner.time.time() - 121)
    with pytest.raises(RuntimeError, match="remaining budget"):
        runner.run_batch(batch.raw, "full", batch_id="batch-2", execute_authorized=True, resume_attempt=True, pilot_resource_review=digest)
    assert batch.worker.call_count == 1
    assert json.loads((output / "budget.json").read_text())["reserved_seconds"] == 0


@pytest.mark.parametrize("phase", ["pilot", "full"])
def test_private_worker_verifies_phase_claim_and_reservation_without_fitting(batch, monkeypatch, phase):
    digest = pilot(batch)["pilot_result_sha256"] if phase == "full" else None
    base = runner.batch2_phase_binding(phase, digest)
    case = "xgb48" if phase == "pilot" else "rf48-l8"
    with runner.ExecutionLock(runner.batch2_paths(phase)[2]) as shared:
        output, binding = runner.create_batch2(base, shared, phase=phase)
        with runner.BatchBudget(output, binding, execution_lock=shared, require_existing=True) as budget:
            budget.begin(runner.case_key(phase, case, 1), 120)
            scratch = output / "scratch-synthetic"
            scratch.mkdir()
            path = scratch / "spec.json"
            runner.atomic_json(path, {"raw_dir": str(batch.raw), "phase": phase, "case": case, "fold": 1, "binding": binding, "execute_authorized": True})
            monkeypatch.setattr(runner, "bindings", lambda: {})
            execute = Mock(return_value={"status": "PASS"})
            monkeypatch.setattr(runner, "execute_case", execute)
            monkeypatch.chdir(scratch)
            assert runner.main(["--worker-spec", str(path), "--execute-authorized"]) == 0
            execute.assert_called_once_with(str(batch.raw), phase, case, 1, execute_authorized=True, batch_id="batch-2")


def test_explicit_authorization_and_pilot_only_first_creation(batch):
    with pytest.raises(PermissionError): runner.run_batch2(batch.raw, "pilot", create_attempt=True)
    with pytest.raises(PermissionError): runner.run_batch2(batch.raw, "full", execute_authorized=True, create_attempt=True)
    assert not runner.batch2_paths()[1].exists()
    batch.worker.assert_not_called()


def test_atomic_creation_partial_failure_is_consumed_not_recreated(batch, monkeypatch):
    monkeypatch.setattr(runner, "atomic_json", Mock(side_effect=OSError("synthetic crash")))
    with runner.ExecutionLock(runner.batch2_paths()[2]) as shared:
        with pytest.raises(OSError): runner.create_batch2(runner.batch2_phase_binding("pilot"), shared)
        claim = runner.batch2_paths()[1].read_bytes()
        with pytest.raises(FileExistsError): runner.create_batch2(runner.batch2_phase_binding("pilot"), shared)
        with pytest.raises(RuntimeError): runner.read_batch2(runner.batch2_phase_binding("pilot"))
        assert runner.batch2_paths()[1].read_bytes() == claim


def test_delayed_review_leaves_full_allowance_fresh_and_pilot_immutable(batch, monkeypatch):
    result = pilot(batch)
    state = json.loads((batch.output / "budget.json").read_text())
    before = {p.name: p.read_bytes() for p in batch.output.iterdir()}
    monkeypatch.setattr(runner.time, "time", lambda: state["started"] + 86400)
    assert not runner.batch2_paths("full")[1].exists()
    summary = full(batch, result["pilot_result_sha256"])
    full_ledger = json.loads((runner.batch2_paths("full")[0] / "budget.json").read_text())
    assert full_ledger["started"] == state["started"] + 86400
    assert full_ledger["reserved_seconds"] == 1500
    assert summary["wall_seconds_remaining"] > 1600
    assert before == {p.name: p.read_bytes() for p in batch.output.iterdir()}
    assert runner.finalized_batch2_pilot()["result_sha256"] == result["pilot_result_sha256"]


@pytest.mark.parametrize("failure", ["FAIL", "RUNNING"])
def test_failed_or_interrupted_worker_blocks_restart(batch, failure):
    with runner.ExecutionLock(runner.batch2_paths()[2]) as shared:
        output, binding = runner.create_batch2(runner.batch2_phase_binding("pilot"), shared)
        with runner.BatchBudget(output, binding, execution_lock=shared, require_existing=True) as budget:
            budget.begin("pilot-xgb48-f1", 120)
            if failure == "FAIL": budget.finish("pilot-xgb48-f1", "FAIL", "a"*64)
    with pytest.raises(RuntimeError, match="interrupted"):
        runner.read_batch2(runner.batch2_phase_binding("pilot"))
    batch.worker.assert_not_called()


def test_180_budget_and_120_plus_5_reservation_persist(tmp_path):
    clock = Clock()
    binding = {"batch_id": "batch-2", "budget_version": 2, "budget_phase": "pilot"}
    with runner.BatchBudget(tmp_path, binding, clock=clock.wall, monotonic=clock.monotonic) as budget:
        assert budget.wall_remaining() == 180
        with pytest.raises(ValueError): budget.begin("pilot-rf48-l8-f1", 120)
        with pytest.raises(ValueError): budget.begin("full-xgb48-f1", 121)
        budget.begin("pilot-xgb48-f1", 120)
        budget.finish("pilot-xgb48-f1", "PASS", "a"*64)
    clock.advance(100)
    with runner.BatchBudget(tmp_path, binding, clock=clock.wall, monotonic=clock.monotonic) as budget:
        assert budget.data["reserved_seconds"] == 125 and budget.wall_remaining() == 80
        with pytest.raises(ValueError): budget.begin("full-xgb48-f1", 120)
        with pytest.raises(RuntimeError, match="exhausted"):
            budget.data["cases"] = {}; budget.data["reserved_seconds"] = 0
            budget.begin("pilot-xgb48-f1", 120)


def test_altered_eligibility_stops_full_without_comparison(batch):
    digest = pilot(batch)["pilot_result_sha256"]
    original = batch.worker.side_effect
    def mismatch(*args, **kwargs):
        value = original(*args, **kwargs)
        if args[2] == "rf48-d10": value["training_keys_sha256"] = "changed"
        return value
    batch.worker.side_effect = mismatch
    with pytest.raises(RuntimeError, match="Case failed"): full(batch, digest)
    assert not (runner.batch2_paths("full")[0] / "full-summary.json").exists()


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
    assert not runner.batch2_paths("full")[1].exists()


def test_default_batch2_cli_preflight_never_claims_or_dispatches(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    work = Mock()
    monkeypatch.setattr(runner, "run_batch", work)
    monkeypatch.setattr(runner, "batch2_preflight", lambda *args: {"execution_ready": False})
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
