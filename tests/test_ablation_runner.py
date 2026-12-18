import hashlib
from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from reliabilityml import ablation_runner as runner
from reliabilityml.features import BASE_FEATURES


def fixture_history():
    rows = []
    for engine in (1, 2, 3):
        for cycle in range(1, 36):
            row = {name: float(engine * 10 + cycle) for name in BASE_FEATURES}
            row.update(engine_id=engine, cycle=cycle, rul=-999, failure_cycle=-999)
            rows.append(row)
    return pd.DataFrame(rows)


def fixture_protocol():
    return (
        {"fold": 1, "fit_ids": [1, 2], "check_ids": [3], "fit_rows": 70},
        {"dataset_partition": "train", "endpoints": [{"engine_id": 3, "cycle": 31, "eligible_30_cycle_window": True}]},
    )


def test_default_cli_is_read_only_and_never_dispatches_training(monkeypatch, tmp_path, capsys):
    work = Mock()
    monkeypatch.setattr(runner, "run_batch", work)
    monkeypatch.setattr(runner, "preflight", lambda config: {"execution_ready": True, "gpu_used": False})
    monkeypatch.chdir(tmp_path)
    assert runner.main([]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["training_executed"] is False
    work.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_library_defaults_fail_before_data_access(monkeypatch, tmp_path):
    loader = Mock()
    monkeypatch.setattr(runner, "load_training_protocol", loader)
    with pytest.raises(PermissionError):
        runner.execute_case(tmp_path, "pilot", "rf33", 1)
    with pytest.raises(PermissionError):
        runner.run_batch(tmp_path)
    with pytest.raises(PermissionError):
        runner.run_worker(tmp_path, "pilot", "rf33", 1, tmp_path, 60, {})
    loader.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_cli_execution_requires_input_and_worker_authorization(tmp_path):
    with pytest.raises(SystemExit):
        runner.main(["--execute-authorized"])
    with pytest.raises(SystemExit):
        runner.main(["--worker-spec", str(tmp_path / "spec.json")])


@pytest.mark.parametrize("case,count", [("rf33", 33), ("rf48", 48), ("rf93", 93), ("ridge33", 33)])
@pytest.mark.parametrize("phase,trees", [("pilot", 12), ("full", 120)])
def test_exact_approved_parameters_without_fitting(case, count, phase, trees):
    model = runner.make_model(case, phase, runner.load_config())
    if case.startswith("rf"):
        assert model.n_estimators == trees
        assert model.max_depth == 12 and model.min_samples_leaf == 3
        assert model.random_state == 42 and model.n_jobs == 4
        assert not hasattr(model, "estimators_")
    else:
        assert model.named_steps["ridge"].alpha == 10
        assert not hasattr(model.named_steps["standardscaler"], "mean_")


@pytest.mark.parametrize("count", [33, 48, 93])
def test_causal_inputs_identical_eligibility_and_target_separation(count):
    history = fixture_history()
    membership, context = fixture_protocol()
    x_fit, y_fit, x_check, y_check, identity = runner.prepare_fold(history, membership, context, count)
    assert x_fit.shape == (70, count) and x_check.shape == (1, count)
    assert y_fit.tolist() == list(range(34, -1, -1)) * 2
    assert y_check.tolist() == [4]
    assert identity["sample_count"] == 1 and identity["check_engine_ids"] == [3]
    assert not set(x_fit.columns) & {"engine_id", "rul", "failure_cycle", "final_cycle"}
    changed = history.copy()
    changed[["rul", "failure_cycle"]] = 1e9
    changed.loc[(changed["engine_id"] == 3) & (changed["cycle"] > 31), "sensor_2"] = 1e12
    again = runner.prepare_fold(changed, membership, context, count)
    pd.testing.assert_frame_equal(x_check, again[2])
    assert identity == again[4]
    assert identity == runner.prepare_fold(history, membership, context, 33)[4]


@pytest.mark.parametrize("kind", ["overlap", "missing_engine", "missing_endpoint", "official_context"])
def test_invalid_partitions_fail_closed(kind):
    membership, context = fixture_protocol()
    if kind == "overlap":
        membership["check_ids"] = [1]
    elif kind == "missing_engine":
        membership["fit_ids"] = [1, 99]
    elif kind == "missing_endpoint":
        membership["check_ids"] = [2, 3]
    else:
        context["dataset_partition"] = "test"
    with pytest.raises(ValueError):
        runner.prepare_fold(fixture_history(), membership, context, 33)


def test_ridge_scaler_fits_synthetic_training_only(monkeypatch):
    # Only the scaler computes synthetic statistics; predictive fitting is mocked.
    model = runner.make_model("ridge33", "pilot", runner.load_config())
    monkeypatch.setattr(model.named_steps["ridge"], "fit", Mock(return_value=model.named_steps["ridge"]))
    membership, context = fixture_protocol()
    x_fit, y_fit, x_check, _, _ = runner.prepare_fold(fixture_history(), membership, context, 33)
    model.fit(x_fit, y_fit)
    scaler = model.named_steps["standardscaler"]
    np.testing.assert_allclose(scaler.mean_, x_fit.mean())
    np.testing.assert_allclose(scaler.var_, x_fit.var(ddof=0))
    means = scaler.mean_.copy()
    scaler.transform(x_check * 1e8)
    np.testing.assert_array_equal(scaler.mean_, means)


def test_execute_uses_only_mocks_and_reports_raw_clipping(monkeypatch, tmp_path):
    history = fixture_history()
    membership, context = fixture_protocol()
    raw = tmp_path / "train_FD001.txt"
    raw.write_bytes(b"synthetic fixture only")
    frozen = {"splits.json": {"folds": [membership]}, "endpoints.json": {"contexts": {"cv_fold_1": context}}, "dataset.json": {"files": {"train_FD001.txt": {"sha256": hashlib.sha256(raw.read_bytes()).hexdigest()}}}}
    monkeypatch.setattr(runner, "load_training_protocol", lambda directory: (history, frozen))
    from reliabilityml import evaluation_supervisor
    monkeypatch.setattr(evaluation_supervisor, "process_affinity", lambda: 15)
    import threadpoolctl
    monkeypatch.setattr(threadpoolctl, "threadpool_info", lambda: [{"internal_api": "synthetic", "num_threads": 4}])
    monkeypatch.setattr(threadpoolctl, "threadpool_limits", lambda **kwargs: nullcontext())
    model = Mock()
    model.predict.return_value = [-2.0]
    monkeypatch.setattr(runner, "make_model", lambda *args: model)
    result = runner.execute_case(tmp_path, "pilot", "rf33", 1, execute_authorized=True)
    model.fit.assert_called_once()
    assert result["raw"]["mae"] == 6 and result["zero_clipped"]["mae"] == 4
    assert result["raw"]["mean_signed_error"] == -6
    assert result["clipping"] == {"changed_count": 1, "raw_minimum": -2, "maximum_adjustment": 2}
    assert result["assessment"] == "engineering_capacity_only_not_model_selection"


@pytest.mark.parametrize("field,value", [("threads", 8), ("batch_seconds", 7200), ("pilot_rf_trees", 120), ("device", "gpu")])
def test_config_tampering_rejected(monkeypatch, tmp_path, field, value):
    config = runner.load_config()
    config[field] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(runner, "CONFIG", path)
    with pytest.raises(ValueError):
        runner.load_config()


def test_frozen_anchor_tampering_rejected(monkeypatch, tmp_path):
    (tmp_path / "checksums.json").write_text("{}")
    monkeypatch.setattr(runner, "FROZEN", tmp_path)
    with pytest.raises(ValueError, match="anchor"):
        runner._frozen()


def test_bad_training_hash_never_opens_official_data(monkeypatch, tmp_path):
    (tmp_path / "train_FD001.txt").write_bytes(b"synthetic corrupt training fixture")
    monkeypatch.setattr(runner, "_frozen", lambda: {})
    accessed = []
    original = Path.read_bytes
    def traced(path):
        accessed.append(path.name)
        return original(path)
    monkeypatch.setattr(Path, "read_bytes", traced)
    with pytest.raises(ValueError, match="Training dataset hash"):
        runner.load_training_protocol(tmp_path)
    assert accessed == ["train_FD001.txt"]


@pytest.mark.parametrize("change,reason", [("ram", "low_available_ram"), ("memory", "memory_pressure"), ("cpu", "cpu_pressure_or_unknown"), ("unknown", "cpu_pressure_or_unknown")])
def test_preflight_blocks_pressure_without_using_gpu(monkeypatch, change, reason):
    hardware = {"available_logical_cpus": 4, "available_ram_bytes": 8*1024**3, "memory_load_percent": 20, "cpu_busy_percent": 10, "gpu_used": False}
    if change == "ram": hardware["available_ram_bytes"] = 1
    if change == "memory": hardware["memory_load_percent"] = 90
    if change == "cpu": hardware["cpu_busy_percent"] = 95
    if change == "unknown": hardware["cpu_busy_percent"] = None
    monkeypatch.setattr(runner, "_hardware", lambda: hardware)
    report = runner.preflight()
    assert not report["execution_ready"] and reason in report["stop_reasons"]
    assert report["gpu_used"] is False


def test_attempt_selection_without_execution_stays_read_only(monkeypatch, tmp_path, capsys):
    work = Mock()
    monkeypatch.setattr(runner, "run_batch", work)
    monkeypatch.setattr(runner, "preflight", lambda config: {"execution_ready": True})
    monkeypatch.chdir(tmp_path)
    assert runner.main(["--attempt-id", "attempt-2", "--phase", "full"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["attempt_id"] == "attempt-2" and report["training_executed"] is False
    work.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("arguments", [
    ["--attempt-id", "attempt-3"],
    ["--attempt-id", "attempt-2", "--create-attempt"],
    ["--create-attempt", "--execute-authorized"],
    ["--attempt-id", "attempt-2", "--create-attempt", "--resume-attempt", "--execute-authorized"],
])
def test_attempt_cli_rejects_unsupported_or_unapproved_activation(monkeypatch, tmp_path, arguments):
    work = Mock()
    monkeypatch.setattr(runner, "run_batch", work)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit): runner.main(arguments)
    work.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("options", [
    {"attempt_id": "attempt-2"},
    {"attempt_id": "attempt-3", "create_attempt": True},
    {"attempt_id": "attempt-2", "create_attempt": True, "resume_attempt": True},
    {"create_attempt": True},
])
def test_library_requires_explicit_single_attempt_action_before_writes(tmp_path, options):
    with pytest.raises(ValueError):
        runner.run_batch(tmp_path, "full", execute_authorized=True, **options)
    assert list(tmp_path.iterdir()) == []
