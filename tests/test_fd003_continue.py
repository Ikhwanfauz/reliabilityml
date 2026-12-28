"""Synthetic continuation tests for the FD003 full-evaluation recovery path.

These tests never fit real data or models. They exercise the exclusive
continuation namespace, the pinned Attempt 3 pilot reference, the preserved
original four case receipts, and the create/duplicate safeguards using mocks
and read-only evidence access only.
"""
import copy
import json
import os
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from reliabilityml import ablation_runner as legacy
from reliabilityml import fd003_foundation as foundation
from reliabilityml import fd003_runner as runner

ROOT = Path(__file__).resolve().parents[1]
A3_FINALIZED_SHA256 = "46823da6406637129fe695af995a565d1648ae834a13492b5d1c7eda85a6899d"

PILOT_REPORTS = [
    {"case": "lstm32", "fold": 1, "status": "PASS", "resources": {"wall_seconds": 1.0}, "training": {"epochs_ran": 5, "inner_fit_seconds": 1.0}, "fit_rows": 70, "inner_training_rows": 50},
    {"case": "gru32", "fold": 1, "status": "PASS", "resources": {"wall_seconds": 1.0}, "training": {"epochs_ran": 5, "inner_fit_seconds": 1.0}, "fit_rows": 70, "inner_training_rows": 50},
    {"case": "rf-matched", "fold": 1, "status": "PASS", "resources": {"wall_seconds": 1.0}, "training": {"fit_seconds": 1.0}},
]


def test_continue_matrix_and_budget():
    assert runner.matrix("full-continue") == [
        ("gru32", 2, 600),
        ("rf-matched", 2, 120),
        ("lstm32", 3, 600),
        ("gru32", 3, 600),
        ("rf-matched", 3, 120),
    ]
    assert runner.phase_budget_seconds("full-continue") == runner.FULL_CONTINUE_BUDGET_SECONDS
    assert runner.FULL_CONTINUE_BUDGET_SECONDS >= 3 * 605 + 2 * 125
    assert runner.FULL_CONTINUE_DIRECTORY == "m02-d-fd003-v1-full-continue-attempt-2"


def test_continue_phase_binding_binds_valid_pilot(monkeypatch):
    base = {
        "protocol": "fd003-dl-v1",
        "source_sha256": {runner.SOURCE_FILES[0]: "0" * 64},
        "config_sha256": "0" * 64,
    }
    reference = {
        "namespace": runner.ATTEMPT_3_DIRECTORY,
        "attempt_id": "attempt-3",
        "finalized_sha256": A3_FINALIZED_SHA256,
        "reports": PILOT_REPORTS,
    }
    monkeypatch.setattr(runner, "finalized_pilot", lambda b, **kwargs: reference)
    monkeypatch.setattr(runner, "capacity_projection", lambda reports: None)
    monkeypatch.setattr(runner, "verify_original_full_cases", lambda: {"lstm32-f1": "a" * 64})
    binding = runner.phase_binding(base, "full-continue", A3_FINALIZED_SHA256)
    assert binding["phase"] == "full-continue"
    assert binding["pilot_reference"]["finalized_sha256"] == A3_FINALIZED_SHA256
    assert binding["pilot_reference"]["attempt_id"] == "attempt-3"
    assert binding["original_case_sha256"] == {"lstm32-f1": "a" * 64}


def test_continue_phase_binding_rejects_wrong_or_missing_pilot(monkeypatch):
    base = {"protocol": "fd003-dl-v1", "source_sha256": {runner.SOURCE_FILES[0]: "0" * 64}}
    reference = {"finalized_sha256": A3_FINALIZED_SHA256, "reports": PILOT_REPORTS}
    monkeypatch.setattr(runner, "finalized_pilot", lambda b, **kwargs: reference)
    monkeypatch.setattr(runner, "verify_original_full_cases", lambda: {})
    for reviewed in (None, "0" * 64, A3_FINALIZED_SHA256.upper()):
        with pytest.raises(PermissionError):
            runner.phase_binding(base, "full-continue", reviewed)


@pytest.mark.local_evidence
def test_continue_verify_original_full_cases():
    result = runner.verify_original_full_cases()
    assert set(result.keys()) == {"lstm32-f1", "gru32-f1", "rf-matched-f1", "lstm32-f2"}
    for digest in result.values():
        assert len(digest) == 64
        assert all(character in "0123456789abcdef" for character in digest)


def test_continue_create_duplicate_create_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    out = evidence / runner.FULL_CONTINUE_DIRECTORY
    claim = evidence / (runner.FULL_CONTINUE_DIRECTORY + ".claim.json")
    base = {"protocol": "fd003-dl-v1", "source_sha256": {runner.SOURCE_FILES[0]: "0" * 64}}
    reference = {
        "finalized_sha256": A3_FINALIZED_SHA256,
        "reports": PILOT_REPORTS,
    }
    monkeypatch.setattr(runner, "finalized_pilot", lambda b, **kwargs: reference)
    monkeypatch.setattr(runner, "verify_original_full_cases", lambda: {})
    binding = runner.phase_binding(base, "full-continue", A3_FINALIZED_SHA256)
    shared = runner.legacy.ExecutionLock(evidence / "m02-b-execution.lock")
    shared.__enter__()
    try:
        runner.create_phase(binding, shared)
        assert out.is_dir() and claim.is_file()
        with pytest.raises(FileExistsError):
            runner.create_phase(binding, shared)
    finally:
        shared.__exit__(None, None, None)


def _copy_original_full_to_tmp(tmp_path):
    """Copy the real interrupted full-phase tree into tmp_path/evidence (read-only copy)."""
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    real = ROOT / "evidence" / runner.FULL_CONTINUE_ORIGINAL_NAMESPACE
    dest = evidence / runner.FULL_CONTINUE_ORIGINAL_NAMESPACE
    dest.mkdir()
    for name in ("budget.json", "lstm32-f1.json", "gru32-f1.json", "rf-matched-f1.json", "lstm32-f2.json"):
        (dest / name).write_bytes((real / name).read_bytes())
    claim_src = ROOT / "evidence" / (runner.FULL_CONTINUE_ORIGINAL_NAMESPACE + ".claim.json")
    (evidence / (runner.FULL_CONTINUE_ORIGINAL_NAMESPACE + ".claim.json")).write_bytes(claim_src.read_bytes())
    return dest


@pytest.mark.local_evidence
def test_continue_tampered_original_case_rejected(tmp_path, monkeypatch):
    """Tampering one original full-phase case receipt must reject verification."""
    out = _copy_original_full_to_tmp(tmp_path)
    claim = tmp_path / (runner.FULL_CONTINUE_ORIGINAL_NAMESPACE + ".claim.json")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    tampered = out / "lstm32-f1.json"
    tampered.write_bytes(tampered.read_bytes() + b" ")
    with pytest.raises(ValueError):
        runner.verify_original_full_cases()


@pytest.mark.local_evidence
def test_continue_nonpass_original_case_rejected(tmp_path, monkeypatch):
    """A non-PASS original full case must reject verification."""
    out = _copy_original_full_to_tmp(tmp_path)
    claim = tmp_path / (runner.FULL_CONTINUE_ORIGINAL_NAMESPACE + ".claim.json")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    budget = out / "budget.json"
    data = json.loads(budget.read_text())
    data["cases"]["lstm32-f1"]["status"] = "FAIL"
    budget.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        runner.verify_original_full_cases()


@pytest.mark.skipif(sys.platform == "win32", reason="symlink creation requires admin privileges on Windows")
@pytest.mark.local_evidence
def test_continue_symlink_original_case_rejected(tmp_path, monkeypatch):
    """A symlinked original full-phase case must reject verification."""
    out = _copy_original_full_to_tmp(tmp_path)
    claim = tmp_path / (runner.FULL_CONTINUE_ORIGINAL_NAMESPACE + ".claim.json")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    target = out / "lstm32-f1.json"
    symlink_path = out / "lstm32-f1-link.json"
    symlink_path.symlink_to(target)
    with pytest.raises(ValueError):
        runner.verify_original_full_cases()


def test_full_continue_cli_review_pilot_sha_propagation(tmp_path, monkeypatch, capsys):
    """--review-pilot-sha must reach run() for full-continue; missing/wrong SHA rejected."""
    raw = tmp_path / "raw"
    raw.mkdir()
    calls = []

    def fake_run(raw_dir, phase="pilot", *, execute_authorized=False, create=False,
                 resume=False, reviewed_pilot=None, attempt_id=None):
        calls.append(reviewed_pilot)
        return {"phase": phase}
    monkeypatch.setattr(runner, "run", fake_run)

    # Correct SHA propagates to run()
    assert runner.main([
        "--raw-dir", str(raw), "--phase", "full-continue",
        "--execute-authorized", "--create-attempt",
        "--review-pilot-sha", runner.ATTEMPT_3_FINALIZED_SHA256,
    ]) == 0
    assert calls == [runner.ATTEMPT_3_FINALIZED_SHA256]

    # Missing/wrong SHA rejected by phase_binding
    base = {
        "protocol": "fd003-dl-v1",
        "source_sha256": {runner.SOURCE_FILES[0]: "0" * 64},
        "config_sha256": "0" * 64,
    }
    reference = {
        "finalized_sha256": runner.ATTEMPT_3_FINALIZED_SHA256,
        "reports": PILOT_REPORTS,
    }
    monkeypatch.setattr(runner, "finalized_pilot", lambda b, **kwargs: reference)
    monkeypatch.setattr(runner, "capacity_projection", lambda reports: None)
    for reviewed in (None, "0" * 64, runner.ATTEMPT_3_FINALIZED_SHA256.upper()):
        with pytest.raises(PermissionError):
            runner.phase_binding(base, "full-continue", reviewed)


@pytest.mark.local_evidence
def test_full_continue_interrupted_full_phase_cannot_be_reused(tmp_path, monkeypatch):
    """Interrupted full phase cannot be reactivated, reset or reused via create_phase."""
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    real_full = ROOT / "evidence" / runner.FULL_CONTINUE_ORIGINAL_NAMESPACE
    dest = evidence / runner.FULL_CONTINUE_ORIGINAL_NAMESPACE
    dest.mkdir()
    for name in ("budget.json", "lstm32-f1.json", "gru32-f1.json",
                 "rf-matched-f1.json", "lstm32-f2.json"):
        (dest / name).write_bytes((real_full / name).read_bytes())
    claim_src = ROOT / "evidence" / (runner.FULL_CONTINUE_ORIGINAL_NAMESPACE + ".claim.json")
    (evidence / (runner.FULL_CONTINUE_ORIGINAL_NAMESPACE + ".claim.json")).write_bytes(
        claim_src.read_bytes()
    )

    out, claim, lock = runner.paths("full")
    assert out.exists() and claim.exists()

    shared = runner.legacy.ExecutionLock(lock)
    shared.__enter__()
    try:
        binding = {"phase": "full", "source_sha256": {runner.SOURCE_FILES[0]: "0" * 64}}
        with pytest.raises(FileExistsError):
            runner.create_phase(binding, shared)
    finally:
        shared.__exit__(None, None, None)


@pytest.fixture
def real_continuation_preflight(tmp_path, monkeypatch):
    original = _copy_original_full_to_tmp(tmp_path)
    evidence = tmp_path / "evidence"
    pilot = evidence / runner.ATTEMPT_3_DIRECTORY
    pilot.mkdir()
    claim = evidence / (runner.ATTEMPT_3_DIRECTORY + ".claim.json")
    claim.write_bytes((ROOT / "evidence" / claim.name).read_bytes())
    for path in (ROOT / "evidence" / pilot.name).iterdir():
        (pilot / path.name).write_bytes(path.read_bytes())
    # Keep the failed original pilot present: selecting it must not pass.
    failed = evidence / runner.ATTEMPT_1_DIRECTORY
    failed.mkdir()
    for path in (ROOT / "evidence" / failed.name).iterdir():
        (failed / path.name).write_bytes(path.read_bytes())
    failed_claim = evidence / runner.ATTEMPT_1_CLAIM
    failed_claim.write_bytes((ROOT / "evidence" / failed_claim.name).read_bytes())

    historical = json.loads(claim.read_text())["binding"]
    base = {k: copy.deepcopy(v) for k, v in historical.items() if k not in (
        "phase", "attempt_id", "attempt_1_reference", "attempt_2_reference",
    )}
    frozen = ROOT / "configs/evaluation/fd003-v1"
    provenance = json.loads((frozen / "dataset.json").read_text())["provenance"]["source_sha256"]
    names = set(runner.SOURCE_FILES) | set(provenance)
    names.add(str(runner.CONFIG.relative_to(ROOT)))
    names.update(str(path.relative_to(ROOT)) for path in frozen.glob("*.json"))
    for name in names:
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
    base["source_sha256"] = {name: legacy.byte_hash(tmp_path / name) for name in runner.SOURCE_FILES}
    monkeypatch.setattr(runner, "CONFIG", tmp_path / runner.CONFIG.relative_to(ROOT))
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    # Stub only external prerequisites; all reference/hash/ledger validation is real.
    monkeypatch.setattr(runner, "base_binding", lambda interpreter: copy.deepcopy(base))
    monkeypatch.setattr(runner, "load_training_protocol", lambda source: (None, None))
    monkeypatch.setattr(runner.legacy, "preflight", lambda config: {
        "execution_ready": True, "stop_reasons": [], "available_ram_bytes": 6 * 1024**3,
        "memory_load_percent": 50, "cpu_busy_percent": 0, "available_logical_cpus": 4,
        "gpu_used": False,
    })
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda path: Mock(free=10 * 1024**3))
    probe = Mock(return_value={"executed": False, "execution_ready": True})
    monkeypatch.setattr(runner, "startup_probe", probe)
    forbidden = Mock(side_effect=AssertionError("No activation or worker execution allowed"))
    monkeypatch.setattr(runner, "create_phase", forbidden)
    monkeypatch.setattr(runner, "run_case_worker", forbidden)
    return {
        "pilot": pilot, "claim": claim, "base": base, "historical": historical,
        "original": original, "probe": probe, "forbidden": forbidden,
    }


@pytest.mark.local_evidence
def test_real_continuation_preflight_selects_finalized_attempt_3(real_continuation_preflight):
    state = real_continuation_preflight
    evidence = runner.ROOT / "evidence"
    before = {str(p.relative_to(evidence)): p.read_bytes() for p in evidence.rglob("*") if p.is_file()}
    ready = runner.preflight(
        raw_dir="synthetic-source", interpreter=Path(sys.executable),
        phase="full-continue", reviewed_pilot=A3_FINALIZED_SHA256,
    )
    assert ready["execution_ready"] is True and ready["stop_reasons"] == []
    assert ready["required_seconds"] == 2065 and ready["remaining_seconds"] == 2100
    reference = runner.finalized_pilot(state["base"], attempt_id="attempt-3")
    assert reference["namespace"] == runner.ATTEMPT_3_DIRECTORY
    assert reference["finalized_sha256"] == A3_FINALIZED_SHA256
    assert reference["historical_reproducibility"]["source_sha256"] == state["historical"]["source_sha256"]
    assert reference["historical_reproducibility"]["source_sha256"][runner.SOURCE_FILES[0]] != state["base"]["source_sha256"][runner.SOURCE_FILES[0]]
    assert runner.paths("pilot")[0].name == runner.ATTEMPT_1_DIRECTORY
    assert runner.paths("pilot", attempt_id="attempt-2")[0].name == runner.ATTEMPT_2_DIRECTORY
    assert runner.paths("pilot", attempt_id="attempt-3")[0] == state["pilot"]
    with pytest.raises(ValueError, match="limited to the pilot phase"):
        runner.paths("full", attempt_id="attempt-3")
    assert before == {str(p.relative_to(evidence)): p.read_bytes() for p in evidence.rglob("*") if p.is_file()}
    assert not runner.paths("full-continue")[0].exists()
    assert not runner.paths("full-continue")[1].exists()
    state["probe"].assert_called_once()
    state["forbidden"].assert_not_called()


@pytest.mark.parametrize("name", [
    "claim", "budget.json", "summary.json", "finalized.json",
    "lstm32-f1.json", "gru32-f1.json", "rf-matched-f1.json",
])
@pytest.mark.parametrize("change", ["missing", "tampered"])
@pytest.mark.local_evidence
def test_real_continuation_preflight_rejects_bad_attempt_3_receipts(real_continuation_preflight, name, change):
    state = real_continuation_preflight
    target = state["claim"] if name == "claim" else state["pilot"] / name
    if change == "missing":
        target.unlink()
    else:
        target.write_bytes(target.read_bytes() + b" ")
    ready = runner.preflight(
        raw_dir="synthetic-source", interpreter=Path(sys.executable),
        phase="full-continue", reviewed_pilot=A3_FINALIZED_SHA256,
    )
    assert ready["execution_ready"] is False
    assert any(reason.startswith("protocol_runtime_or_phase_unverified:") for reason in ready["stop_reasons"])
    assert ready["startup_probe"]["executed"] is False
    state["probe"].assert_not_called()
    state["forbidden"].assert_not_called()
    assert not runner.paths("full-continue")[0].exists()
    assert not runner.paths("full-continue")[1].exists()


@pytest.mark.parametrize("field", ["source_sha256", "tensorflow_runtime", "review"])
@pytest.mark.local_evidence
def test_real_continuation_preflight_rejects_changed_current_binding(real_continuation_preflight, field):
    state = real_continuation_preflight
    reviewed = A3_FINALIZED_SHA256
    if field == "source_sha256":
        state["base"][field][runner.SOURCE_FILES[0]] = "0" * 64
    elif field == "tensorflow_runtime":
        state["base"][field]["pandas"] = "unapproved"
    else:
        reviewed = "0" * 64
    ready = runner.preflight(
        raw_dir="synthetic-source", interpreter=Path(sys.executable),
        phase="full-continue", reviewed_pilot=reviewed,
    )
    assert ready["execution_ready"] is False
    assert any(reason.startswith("protocol_runtime_or_phase_unverified:") for reason in ready["stop_reasons"])
    state["probe"].assert_not_called()
    state["forbidden"].assert_not_called()


@pytest.mark.local_evidence
def test_new_continuation_namespace_preserves_consumed_attempt(real_continuation_preflight):
    state = real_continuation_preflight
    evidence = runner.ROOT / "evidence"
    failed_name = "m02-d-fd003-v1-full-continue"
    failed = evidence / failed_name
    failed.mkdir()
    failed_claim = evidence / (failed_name + ".claim.json")
    failed_claim.write_bytes((ROOT / "evidence" / failed_claim.name).read_bytes())
    for path in (ROOT / "evidence" / failed_name).iterdir():
        (failed / path.name).write_bytes(path.read_bytes())
    before = {p: p.read_bytes() for p in [failed_claim, *failed.iterdir()]}
    assert json.loads((failed / "budget.json").read_text())["cases"]["gru32-f2"]["status"] == "FAIL"
    ready = runner.preflight(
        raw_dir="synthetic-source", interpreter=Path(sys.executable),
        phase="full-continue", reviewed_pilot=A3_FINALIZED_SHA256,
    )
    assert ready["execution_ready"] is True
    assert ready["remaining_seconds"] == 2100 and ready["required_seconds"] == 2065
    binding = runner.phase_binding(state["base"], "full-continue", A3_FINALIZED_SHA256)
    assert binding["pilot_reference"]["finalized_sha256"] == A3_FINALIZED_SHA256
    assert binding["original_case_sha256"] == runner.verify_original_full_cases()
    out, claim, lock = runner.paths("full-continue")
    assert out.name == runner.FULL_CONTINUE_DIRECTORY == failed_name + "-attempt-2"
    assert claim.name == runner.FULL_CONTINUE_DIRECTORY + ".claim.json"
    assert lock == evidence / "m02-b-execution.lock"
    assert not out.exists() and not claim.exists()
    assert before == {p: p.read_bytes() for p in before}
    state["forbidden"].assert_not_called()
