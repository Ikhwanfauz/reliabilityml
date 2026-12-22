"""Synthetic lifecycle checks without training, real exports, or a registry."""

from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import mlflow
import numpy as np
import pytest

from reliabilityml import config, lifecycle_rehearsal, model_runtime


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    old_tracking = mlflow.get_tracking_uri()
    old_model_uri = os.environ.get("RELIABILITYML_MODEL_URI")
    model_runtime.get_model.cache_clear()
    monkeypatch.delenv("RELIABILITYML_MODEL_URI", raising=False)
    monkeypatch.setattr(config, "MLFLOW_TRACKING_URI", (tmp_path / "tracking").as_uri())
    source = tmp_path / "source"
    source.mkdir()
    payload = b"synthetic model, never deserialized"
    (source / "model.bin").write_bytes(payload)
    root = tmp_path / "rehearsal"
    root.mkdir()
    validations = []
    loads = []
    failures = set()
    trust = {
        "model_name": "synthetic-model",
        "model_version": "1",
        "model_id": "synthetic-model-id",
        "run_id": "synthetic-run-id",
    }

    def validate_export(path):
        path = Path(path).resolve()
        assert path.is_relative_to(tmp_path)
        validations.append(path)
        if (path / "model.bin").read_bytes() != payload:
            raise ValueError("Synthetic export integrity mismatch")
        return trust.copy()

    class FakeModel:
        def __init__(self, path):
            self.path = path

        def predict(self, rows):
            return np.asarray(rows, dtype=float).sum(axis=1)

    def load_model(path):
        assert isinstance(path, Path)
        path = path.resolve()
        assert path.is_relative_to(tmp_path)
        assert path.is_dir()
        loads.append(path.name)
        if path.name in failures:
            raise RuntimeError(f"Synthetic load failure: {path.name}")
        return FakeModel(path)

    monkeypatch.setattr(lifecycle_rehearsal, "validate_export", validate_export)
    monkeypatch.setattr(model_runtime, "load_trusted_model", load_model)
    try:
        yield SimpleNamespace(
            source=source, root=root, validations=validations,
            loads=loads, failures=failures,
        )
    finally:
        model_runtime.get_model.cache_clear()
        if old_model_uri is None:
            os.environ.pop("RELIABILITYML_MODEL_URI", None)
        else:
            os.environ["RELIABILITYML_MODEL_URI"] = old_model_uri
        mlflow.set_tracking_uri(old_tracking)


def accept(model):
    np.testing.assert_array_equal(model.predict([[1, 2], [4, 5]]), [3, 9])


def activate(lifecycle, slot, verify=accept):
    return lifecycle.switch(
        slot, approval=lifecycle.identities[slot].copy(), verify=verify,
    )


@pytest.mark.parametrize(
    "mismatch",
    [None, "empty", "other-deployment", "model_name", "model_version",
     "model_id", "run_id", "model_sha256", "extra"],
)
def test_switch_requires_approval_of_exact_target(sandbox, mismatch):
    lifecycle = lifecycle_rehearsal.IsolatedLifecycle(sandbox.root, sandbox.source)
    current = activate(lifecycle, "slot-a")
    approval = lifecycle.identities["slot-b"].copy()
    if mismatch is None:
        approval = None
    elif mismatch == "empty":
        approval = {}
    elif mismatch == "other-deployment":
        approval = lifecycle.identities["slot-a"].copy()
    else:
        approval[mismatch] = "not-the-approved-value"
    before_state = deepcopy(lifecycle.state)
    before_registry = (sandbox.root / "registry.json").read_bytes()
    before_validations = list(sandbox.validations)

    with pytest.raises(PermissionError, match="exact target identity"):
        lifecycle.switch("slot-b", approval=approval, verify=accept)

    assert sandbox.validations == before_validations
    assert sandbox.loads == ["slot-a"]
    assert model_runtime.get_model() is current
    assert os.environ["RELIABILITYML_MODEL_URI"] == str(sandbox.root / "slot-a")
    assert lifecycle.state == before_state
    assert (sandbox.root / "registry.json").read_bytes() == before_registry


def test_unknown_target_rejected_before_validation_or_loading(sandbox):
    lifecycle = lifecycle_rehearsal.IsolatedLifecycle(sandbox.root, sandbox.source)
    before_validations = list(sandbox.validations)

    with pytest.raises(PermissionError, match="exact target identity"):
        lifecycle.switch("unknown", approval={"deployment": "unknown"}, verify=accept)

    assert sandbox.validations == before_validations
    assert sandbox.loads == []
    assert lifecycle.state == {"active": None, "previous": None}
    assert model_runtime.get_model.cache_info().currsize == 0
    assert "RELIABILITYML_MODEL_URI" not in os.environ
    assert not (sandbox.root / "registry.json").exists()


def test_corrupt_target_rejected_before_loader_and_cache_change(sandbox):
    lifecycle = lifecycle_rehearsal.IsolatedLifecycle(sandbox.root, sandbox.source)
    current = activate(lifecycle, "slot-a")
    before_state = deepcopy(lifecycle.state)
    before_registry = (sandbox.root / "registry.json").read_bytes()
    (sandbox.root / "slot-b" / "model.bin").write_bytes(b"corrupted")

    with pytest.raises(ValueError, match="integrity mismatch"):
        activate(lifecycle, "slot-b")

    assert sandbox.loads == ["slot-a"]
    assert model_runtime.get_model() is current
    assert os.environ["RELIABILITYML_MODEL_URI"] == str(sandbox.root / "slot-a")
    assert lifecycle.state == before_state
    assert (sandbox.root / "registry.json").read_bytes() == before_registry


def test_a_b_a_records_identities_and_refreshes_cache_with_prediction_parity(sandbox):
    lifecycle = lifecycle_rehearsal.IsolatedLifecycle(sandbox.root, sandbox.source)
    models = []
    previous = None
    rows = [[1, 2], [4, 5]]
    for slot in ("slot-a", "slot-b", "slot-a"):
        model = activate(lifecycle, slot)
        models.append(model)
        assert model_runtime.get_model() is model
        assert model_runtime.get_model.cache_info().currsize == 1
        assert model.path == sandbox.root / slot
        assert os.environ["RELIABILITYML_MODEL_URI"] == str(sandbox.root / slot)
        assert lifecycle.state == {
            "active": lifecycle.identities[slot], "previous": previous,
        }
        assert lifecycle.state["active"] is not lifecycle.identities[slot]
        assert json.loads((sandbox.root / "registry.json").read_text()) == lifecycle.state
        assert not (sandbox.root / "registry.pending.json").exists()
        previous = lifecycle.state["active"]

    assert len({id(model) for model in models}) == 3
    assert sandbox.loads == ["slot-a", "slot-b", "slot-a"]
    assert lifecycle.state["previous"]["deployment"] == "slot-b"
    for model in models:
        np.testing.assert_array_equal(model.predict(rows), [3, 9])


@pytest.mark.parametrize("failure", ["verification", "loading"])
def test_failed_switch_recovers_previous_identity_cache_and_state(sandbox, failure):
    lifecycle = lifecycle_rehearsal.IsolatedLifecycle(sandbox.root, sandbox.source)
    original = activate(lifecycle, "slot-a")
    previous_active = lifecycle.state["active"]
    before_state = deepcopy(lifecycle.state)
    before_registry = (sandbox.root / "registry.json").read_bytes()
    verified = []

    def verify(model):
        verified.append(model.path.name)
        assert model_runtime.get_model() is model
        if model.path.name == "slot-b":
            raise ValueError("Synthetic B verification failure")
        accept(model)

    if failure == "loading":
        sandbox.failures.add("slot-b")
    error = ValueError if failure == "verification" else RuntimeError
    message = "B verification failure" if failure == "verification" else "load failure: slot-b"
    with pytest.raises(error, match=message):
        activate(lifecycle, "slot-b", verify)

    recovered = model_runtime.get_model()
    assert recovered is not original
    assert recovered.path == sandbox.root / "slot-a"
    assert sandbox.loads == ["slot-a", "slot-b", "slot-a"]
    assert verified == (["slot-b", "slot-a"] if failure == "verification" else ["slot-a"])
    np.testing.assert_array_equal(recovered.predict([[1, 2]]), original.predict([[1, 2]]))
    assert model_runtime.get_model.cache_info().currsize == 1
    assert os.environ["RELIABILITYML_MODEL_URI"] == str(sandbox.root / "slot-a")
    assert lifecycle.state == before_state
    assert lifecycle.state["active"] is previous_active
    assert (sandbox.root / "registry.json").read_bytes() == before_registry
    assert not (sandbox.root / "registry.pending.json").exists()


def test_failed_recovery_disables_serving_environment_and_cache(sandbox):
    lifecycle = lifecycle_rehearsal.IsolatedLifecycle(sandbox.root, sandbox.source)
    activate(lifecycle, "slot-a")
    before_state = deepcopy(lifecycle.state)
    before_registry = (sandbox.root / "registry.json").read_bytes()
    sandbox.failures.update(("slot-a", "slot-b"))

    with pytest.raises(RuntimeError, match="Recovery failed; serving disabled") as error:
        activate(lifecycle, "slot-b")

    assert str(error.value.__cause__) == "Synthetic load failure: slot-a"
    assert sandbox.loads == ["slot-a", "slot-b", "slot-a"]
    assert "RELIABILITYML_MODEL_URI" not in os.environ
    assert model_runtime.get_model.cache_info().currsize == 0
    with pytest.raises(RuntimeError, match="RELIABILITYML_MODEL_URI is not set"):
        model_runtime.get_model()
    assert model_runtime.get_model.cache_info().currsize == 0
    assert lifecycle.state == before_state
    assert (sandbox.root / "registry.json").read_bytes() == before_registry


@pytest.mark.parametrize("failure", ["verification", "loading"])
def test_initial_activation_failure_leaves_no_cache_or_configuration(sandbox, failure):
    lifecycle = lifecycle_rehearsal.IsolatedLifecycle(sandbox.root, sandbox.source)

    def reject(model):
        assert model_runtime.get_model() is model
        raise ValueError("Synthetic initial verification failure")

    if failure == "loading":
        sandbox.failures.add("slot-a")
    error = ValueError if failure == "verification" else RuntimeError
    message = "initial verification failure" if failure == "verification" else "load failure: slot-a"
    with pytest.raises(error, match=message):
        activate(lifecycle, "slot-a", reject)

    assert sandbox.loads == ["slot-a"]
    assert "RELIABILITYML_MODEL_URI" not in os.environ
    assert model_runtime.get_model.cache_info().currsize == 0
    assert lifecycle.state == {"active": None, "previous": None}
    assert not (sandbox.root / "registry.json").exists()
    assert not (sandbox.root / "registry.pending.json").exists()


def test_nonempty_root_rejected_before_source_validation(sandbox):
    marker = sandbox.root / "existing.txt"
    marker.write_text("must remain untouched", encoding="utf-8")

    with pytest.raises(ValueError, match="Empty temporary rehearsal directory required"):
        lifecycle_rehearsal.IsolatedLifecycle(sandbox.root, sandbox.source)

    assert marker.read_text() == "must remain untouched"
    assert set(sandbox.root.iterdir()) == {marker}
    assert sandbox.validations == []
    assert sandbox.loads == []


@pytest.mark.parametrize("authorization", [{}, {"execute_authorized": False}])
def test_rehearse_requires_authorization_before_any_work(sandbox, monkeypatch, authorization):
    def unexpected_work(*args, **kwargs):
        pytest.fail("Unauthorized rehearsal must not start work")

    monkeypatch.setattr(lifecycle_rehearsal, "validate_export", unexpected_work)
    monkeypatch.setattr(lifecycle_rehearsal, "IsolatedLifecycle", unexpected_work)
    monkeypatch.setattr(lifecycle_rehearsal.tempfile, "TemporaryDirectory", unexpected_work)
    monkeypatch.setattr(model_runtime.get_model, "cache_info", unexpected_work)

    with pytest.raises(PermissionError, match="Separate CEO rehearsal authorization required"):
        lifecycle_rehearsal.rehearse(sandbox.source, sandbox.root / "absent-raw", **authorization)

    assert sandbox.validations == []
    assert sandbox.loads == []
    assert list(sandbox.root.iterdir()) == []
    assert "RELIABILITYML_MODEL_URI" not in os.environ
