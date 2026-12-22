import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import skops.io as sio
import yaml
from sklearn.ensemble import RandomForestRegressor

from reliabilityml import evaluation_runner as runner, model_runtime
from reliabilityml.features import BASE_FEATURES, SENSORS


@pytest.fixture
def export(tmp_path, monkeypatch):
    trust = json.loads(runner.TRUST.read_text())
    columns = BASE_FEATURES + [f"{s}_mean_5" for s in SENSORS] + [f"{s}_std_5" for s in SENSORS]
    metadata = {
        "model_id": trust["model_id"], "run_id": trust["run_id"],
        "signature": {"inputs": json.dumps([{"name": c} for c in columns])},
        "flavors": {"sklearn": {
            "serialization_format": "skops", "code": None,
            "sklearn_version": trust["sklearn_version"],
            "pickled_model": "model.skops", "skops_trusted_types": trust["trusted_types"],
        }},
    }
    (tmp_path / "MLmodel").write_text(yaml.safe_dump(metadata))
    (tmp_path / "registered_model_meta").write_text(yaml.safe_dump({
        "model_name": trust["model_name"], "model_version": trust["model_version"],
    }))
    (tmp_path / "model.skops").write_bytes(b"synthetic-only")
    monkeypatch.setattr(runner, "MODEL_SHA256", runner.sha256(tmp_path / "model.skops"))
    monkeypatch.setattr(runner, "validate_export", Mock(return_value=trust))
    monkeypatch.setattr(sio, "get_untrusted_types", Mock(return_value=trust["trusted_types"]))
    model = RandomForestRegressor()
    model.n_features_in_ = 48
    model.feature_names_in_ = np.array(columns)
    monkeypatch.setattr(sio, "loads", Mock(return_value=model))
    return tmp_path, metadata, model


@pytest.mark.parametrize("failure", ["hash", "metadata", "signature", "types", "snapshot"])
def test_trust_failures_precede_deserialization(export, monkeypatch, failure):
    directory, metadata, _ = export
    if failure == "hash":
        monkeypatch.setattr(runner, "validate_export", Mock(side_effect=ValueError("checksum")))
    elif failure == "metadata":
        metadata["run_id"] = "unapproved"
    elif failure == "signature":
        metadata["signature"]["inputs"] = json.dumps([{"name": "rul"}])
    elif failure == "types":
        sio.get_untrusted_types.return_value = ["unapproved.Type"]
    else:
        (directory / "model.skops").write_bytes(b"changed-after-verification")
    (directory / "MLmodel").write_text(yaml.safe_dump(metadata))
    with pytest.raises(ValueError):
        runner.load_trusted_model(directory)
    sio.loads.assert_not_called()


def test_valid_export_reuses_pinned_checks_and_schema(export):
    directory, _, model = export
    assert runner.load_trusted_model(directory) is model
    assert runner.validate_export.call_count == 3
    sio.loads.assert_called_once()


def test_corrupt_schema_rejected_after_loading(export):
    directory, _, model = export
    model.feature_names_in_ = model.feature_names_in_[::-1]
    with pytest.raises(ValueError, match="schema"):
        runner.load_trusted_model(directory)


def test_file_uri_resolves_without_download(tmp_path):
    assert model_runtime.local_export(tmp_path.as_uri()) == tmp_path


@pytest.mark.parametrize("failure", ["corrupt", "missing", "extra"])
def test_real_export_validation_blocks_deserialization(tmp_path, monkeypatch, failure):
    trust = json.loads(runner.TRUST.read_text())
    for name in trust["files"]:
        (tmp_path / name).write_bytes(b"not-an-approved-export")
    if failure == "missing":
        (tmp_path / "MLmodel").unlink()
    elif failure == "extra":
        (tmp_path / "unexpected.py").write_text("unapproved")
    loader = Mock(side_effect=AssertionError("No deserialization allowed"))
    monkeypatch.setattr(sio, "loads", loader)
    with pytest.raises(ValueError):
        runner.load_trusted_model(tmp_path)
    loader.assert_not_called()


def test_missing_registry_store_never_initializes_database(tmp_path, monkeypatch):
    import mlflow
    missing = tmp_path / "absent.db"
    monkeypatch.setattr(model_runtime.config, "MLFLOW_TRACKING_URI", "sqlite:///" + str(missing))
    client = Mock(side_effect=AssertionError("Must not initialize registry"))
    monkeypatch.setattr(mlflow, "MlflowClient", client)
    with pytest.raises(ValueError, match="Existing local SQLite"):
        model_runtime.local_export("models:/ReliabilityML-FD001-RUL@champion")
    client.assert_not_called()
    assert not missing.exists()


@pytest.mark.parametrize("uri", ["https://example.com/model", "s3://bucket/model", "models:/other/2", "file://remote/share"])
def test_unapproved_uri_rejected(uri):
    with pytest.raises(ValueError):
        model_runtime.local_export(uri)


def test_changed_champion_alias_rejected_before_loading(tmp_path, monkeypatch):
    import mlflow
    store = tmp_path / "existing.db"
    store.touch()
    monkeypatch.setattr(model_runtime.config, "MLFLOW_TRACKING_URI", "sqlite:///" + str(store))
    client = Mock()
    client.get_model_version_by_alias.return_value = SimpleNamespace(
        name="ReliabilityML-FD001-RUL", version="3", run_id="wrong",
    )
    monkeypatch.setattr(mlflow, "MlflowClient", Mock(return_value=client))
    with pytest.raises(ValueError, match="identity"):
        model_runtime.local_export("models:/ReliabilityML-FD001-RUL@champion")


def test_existing_pinned_registry_source_resolves_locally(tmp_path, monkeypatch):
    import mlflow
    trust = json.loads(runner.TRUST.read_text())
    store = tmp_path / "existing.db"
    store.touch()
    monkeypatch.setattr(model_runtime.config, "MLFLOW_TRACKING_URI", "sqlite:///" + str(store))
    client = Mock()
    client.get_model_version.return_value = SimpleNamespace(
        name=trust["model_name"], version="2", run_id=trust["run_id"],
        source=f"models:/{trust['model_id']}",
    )
    client.get_logged_model.return_value = SimpleNamespace(
        source_run_id=trust["run_id"], artifact_location=tmp_path.as_uri(),
    )
    monkeypatch.setattr(mlflow, "MlflowClient", Mock(return_value=client))
    assert model_runtime.local_export("models:/ReliabilityML-FD001-RUL/2") == tmp_path
