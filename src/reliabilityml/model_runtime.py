"""Lazy, process-local model loading for inference."""

from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import mlflow

from reliabilityml import config
from reliabilityml.evaluation_runner import load_trusted_model

_verified_model = None
_verified_identity = None


def loaded_model_identity(model):
    """Identity belongs to the verified cached object, never its configured URI."""
    return dict(_verified_identity) if model is _verified_model else None


def local_export(model_uri):
    """Resolve existing local exports; never download or execute artifact code."""
    if model_uri.startswith("models:/"):
        from mlflow import MlflowClient
        import json
        from reliabilityml.evaluation_runner import TRUST
        trust = json.loads(TRUST.read_text())
        target = model_uri[len("models:/"):]
        if target not in (
            f"{trust['model_name']}/{trust['model_version']}",
            f"{trust['model_name']}@champion",
        ):
            raise ValueError("Unapproved registry model reference")
        # Do not allow MLflow to initialize a missing default SQLite store.
        tracking = config.MLFLOW_TRACKING_URI
        if not tracking.startswith("sqlite:///") or not Path(tracking[len("sqlite:///"):]).is_file():
            raise ValueError("Existing local SQLite registry required")
        client = MlflowClient(tracking_uri=tracking, registry_uri=tracking)
        if "@" in target:
            registered = client.get_model_version_by_alias(trust["model_name"], "champion")
        else:
            registered = client.get_model_version(trust["model_name"], trust["model_version"])
        if (registered.name, str(registered.version), registered.run_id) != (
            trust["model_name"], trust["model_version"], trust["run_id"],
        ):
            raise ValueError("Registry champion identity mismatch")
        model_uri = registered.source
        if model_uri == f"models:/{trust['model_id']}":
            logged = client.get_logged_model(trust["model_id"])
            if logged.source_run_id != trust["run_id"]:
                raise ValueError("Logged model identity mismatch")
            model_uri = logged.artifact_location
    if model_uri.startswith("file:"):
        parsed = urlparse(model_uri)
        if parsed.netloc not in ("", "localhost") or parsed.query or parsed.fragment:
            raise ValueError("Only local file exports are supported")
        return Path(url2pathname(parsed.path))
    if ":/" in model_uri and not (len(model_uri) > 2 and model_uri[1] == ":"):
        raise ValueError("Only existing local model exports are supported")
    return Path(model_uri)


@lru_cache
def get_model():
    global _verified_model, _verified_identity
    model_uri = config.get_model_uri()
    if not model_uri:
        raise RuntimeError("RELIABILITYML_MODEL_URI is not set")

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    model = load_trusted_model(local_export(model_uri))
    from reliabilityml.monitoring_contract import approved_identity
    _verified_identity = approved_identity()
    _verified_model = model
    return model
