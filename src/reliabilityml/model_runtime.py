"""Lazy, process-local model loading for inference."""

from functools import lru_cache

import mlflow
import mlflow.sklearn

from reliabilityml import config


@lru_cache
def get_model():
    model_uri = config.get_model_uri()
    if not model_uri:
        raise RuntimeError("RELIABILITYML_MODEL_URI is not set")

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    return mlflow.sklearn.load_model(model_uri)
