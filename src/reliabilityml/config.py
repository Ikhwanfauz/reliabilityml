"""Runtime configuration with the original API defaults.

Read environment variables on demand so changes before model loading or
between requests retain their existing behavior.
"""

import os


MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"


def get_model_uri(default: str | None = None) -> str | None:
    return os.environ.get("RELIABILITYML_MODEL_URI", default)


def get_monitoring_db() -> str | None:
    return os.environ.get("RELIABILITYML_MONITORING_DB")
