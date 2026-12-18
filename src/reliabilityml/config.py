"""Runtime configuration with the original API defaults.

Read environment variables on demand so changes before model loading or
between requests retain their existing behavior.
"""

import os


MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"

# FD001 maxima: 362 training cycles and 303 test cycles per engine. A default
# of 512 keeps headroom while bounding per-request feature work. Override with
# a positive integer RELIABILITYML_MAX_HISTORY_SIZE, read on each request.
# This bounds observation count after JSON decoding, not raw request bytes.
DEFAULT_MAX_HISTORY_SIZE = 512


def get_model_uri(default: str | None = None) -> str | None:
    return os.environ.get("RELIABILITYML_MODEL_URI", default)


def get_monitoring_db() -> str | None:
    return os.environ.get("RELIABILITYML_MONITORING_DB")


def get_max_history_size() -> int:
    value = int(
        os.environ.get("RELIABILITYML_MAX_HISTORY_SIZE", DEFAULT_MAX_HISTORY_SIZE)
    )
    if value < 1:
        raise ValueError("History limit must be a positive integer")
    return value
