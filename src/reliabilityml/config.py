"""Runtime configuration with the original API defaults.

Read environment variables on demand so changes before model loading or
between requests retain their existing behavior.
"""

import os
from pathlib import Path
import re
from urllib.parse import urlparse
from urllib.request import url2pathname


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


API_KEY_PATTERN = re.compile(r"[A-Za-z0-9_-]{32,256}", re.ASCII)


def get_api_key() -> str:
    key = os.environ.get("RELIABILITYML_API_KEY", "")
    if API_KEY_PATTERN.fullmatch(key) is None:
        raise ValueError("A valid private-service API key is required")
    return key


def validate_v2_db_path(value: str | Path) -> Path:
    """Require operator-owned external storage; never adopt V1/model stores."""
    path = Path(value)
    if not path.is_absolute() or path.anchor.startswith("\\\\") or path != path.resolve():
        raise ValueError("An absolute non-symlink V2 database path is required")
    root = Path(__file__).resolve().parents[2]
    forbidden = (root, root.parent / "ReliabilityML")
    if any(path.is_relative_to(folder) for folder in forbidden):
        raise ValueError("V2 storage must be outside project and historical stores")
    if any(part.lower() in ("mlruns", "mlartifacts", "local_models") for part in path.parts):
        raise ValueError("Model artifact stores cannot contain V2 storage")
    model_uri = get_model_uri()
    if model_uri and model_uri.startswith("file:"):
        model_uri = url2pathname(urlparse(model_uri).path)
    if model_uri and Path(model_uri).is_absolute() and path.is_relative_to(Path(model_uri).resolve()):
        raise ValueError("Model export directories cannot contain V2 storage")
    if path.name.lower().startswith(("mlflow", "monitoring.db")):
        raise ValueError("Historical database names are not valid V2 storage")
    if not path.parent.is_dir():
        raise ValueError("The operator must provision the V2 storage directory")
    if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError("V2 storage must be a regular, non-hardlinked database")
    return path


def get_v2_db_path() -> Path:
    value = os.environ.get("RELIABILITYML_V2_DB")
    if not value:
        raise ValueError("Mandatory V2 storage is not configured")
    return validate_v2_db_path(value)


def get_max_history_size() -> int:
    value = int(
        os.environ.get("RELIABILITYML_MAX_HISTORY_SIZE", DEFAULT_MAX_HISTORY_SIZE)
    )
    if value < 1:
        raise ValueError("History limit must be a positive integer")
    return value
