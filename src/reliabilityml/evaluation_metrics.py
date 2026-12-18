"""Endpoint regression summaries; positive signed error overestimates life."""

import numpy as np


def endpoint_metrics(actual, predicted) -> dict:
    """Score uncapped RUL in cycles, without clipping predictions.

    Bands use actual RUL: [0, 30], (30, 100], (100, infinity).
    Empty bands have count zero and null metrics, not misleading zero errors.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or actual.size == 0 or actual.shape != predicted.shape:
        raise ValueError("Expected matching nonempty one-dimensional arrays")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("RUL values and predictions must be finite")
    if (actual < 0).any():
        raise ValueError("Actual RUL must be nonnegative")

    def summary(truth, estimates):
        if truth.size == 0:
            return {"count": 0, "mae": None, "rmse": None, "mean_signed_error": None}
        # Scale the norm to avoid squaring a large finite error directly.
        with np.errstate(over="raise", invalid="raise"):
            try:
                errors = estimates - truth
                scale = np.max(np.abs(errors))
                normalized = errors / scale if scale else errors
                return {
                    "count": int(truth.size),
                    "mae": float(np.mean(np.abs(normalized)) * scale),
                    "rmse": float(np.sqrt(np.mean(normalized**2)) * scale),
                    "mean_signed_error": float(np.mean(normalized) * scale),
                }
            except FloatingPointError as error:
                raise ValueError("Errors exceed supported numeric range") from error

    return {
        **summary(actual, predicted),
        "by_actual_rul": {
            name: summary(actual[mask], predicted[mask])
            for name, mask in (
                ("0-30", actual <= 30),
                ("31-100", (actual > 30) & (actual <= 100)),
                (">100", actual > 100),
            )
        },
    }
