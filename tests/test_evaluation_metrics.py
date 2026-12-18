import math

import pytest

from reliabilityml.evaluation_metrics import endpoint_metrics


def test_known_metrics_and_signed_error():
    scores = endpoint_metrics([0, 10, 40, 120], [2, 6, 46, 112])
    assert scores["count"] == 4
    assert scores["mae"] == pytest.approx(5)
    assert scores["rmse"] == pytest.approx(math.sqrt(30))
    assert scores["mean_signed_error"] == pytest.approx(-1)
    low, middle, high = (scores["by_actual_rul"][key] for key in ("0-30", "31-100", ">100"))
    assert low == {"count": 2, "mae": 3, "rmse": pytest.approx(math.sqrt(10)), "mean_signed_error": -1}
    assert middle == {"count": 1, "mae": 6, "rmse": 6, "mean_signed_error": 6}
    assert high == {"count": 1, "mae": 8, "rmse": 8, "mean_signed_error": -8}


def test_rul_band_boundaries_and_empty_band():
    scores = endpoint_metrics([0, 30, 31, 100, 101], [0, 30, 31, 100, 101])
    assert [band["count"] for band in scores["by_actual_rul"].values()] == [2, 2, 1]
    assert scores["mae"] == scores["rmse"] == scores["mean_signed_error"] == 0
    empty = endpoint_metrics([30], [32])["by_actual_rul"][">100"]
    assert empty == {"count": 0, "mae": None, "rmse": None, "mean_signed_error": None}


def test_metrics_do_not_clip_predictions_or_cap_labels():
    scores = endpoint_metrics([200], [-10])
    assert scores["mae"] == 210
    assert scores["mean_signed_error"] == -210


@pytest.mark.parametrize("actual,predicted", [
    ([], []), ([1, 2], [1]), ([[1]], [[1]]), ([1], [[1]]),
    ([float("nan")], [1]), ([1], [float("inf")]), ([-1], [1]),
    ([1], ["not-a-number"]), ([1e308], [-1e308]),
])
def test_invalid_metrics_inputs_rejected(actual, predicted):
    with pytest.raises(ValueError):
        endpoint_metrics(actual, predicted)


def test_large_finite_errors_do_not_overflow_rmse():
    result = endpoint_metrics([0, 0], [1e200, -1e200])
    assert result["rmse"] == pytest.approx(1e200)
    assert result["mae"] == pytest.approx(1e200)
    assert result["mean_signed_error"] == 0
