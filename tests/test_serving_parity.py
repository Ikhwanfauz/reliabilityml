"""Prediction-only RF48 parity; external assets are explicitly opt-in."""

import os
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from threadpoolctl import threadpool_limits

from reliabilityml import api, evaluation_runner, model_runtime
from reliabilityml.data import load_history
from reliabilityml.evaluation_foundation import EXPECTED_FILES
from reliabilityml.features import BASE_FEATURES, SENSORS, build_std_features
from reliabilityml.inference import predict_endpoint_rul


TOLERANCE = 1e-10
ENGINE_IDS = (1, 20, 100)


def payload_for(history):
    return {
        "engine_id": int(history["engine_id"].iloc[0]),
        "history": [
            {
                "cycle": int(row["cycle"]),
                "setting_1": float(row["setting_1"]),
                "setting_2": float(row["setting_2"]),
                "sensors": {sensor: float(row[sensor]) for sensor in SENSORS},
            }
            for row in history.to_dict("records")
        ],
    }


@pytest.fixture
def parity_assets():
    model_dir = os.environ.get("RELIABILITYML_PARITY_MODEL_DIR")
    raw_dir = os.environ.get("RELIABILITYML_PARITY_RAW_DIR")
    if not model_dir or not raw_dir:
        pytest.skip(
            "Set RELIABILITYML_PARITY_MODEL_DIR and RELIABILITYML_PARITY_RAW_DIR "
            "to enable trusted RF48 artifact parity"
        )
    model_dir, raw_dir = Path(model_dir).resolve(), Path(raw_dir).resolve()

    def verify_assets():
        evaluation_runner.validate_export(model_dir)
        for filename, expected in EXPECTED_FILES.items():
            assert evaluation_runner.sha256(raw_dir / filename) == expected["sha256"], filename

    verify_assets()
    history = load_history(raw_dir / "test_FD001.txt").rename(
        columns={"unit_id": "engine_id"}
    )
    try:
        yield model_dir, history
    finally:
        # No export, data, or evidence files may change during prediction.
        verify_assets()


def test_trusted_rf48_batch_direct_and_real_api_parity(
    parity_assets, monkeypatch, private_service
):
    model_dir, history = parity_assets
    monkeypatch.setenv("RELIABILITYML_MODEL_URI", str(model_dir))
    monkeypatch.setenv("RELIABILITYML_MAX_HISTORY_SIZE", "512")
    model_runtime.get_model.cache_clear()
    fit_guards = []
    direct_calls, serving_calls = [], []

    def capture_predictions(model, calls):
        evaluation_runner.validate_model_schema(model, build_std_features(history.head(1)).columns)
        # Bound only runtime scheduling, never learned parameters or artifacts.
        monkeypatch.setattr(model, "n_jobs", 4)
        fit = Mock(side_effect=AssertionError("Parity must never train a model"))
        monkeypatch.setattr(model, "fit", fit)
        fit_guards.append(fit)
        original_predict = model.predict

        def predict(features):
            predictions = np.asarray(original_predict(features), dtype=float)
            calls.append((features.copy(deep=True), predictions.copy()))
            return predictions

        monkeypatch.setattr(model, "predict", predict)

    feature_max = raw_max = rounding_max = 0.0
    count = 0
    try:
        with threadpool_limits(limits=4), TestClient(api.app) as client:
            client.headers["X-API-Key"] = private_service
            direct_model = evaluation_runner.load_trusted_model(model_dir)
            capture_predictions(direct_model, direct_calls)
            # Exercise the actual configured local-directory runtime and cache.
            serving_model = model_runtime.get_model()
            assert model_runtime.get_model() is serving_model
            assert serving_model is not direct_model
            capture_predictions(serving_model, serving_calls)
            ready = client.get("/ready")
            assert ready.status_code == 200, ready.text
            assert not serving_calls

            engines = [
                history.loc[history["engine_id"] == engine].reset_index(drop=True)
                for engine in ENGINE_IDS
            ]
            assert all(len(engine) >= 31 for engine in engines)
            complete = pd.concat(engines, ignore_index=True)
            complete_features = build_std_features(complete)
            for length in (1, 2, 5, 31, "last"):
                prefixes = [
                    engine if length == "last" else engine.head(length)
                    for engine in engines
                ]
                concatenated = pd.concat(prefixes, ignore_index=True)
                features = build_std_features(concatenated)
                endpoint_positions = np.cumsum([len(prefix) for prefix in prefixes]) - 1
                endpoints = features.iloc[endpoint_positions].reset_index(drop=True)
                assert endpoints.shape == (len(ENGINE_IDS), 48)
                assert endpoints.columns.tolist() == list(direct_model.feature_names_in_)
                # Later observations cannot affect an earlier endpoint.
                complete_positions = [
                    complete.index[
                        (complete["engine_id"] == int(prefix["engine_id"].iloc[0]))
                        & (complete["cycle"] == int(prefix["cycle"].iloc[-1]))
                    ].item()
                    for prefix in prefixes
                ]
                causal = complete_features.iloc[complete_positions].reset_index(drop=True)
                causal_diff = float(np.max(np.abs(causal.to_numpy() - endpoints.to_numpy())))
                feature_max = max(feature_max, causal_diff)
                assert causal_diff <= TOLERANCE
                batch_raw = np.asarray(direct_model.predict(endpoints), dtype=float)
                assert batch_raw.shape == (len(ENGINE_IDS),)
                assert np.isfinite(batch_raw).all()

                for index, prefix in enumerate(prefixes):
                    direct_before, serving_before = len(direct_calls), len(serving_calls)
                    direct_raw = predict_endpoint_rul(prefix, direct_model)
                    assert len(direct_calls) == direct_before + 1
                    response = client.post("/predict", json=payload_for(prefix))
                    assert response.status_code == 200, response.text
                    assert len(serving_calls) == serving_before + 1
                    direct_features, direct_predictions = direct_calls[-1]
                    serving_features, serving_predictions = serving_calls[-1]
                    expected = endpoints.iloc[[index]].reset_index(drop=True)
                    for captured in (direct_features, serving_features):
                        assert captured.columns.tolist() == expected.columns.tolist()
                        assert captured.shape == (1, 48)
                        diff = float(np.max(np.abs(captured.to_numpy() - expected.to_numpy())))
                        feature_max = max(feature_max, diff)
                        assert diff <= TOLERANCE
                    assert direct_predictions.shape == serving_predictions.shape == (1,)
                    serving_raw = float(serving_predictions[0])
                    assert direct_raw == float(direct_predictions[0])
                    raw_diff = max(
                        abs(float(batch_raw[index]) - direct_raw),
                        abs(float(batch_raw[index]) - serving_raw),
                        abs(direct_raw - serving_raw),
                    )
                    raw_max = max(raw_max, raw_diff)
                    assert raw_diff <= TOLERANCE
                    assert response.json() == {
                        "engine_id": int(prefix["engine_id"].iloc[0]),
                        "observed_cycle": len(prefix),
                        "predicted_rul_cycles": round(serving_raw, 2),
                    }
                    rounded = response.json()["predicted_rul_cycles"]
                    rounding_diff = max(
                        abs(rounded - serving_raw),
                        abs(rounded - direct_raw),
                        abs(rounded - float(batch_raw[index])),
                    )
                    rounding_max = max(rounding_max, rounding_diff)
                    assert rounding_diff <= 0.005 + TOLERANCE
                    count += 1
            assert count == 15
            for fit in fit_guards:
                fit.assert_not_called()
    finally:
        model_runtime.get_model.cache_clear()
    print(
        f"RF48 parity count={count} max_feature_abs_diff={feature_max:.17g} "
        f"max_raw_abs_diff={raw_max:.17g} "
        f"max_response_rounding_abs_diff={rounding_max:.17g}"
    )


def test_negative_raw_predictions_preserved_except_official_evaluation(
    monkeypatch, private_service
):
    negative_raw = -1.234567
    history = pd.DataFrame([
        {**{name: float(cycle) for name in BASE_FEATURES}, "engine_id": 1, "cycle": cycle}
        for cycle in (1, 2)
    ])
    columns = build_std_features(history).columns

    class NegativeModel:
        feature_names_in_ = np.asarray(columns)
        n_features_in_ = 48

        def predict(self, features):
            assert features.columns.tolist() == list(self.feature_names_in_)
            return np.full(len(features), negative_raw)

        def fit(self, *args, **kwargs):
            raise AssertionError("Clipping comparison must never train")

    model = NegativeModel()
    monkeypatch.setattr(api, "get_model", lambda: model)
    monkeypatch.setenv("RELIABILITYML_MAX_HISTORY_SIZE", "512")
    direct_raw = predict_endpoint_rul(history, model)
    assert direct_raw == negative_raw
    with TestClient(api.app) as client:
        client.headers["X-API-Key"] = private_service
        response = client.post("/predict", json=payload_for(history))
    assert response.status_code == 200, response.text
    assert response.json() == {
        "engine_id": 1,
        "observed_cycle": 2,
        "predicted_rul_cycles": round(negative_raw, 2),
    }
    rounded = response.json()["predicted_rul_cycles"]
    assert rounded < 0
    assert abs(rounded - direct_raw) <= 0.005 + TOLERANCE
    features = pd.concat([build_std_features(history).tail(1)] * 100, ignore_index=True)
    keys = pd.DataFrame({"engine_id": range(1, 101), "cycle": [2] * 100})
    labels = pd.Series(np.ones(100), index=range(1, 101))
    metrics, clipped = evaluation_runner.score_official(model, features, keys, lambda: labels)
    np.testing.assert_array_equal(clipped, np.zeros(100))
    assert metrics["count"] == 100
    assert metrics["mae"] == metrics["rmse"] == 1.0
    assert predict_endpoint_rul(history, model) == negative_raw
    print(
        "Negative clipping parity count=1 max_raw_abs_diff=0 "
        f"max_response_rounding_abs_diff={abs(rounded - direct_raw):.17g} "
        "official_clipped_count=100"
    )
