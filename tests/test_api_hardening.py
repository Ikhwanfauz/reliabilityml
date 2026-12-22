import logging
from unittest.mock import Mock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from reliabilityml import api, config, model_runtime
from test_api import FakeModel, make_payload


client = TestClient(api.app)
SECRET = "secret-token-C:/private/model"


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch, private_service):
    monkeypatch.setitem(client.headers, "X-API-Key", private_service)
    monkeypatch.delenv("RELIABILITYML_MONITORING_DB", raising=False)
    monkeypatch.delenv("RELIABILITYML_MODEL_URI", raising=False)
    monkeypatch.delenv("RELIABILITYML_MAX_HISTORY_SIZE", raising=False)
    model_runtime.get_model.cache_clear()
    yield
    model_runtime.get_model.cache_clear()


@pytest.mark.parametrize("route", ["/ready", "/predict", "/missing"])
@pytest.mark.parametrize("credential", [None, "invalid", "x" * 32])
def test_private_requests_require_valid_credentials(monkeypatch, route, credential):
    loader = Mock()
    monkeypatch.setattr(api, "get_model", loader)
    if credential is None:
        monkeypatch.delitem(client.headers, "X-API-Key")
    else:
        monkeypatch.setitem(client.headers, "X-API-Key", credential)
    response = client.post(route, json=make_payload()) if route == "/predict" else client.get(route)
    assert response.status_code == 401
    loader.assert_not_called()


@pytest.mark.parametrize("value", [None, "", "x" * 31, "x" * 257, "invalid/key" * 4])
def test_invalid_api_key_configuration_returns_503(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("RELIABILITYML_API_KEY", raising=False)
    else:
        monkeypatch.setenv("RELIABILITYML_API_KEY", value)
    assert client.get("/ready").status_code == 503


def test_health_is_public_without_private_configuration(monkeypatch):
    monkeypatch.delenv("RELIABILITYML_API_KEY", raising=False)
    monkeypatch.delenv("RELIABILITYML_V2_DB", raising=False)
    monkeypatch.delitem(client.headers, "X-API-Key")
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("route", ["/docs", "/redoc", "/openapi.json"])
def test_documentation_routes_are_disabled(route):
    assert client.get(route).status_code == 404


@pytest.mark.parametrize("cycles", [(2, 1), (1, 1), (1, 3), (2,), (0,), (-1,), (1.5,), (True,)])
def test_invalid_cycles_rejected_before_loading(monkeypatch, cycles):
    loader = Mock()
    monkeypatch.setattr(api, "get_model", loader)
    response = client.post("/predict", json=make_payload(cycles))
    assert response.status_code == 422
    loader.assert_not_called()


@pytest.mark.parametrize("history", [[], None, {}, "malformed", [None], [{}]])
def test_malformed_history_rejected(monkeypatch, history):
    loader = Mock()
    monkeypatch.setattr(api, "get_model", loader)
    payload = make_payload()
    payload["history"] = history
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    loader.assert_not_called()


@pytest.mark.parametrize("kind", ["missing", "extra", "null", "list", "nonnumeric"])
def test_malformed_sensors_rejected_without_echo(monkeypatch, kind):
    loader = Mock()
    monkeypatch.setattr(api, "get_model", loader)
    payload = make_payload()
    sensors = payload["history"][0]["sensors"]
    if kind == "missing":
        sensors.pop("sensor_2")
    elif kind == "extra":
        sensors[SECRET] = 1.0
    elif kind == "nonnumeric":
        sensors["sensor_2"] = SECRET
    else:
        payload["history"][0]["sensors"] = None if kind == "null" else [SECRET]
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert SECRET not in response.text
    loader.assert_not_called()


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
@pytest.mark.parametrize("field", ["setting_1", "setting_2", "sensor_2"])
def test_nonfinite_input_rejected(monkeypatch, value, field):
    loader = Mock()
    monkeypatch.setattr(api, "get_model", loader)
    payload = make_payload()
    observation = payload["history"][0]
    target = observation["sensors"] if field == "sensor_2" else observation
    target[field] = value
    assert client.post("/predict", json=payload).status_code == 422
    loader.assert_not_called()


def test_malformed_json_and_identifiers_do_not_echo_input():
    response = client.post("/predict", content='{"' + SECRET, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert SECRET not in response.text
    for value in (True, 0, -1, 1.5, SECRET):
        payload = make_payload()
        payload["engine_id"] = value
        response = client.post("/predict", json=payload)
        assert response.status_code == 422
        assert SECRET not in response.text


def test_undecodable_body_returns_422_with_request_id(caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    response = client.post(
        "/predict", content=b"\xff", headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid request"}
    assert response.headers["X-Request-ID"] in caplog.text
    assert "category=invalid_input" in caplog.text


def test_default_limit_boundary_and_oversized_request(monkeypatch):
    loader = Mock(return_value=FakeModel())
    monkeypatch.setattr(api, "get_model", loader)
    assert config.get_max_history_size() == 512
    assert client.post("/predict", json=make_payload(range(1, 513))).status_code == 200
    loader.reset_mock()
    assert client.post("/predict", json=make_payload(range(1, 514))).status_code == 422
    loader.assert_not_called()


def test_history_limit_override_is_dynamic(monkeypatch):
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())
    monkeypatch.setenv("RELIABILITYML_MAX_HISTORY_SIZE", "1")
    assert client.post("/predict", json=make_payload()).status_code == 422
    assert client.post("/predict", json=make_payload((1,))).status_code == 200
    monkeypatch.setenv("RELIABILITYML_MAX_HISTORY_SIZE", "2")
    assert client.post("/predict", json=make_payload()).status_code == 200


@pytest.mark.parametrize("value", ["0", "-1", "", "invalid", "1.5"])
def test_invalid_history_configuration_returns_safe_503(monkeypatch, value):
    monkeypatch.setenv("RELIABILITYML_MAX_HISTORY_SIZE", value)
    response = client.post("/predict", json=make_payload())
    assert response.status_code == 503
    assert response.json() == {"detail": "Service configuration unavailable"}


@pytest.mark.parametrize("route", ["/ready", "/predict"])
@pytest.mark.parametrize("failure", [RuntimeError(SECRET), OSError(SECRET), ValueError(SECRET)])
def test_model_failure_returns_safe_503(monkeypatch, caplog, route, failure):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    monkeypatch.setattr(api, "get_model", Mock(side_effect=failure))
    response = client.get(route) if route == "/ready" else client.post(route, json=make_payload())
    assert response.status_code == 503
    assert response.json() == {"detail": "Model unavailable"}
    assert SECRET not in response.text + caplog.text
    assert "category=model_unavailable" in caplog.text
    assert response.headers["X-Request-ID"] in caplog.text


def test_missing_model_uri_is_503_and_liveness_stays_available(monkeypatch):
    loader = Mock()
    monkeypatch.setattr(model_runtime, "load_trusted_model", loader)
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").status_code == 503
    assert client.post("/predict", json=make_payload()).status_code == 503
    loader.assert_not_called()


def test_readiness_retry_and_cache_shared_with_predict(monkeypatch):
    monkeypatch.setenv("RELIABILITYML_MODEL_URI", "isolated-model")
    tracking = Mock()
    loader = Mock(side_effect=[OSError(SECRET), FakeModel()])
    monkeypatch.setattr(model_runtime.mlflow, "set_tracking_uri", tracking)
    monkeypatch.setattr(model_runtime, "load_trusted_model", loader)
    assert client.get("/health").status_code == 200
    loader.assert_not_called()
    assert client.get("/ready").status_code == 503
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}
    assert client.get("/ready").status_code == 200
    response = client.post("/predict", json=make_payload())
    assert response.json() == {"engine_id": 7, "observed_cycle": 2, "predicted_rul_cycles": 17.5}
    assert loader.call_count == 2
    assert tracking.call_count == 2


def test_readiness_rejects_invalid_loaded_model(monkeypatch):
    monkeypatch.setattr(api, "get_model", lambda: object())
    assert client.get("/ready").status_code == 503


@pytest.mark.parametrize("failure", [ValueError(SECRET), RuntimeError(SECRET), IndexError(SECRET)])
def test_inference_failure_returns_safe_500(monkeypatch, caplog, failure):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())
    monkeypatch.setattr(api, "predict_endpoint_rul", Mock(side_effect=failure))
    response = client.post("/predict", json=make_payload())
    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction failed"}
    assert SECRET not in response.text + caplog.text
    assert "status=500 category=inference_failed" in caplog.text


@pytest.mark.parametrize("prediction", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_model_output_is_safe_500(monkeypatch, prediction):
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())
    monkeypatch.setattr(api, "predict_endpoint_rul", lambda *args: prediction)
    assert client.post("/predict", json=make_payload()).status_code == 500


def test_unexpected_orchestration_failure_is_safe_500(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())
    monkeypatch.setattr(config, "get_v2_db_path", Mock(side_effect=RuntimeError(SECRET)))
    response = client.post("/predict", json=make_payload())
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert SECRET not in response.text + caplog.text
    assert "category=internal_error" in caplog.text


def test_request_ids_are_generated_unique_and_logged(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())
    monkeypatch.setenv("RELIABILITYML_MODEL_URI", SECRET)
    payload = make_payload()
    payload["history"][0]["sensors"]["sensor_2"] = 123456.789
    responses = [
        client.post("/predict", json=payload, headers={"X-Request-ID": SECRET}),
        client.post("/predict", json={"history": SECRET}),
        client.get("/health"),
        client.get("/missing"),
    ]
    identifiers = [response.headers["X-Request-ID"] for response in responses]
    assert len(set(identifiers)) == len(responses)
    for identifier, response in zip(identifiers, responses):
        assert UUID(identifier).version == 4
        assert f"request_id={identifier} status={response.status_code}" in caplog.text
    assert "category=invalid_input" in caplog.text
    assert SECRET not in caplog.text
    assert "123456.789" not in caplog.text


def test_persistence_failure_logs_no_credentials_or_traceback(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())
    monkeypatch.setattr(api, "record_prediction", Mock(side_effect=OSError(SECRET)))
    response = client.post("/predict", json=make_payload())
    assert response.status_code == 503
    assert response.json() == {"detail": "Prediction persistence unavailable"}
    assert "category=persistence_unavailable" in caplog.text
    assert SECRET not in response.text + caplog.text
    assert all(record.exc_info is None for record in caplog.records)
