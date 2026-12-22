from unittest.mock import Mock, call

import pytest
from fastapi.testclient import TestClient

from reliabilityml import api, model_runtime


@pytest.fixture(autouse=True)
def isolated_runtime(monkeypatch):
    model_runtime.get_model.cache_clear()
    monkeypatch.delenv("RELIABILITYML_MODEL_URI", raising=False)
    tracking = Mock()
    loader = Mock()
    monkeypatch.setattr(model_runtime.mlflow, "set_tracking_uri", tracking)
    monkeypatch.setattr(model_runtime, "load_trusted_model", loader)
    monkeypatch.setattr(model_runtime, "local_export", lambda uri: uri)
    yield tracking, loader
    model_runtime.get_model.cache_clear()


def test_health_does_not_load_model_and_api_shares_runtime(isolated_runtime):
    tracking, loader = isolated_runtime
    assert api.get_model is model_runtime.get_model
    assert api.get_model.cache_info().currsize == 0
    response = TestClient(api.app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    tracking.assert_not_called()
    loader.assert_not_called()


@pytest.mark.parametrize("uri", [None, ""])
def test_missing_model_uri_fails_without_mlflow_calls(
    monkeypatch, isolated_runtime, uri
):
    tracking, loader = isolated_runtime
    if uri is not None:
        monkeypatch.setenv("RELIABILITYML_MODEL_URI", uri)
    with pytest.raises(RuntimeError, match="^RELIABILITYML_MODEL_URI is not set$"):
        api.get_model()
    tracking.assert_not_called()
    loader.assert_not_called()
    assert api.get_model.cache_info().currsize == 0

    monkeypatch.setenv("RELIABILITYML_MODEL_URI", "local-model")
    assert api.get_model() is loader.return_value


def test_loading_and_cache_preserve_first_model_until_cleared(
    monkeypatch, isolated_runtime
):
    tracking, loader = isolated_runtime
    calls = Mock()
    calls.attach_mock(tracking, "tracking")
    calls.attach_mock(loader, "loader")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "file:///ignored-as-in-v1")
    monkeypatch.setenv("RELIABILITYML_MODEL_URI", "first-model")
    first = api.get_model()
    assert first is loader.return_value
    assert calls.mock_calls == [
        call.tracking("sqlite:///mlflow.db"),
        call.loader("first-model"),
    ]

    monkeypatch.setenv("RELIABILITYML_MODEL_URI", "second-model")
    assert api.get_model() is first
    tracking.assert_called_once()
    loader.assert_called_once()

    api.get_model.cache_clear()
    loader.return_value = object()
    assert api.get_model() is loader.return_value
    assert api.get_model() is not first
    loader.assert_called_with("second-model")
    assert loader.call_count == 2


def test_failed_load_is_not_cached(monkeypatch, isolated_runtime):
    tracking, loader = isolated_runtime
    monkeypatch.setenv("RELIABILITYML_MODEL_URI", "local-model")
    loader.side_effect = [OSError("unavailable"), object()]
    with pytest.raises(OSError, match="unavailable"):
        api.get_model()
    assert api.get_model.cache_info().currsize == 0
    assert api.get_model() is api.get_model()
    assert loader.call_count == 2
    assert tracking.call_count == 2
