import pytest
from fastapi.testclient import TestClient

from reliabilityml import api
from reliabilityml.features import SENSORS


client = TestClient(api.app)


@pytest.fixture(autouse=True)
def configured_private_service(private_service, monkeypatch):
    monkeypatch.setitem(client.headers, "X-API-Key", private_service)


class FakeModel:
    def predict(self, features):
        return [17.5]


def make_payload(cycles=(1, 2)):
    return {
        "engine_id": 7,
        "history": [
            {
                "cycle": cycle,
                "setting_1": 0.0,
                "setting_2": 0.0,
                "sensors": {sensor: float(cycle) for sensor in SENSORS},
            }
            for cycle in cycles
        ],
    }


def test_predict_returns_engine_endpoint_and_rul(monkeypatch):
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())

    response = client.post("/predict", json=make_payload())

    assert response.status_code == 200
    assert response.json() == {
        "engine_id": 7,
        "observed_cycle": 2,
        "predicted_rul_cycles": 17.5,
    }


def test_predict_rejects_missing_sensor():
    payload = make_payload()
    del payload["history"][0]["sensors"]["sensor_2"]

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_rejects_missing_cycle(monkeypatch):
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())

    response = client.post("/predict", json=make_payload(cycles=(1, 3)))

    assert response.status_code == 422
    assert "consecutive" in response.json()["detail"]

def test_predict_rejects_nonfinite_sensor_and_setting():
    bad_sensor = make_payload()
    bad_sensor["history"][0]["sensors"]["sensor_2"] = "Infinity"
    response = client.post("/predict", json=bad_sensor)
    assert response.status_code == 422
    assert "finite" in response.json()["detail"]

    bad_setting = make_payload()
    bad_setting["history"][0]["setting_1"] = "NaN"
    response = client.post("/predict", json=bad_setting)
    assert response.status_code == 422
    assert "finite" in response.json()["detail"]

def test_predict_records_latest_endpoint(
    monkeypatch, tmp_path
):
    import json
    import sqlite3

    db_path = tmp_path / "events.db"
    monkeypatch.setenv("RELIABILITYML_V2_DB", str(db_path))
    legacy_db_path = tmp_path / "legacy.db"
    monkeypatch.setenv("RELIABILITYML_MONITORING_DB", str(legacy_db_path))
    monkeypatch.setenv(
        "RELIABILITYML_MODEL_URI", "models:/ReliabilityML-FD001-RUL/2"
    )
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())

    payload = make_payload()
    payload["history"][0]["sensors"]["sensor_2"] = 999.0
    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    with sqlite3.connect(db_path) as connection:
        row = connection.execute(
            "SELECT model_uri, endpoint_inputs_json FROM prediction_events"
        ).fetchone()

    assert row[0] == "models:/ReliabilityML-FD001-RUL/2"
    assert json.loads(row[1])["sensor_2"] == 2.0
    assert not legacy_db_path.exists()


def test_persistence_write_failure_blocks_prediction(
    monkeypatch, tmp_path
):
    from unittest.mock import Mock

    monkeypatch.setattr(api, "record_prediction", Mock(side_effect=OSError("storage unavailable")))
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())

    response = client.post("/predict", json=make_payload())

    assert response.status_code == 503
    assert response.json() == {"detail": "Prediction persistence unavailable"}


@pytest.mark.parametrize("value", [None, "", "relative/events.sqlite3"])
def test_missing_or_invalid_database_configuration_returns_503(
    monkeypatch, tmp_path, value
):
    from unittest.mock import Mock

    record = Mock()
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())
    monkeypatch.setattr(api, "record_prediction", record)
    monkeypatch.setenv("RELIABILITYML_MONITORING_DB", str(tmp_path / "legacy.db"))
    if value is None:
        monkeypatch.delenv("RELIABILITYML_V2_DB", raising=False)
    else:
        monkeypatch.setenv("RELIABILITYML_V2_DB", value)
    response = client.post("/predict", json=make_payload())
    assert response.status_code == 503
    assert response.json() == {"detail": "Service configuration unavailable"}
    record.assert_not_called()


def test_monitoring_model_uri_fallback_preserves_empty_value(monkeypatch):
    from unittest.mock import Mock

    record = Mock()
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())
    monkeypatch.setattr(api, "record_prediction", record)
    monkeypatch.delenv("RELIABILITYML_MODEL_URI", raising=False)
    assert client.post("/predict", json=make_payload()).status_code == 200
    assert record.call_args.kwargs["model_uri"] == "unset"
    monkeypatch.setenv("RELIABILITYML_MODEL_URI", "")
    assert client.post("/predict", json=make_payload()).status_code == 200
    assert record.call_args.kwargs["model_uri"] == ""
