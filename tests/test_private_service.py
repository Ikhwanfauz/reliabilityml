import os
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from reliabilityml import api, config
from test_api import FakeModel, make_payload


@pytest.mark.parametrize("headers", [
    {}, {"X-API-Key": ""}, {"X-API-Key": "short"},
    {"X-API-Key": " " + "a" * 32}, {"X-API-Key": "a" * 32 + ","},
    {"X-API-Key": "wrong-but-valid-format-credential-000000"},
    {"Authorization": "Bearer private-test-key-not-used-in-production-00000000"},
    {"X-Role": "admin", "X-Owner": "7", "X-User": "operator"},
    [("X-API-Key", "a" * 32), ("X-API-Key", "a" * 32)],
])
def test_unauthorized_requests_never_parse_load_or_write(private_service, monkeypatch, headers):
    loader, record = Mock(), Mock()
    monkeypatch.setattr(api, "get_model", loader)
    monkeypatch.setattr(api, "record_prediction", record)
    path = config.get_v2_db_path()
    with TestClient(api.app) as client:
        for route in ("/predict", "/ready", "/storage", "/docs", "/openapi.json"):
            response = client.post(route, content=b"not-json", headers=headers)
            assert response.status_code == 401
            assert response.json() == {"detail": "Unauthorized"}
    loader.assert_not_called()
    record.assert_not_called()
    assert not path.exists()


def test_duplicate_correct_keys_are_not_accepted(private_service):
    response = TestClient(api.app).post("/predict", json=make_payload(), headers=[
        ("X-API-Key", private_service), ("X-API-Key", private_service),
    ])
    assert response.status_code == 401
    assert not config.get_v2_db_path().exists()


@pytest.mark.parametrize("missing", ["RELIABILITYML_API_KEY", "RELIABILITYML_V2_DB"])
def test_missing_configuration_fails_closed(private_service, monkeypatch, missing):
    monkeypatch.delenv(missing)
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok"}
    assert client.post("/predict", json=make_payload(), headers={"X-API-Key": private_service}).status_code == 503
    with pytest.raises(ValueError):
        with TestClient(api.app):
            pass


def test_health_is_liveness_only_and_docs_are_disabled(private_service, monkeypatch):
    loader = Mock()
    monkeypatch.setattr(api, "get_model", loader)
    client = TestClient(api.app)
    assert client.get("/health").status_code == 200
    assert client.head("/health").status_code == 401
    for route in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(route).status_code == 401
        assert client.get(route, headers={"X-API-Key": private_service}).status_code == 404
    loader.assert_not_called()
    assert not config.get_v2_db_path().exists()


def test_revoked_key_cannot_use_an_existing_client(private_service, monkeypatch):
    client = TestClient(api.app, headers={"X-API-Key": private_service})
    new_key = "new-private-key-for-test-rotation-00000000"
    monkeypatch.setenv("RELIABILITYML_API_KEY", new_key)
    assert client.post("/predict", json=make_payload()).status_code == 401
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())
    assert client.post("/predict", json=make_payload(), headers={"X-API-Key": new_key}).status_code == 200


def test_constant_time_comparison_is_used(private_service, monkeypatch):
    compare = Mock(wraps=api.secrets.compare_digest)
    monkeypatch.setattr(api.secrets, "compare_digest", compare)
    client = TestClient(api.app)
    assert client.get("/not-a-route", headers={"X-API-Key": private_service}).status_code == 404
    compare.assert_called_once_with(private_service, private_service)


def test_storage_failure_never_returns_prediction_or_sensitive_details(private_service, monkeypatch, caplog):
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())
    secret = "private-database-location-and-key-should-not-leak"
    monkeypatch.setattr(api, "record_prediction", Mock(side_effect=OSError(secret)))
    response = TestClient(api.app).post("/predict", json=make_payload(), headers={"X-API-Key": private_service})
    assert response.status_code == 503
    assert response.json() == {"detail": "Prediction persistence unavailable"}
    assert secret not in response.text + caplog.text
    assert private_service not in response.text + caplog.text


@pytest.mark.parametrize("route", ["/predict", "/ready"])
def test_unowned_schema_fails_without_modifying_database(private_service, monkeypatch, route):
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())
    path = config.get_v2_db_path()
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE historical (value TEXT)")
        connection.commit()
    before = path.read_bytes()
    client = TestClient(api.app, headers={"X-API-Key": private_service})
    response = client.post(route, json=make_payload()) if route == "/predict" else client.get(route)
    assert response.status_code == 503
    assert response.json() == {"detail": "Prediction persistence unavailable"}
    assert path.read_bytes() == before


@pytest.mark.parametrize("key", ["", "short", "x" * 257, "x" * 32 + " ", "\u00e9" * 32])
def test_invalid_key_configuration_rejected(monkeypatch, key):
    monkeypatch.setenv("RELIABILITYML_API_KEY", key)
    with pytest.raises(ValueError):
        config.get_api_key()


def test_v2_path_refuses_project_historical_and_missing_locations(tmp_path):
    root = Path(config.__file__).resolve().parents[2]
    for path in (
        Path("relative.sqlite3"), root / "events.sqlite3", root / "evidence" / "events.sqlite3",
        root.parent / "ReliabilityML" / "events.sqlite3", tmp_path / "mlflow.db",
        tmp_path / "monitoring.db", tmp_path / "absent" / "events.sqlite3", tmp_path,
    ):
        with pytest.raises(ValueError):
            config.validate_v2_db_path(path)
    assert config.validate_v2_db_path(tmp_path / "events.sqlite3") == tmp_path / "events.sqlite3"


def test_model_export_path_is_not_available_for_storage(tmp_path, monkeypatch):
    model = tmp_path / "approved-export"
    model.mkdir()
    for uri in (str(model), model.as_uri()):
        monkeypatch.setenv("RELIABILITYML_MODEL_URI", uri)
        with pytest.raises(ValueError, match="Model export"):
            config.validate_v2_db_path(model / "events.sqlite3")


def test_container_defaults_keep_private_bind_and_trust_configuration():
    root = Path(__file__).resolve().parents[1]
    for filename in ("Dockerfile", "Dockerfile.deploy"):
        text = (root / filename).read_text()
        assert '"--host", "127.0.0.1"' in text
        assert "USER 10001:10001" in text
        assert "ENV PYTHONPATH=/app/src" in text
        assert "COPY configs/evaluation/fd001-champion-export.json" in text


def test_hardlinked_database_refused(tmp_path):
    original = tmp_path / "original.sqlite3"
    original.write_bytes(b"original")
    linked = tmp_path / "linked.sqlite3"
    os.link(original, linked)
    with pytest.raises(ValueError):
        config.validate_v2_db_path(linked)
    assert original.read_bytes() == b"original"


def test_symlinked_database_refused(tmp_path):
    original = tmp_path / "original.sqlite3"
    original.write_bytes(b"original")
    linked = tmp_path / "linked.sqlite3"
    try:
        linked.symlink_to(original)
    except OSError:
        pytest.skip("Host does not allow unprivileged symlinks")
    with pytest.raises(ValueError):
        config.validate_v2_db_path(linked)
