import pytest


@pytest.fixture
def private_service(monkeypatch, tmp_path):
    key = "test-api-key_0123456789-ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    monkeypatch.setenv("RELIABILITYML_API_KEY", key)
    monkeypatch.setenv("RELIABILITYML_V2_DB", str(tmp_path / "events.sqlite3"))
    return key
