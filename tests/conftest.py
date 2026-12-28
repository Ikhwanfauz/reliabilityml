import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "local_evidence: requires original, untracked historical evidence; no synthetic replacement"
    )
    config.addinivalue_line(
        "markers", "isolated_runtime: requires the separately provisioned local reliabilityml-tf environment"
    )


@pytest.fixture
def private_service(monkeypatch, tmp_path):
    key = "test-api-key_0123456789-ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    monkeypatch.setenv("RELIABILITYML_API_KEY", key)
    monkeypatch.setenv("RELIABILITYML_V2_DB", str(tmp_path / "events.sqlite3"))
    return key
