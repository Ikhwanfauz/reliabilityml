from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from reliabilityml import api, config


@pytest.mark.parametrize("path,content_type", [
    ("/dashboard", "text/html"),
    ("/dashboard/app.js", "application/javascript"),
    ("/dashboard/style.css", "text/css"),
])
def test_anonymous_shell_is_inert_and_cannot_expose_secrets(private_service, monkeypatch, path, content_type):
    monkeypatch.setenv("RELIABILITYML_FD001_TEST_PATH", "private-location-not-in-shell")
    monkeypatch.setattr(api, "get_model", lambda: pytest.fail("Anonymous assets must not load a model"))
    monkeypatch.setattr(api, "record_prediction", lambda *args, **kwargs: pytest.fail("Assets cannot write events"))
    response = TestClient(api.app).get(path)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(content_type)
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
    assert "script-src 'self'" in response.headers["content-security-policy"]
    assert private_service not in response.text
    assert "private-location-not-in-shell" not in response.text
    assert "Set-Cookie" not in response.headers
    assert not config.get_v2_db_path().exists()


@pytest.mark.parametrize("path", [
    "/", "/dashboard/", "/dashboard/engines", "/dashboard/events",
    "/dashboard/engines/1", "/dashboard/index.html", "/dashboard/../api.py",
    "/dashboard/app.js/anything", "/docs", "/openapi.json",
])
def test_only_exact_shell_paths_are_anonymous(private_service, path):
    response = TestClient(api.app).get(path, follow_redirects=False)
    assert response.status_code == 401
    assert not config.get_v2_db_path().exists()


@pytest.mark.parametrize("method", ["head", "post", "put", "delete"])
def test_public_shell_exception_is_get_only(private_service, method):
    assert getattr(TestClient(api.app), method)("/dashboard").status_code == 401


def test_shell_and_packaging_have_no_external_dependencies():
    shell = (api.STATIC / "index.html").read_text()
    assert 'type="password"' in shell
    assert 'autocomplete="off"' in shell
    assert 'id="workspace" hidden' in shell
    assert 'id="predict-button" type="button" disabled' in shell
    assert "<script defer src=\"/dashboard/app.js\">" in shell
    assert "http://" not in shell and "https://" not in shell
    assert "<table>" in shell and "<svg" in shell
    root = Path(__file__).resolve().parents[1]
    assert '"static/*.html"' in (root / "pyproject.toml").read_text()
