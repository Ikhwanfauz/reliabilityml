"""Targeted tests for M07 local reproducible release configuration.

Verifies docker-compose.yml structure and V2 import-path resolution without
building or running containers. No secrets, credentials, or model binaries
are referenced.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "docker-compose.yml"
ENV_EXAMPLE = ROOT / ".env.example"
DOCKERFILE = ROOT / "Dockerfile"
SRC_V2 = ROOT / "src"


def test_docker_compose_file_exists():
    assert COMPOSE.is_file()
    assert ENV_EXAMPLE.is_file()


def test_docker_compose_uses_v2_dockerfile():
    text = COMPOSE.read_text(encoding="utf-8")
    assert "dockerfile: Dockerfile" in text
    assert "context: ." in text


def test_docker_compose_pythonpath_points_to_src():
    text = COMPOSE.read_text(encoding="utf-8")
    assert "PYTHONPATH=/app/src" in text


def test_docker_compose_model_mounted_readonly():
    text = COMPOSE.read_text(encoding="utf-8")
    assert "/app/model:ro" in text
    assert "${RELIABILITYML_MODEL_HOST_DIR}" in text


def test_docker_compose_persistent_sqlite_volume():
    text = COMPOSE.read_text(encoding="utf-8")
    assert "/var/lib/reliabilityml-v2" in text
    assert "reliabilityml-v2-data" in text


def test_docker_compose_loopback_bind_only():
    text = COMPOSE.read_text(encoding="utf-8")
    assert '127.0.0.1:8000:8000' in text


def test_docker_compose_no_baked_api_key():
    text = COMPOSE.read_text(encoding="utf-8")
    assert '${RELIABILITYML_API_KEY}' in text
    assert 'RELIABILITYML_API_KEY=actual-key' not in text


def test_docker_compose_model_uri_configured():
    text = COMPOSE.read_text(encoding="utf-8")
    assert 'RELIABILITYML_MODEL_URI=/app/model' in text


def test_docker_compose_db_uri_configured():
    text = COMPOSE.read_text(encoding="utf-8")
    assert 'RELIABILITYML_V2_DB=/var/lib/reliabilityml-v2/events.sqlite3' in text


def test_env_example_has_no_real_secret():
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    assert "replace-with" in text
    assert "RELIABILITYML_API_KEY=replace-with" in text
    assert "RELIABILITYML_V2_DB_HOST_DIR=replace-with" in text
    assert "RELIABILITYML_MODEL_HOST_DIR=replace-with" in text


def test_dockerfile_has_private_bind_and_v2_src():
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert '"--host", "127.0.0.1"' in text
    assert "ENV PYTHONPATH=/app/src" in text
    assert "USER 10001:10001" in text


def test_v2_import_path_resolves_with_pythonpath():
    """A clean Python process with PYTHONPATH=v2/src imports V2, not sibling V1."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_V2)
    result = subprocess.run(
        [sys.executable, "-c", "import reliabilityml; print(reliabilityml.__file__)"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    resolved = result.stdout.strip()
    assert str(SRC_V2) in resolved, f"Resolved to {resolved}, expected under {SRC_V2}"


def test_v2_import_path_resolves_to_v2_not_v1():
    """The resolved path is under this workspace's src, not the sibling V1 repo."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_V2)
    result = subprocess.run(
        [sys.executable, "-c", "import reliabilityml; print(reliabilityml.__file__)"],
        capture_output=True,
        text=True,
        env=env,
    )
    resolved = result.stdout.strip()
    v1_src = Path("C:\\Users\\ikhwa\\ReliabilityML\\src")
    assert str(v1_src) not in resolved, f"Resolved to V1 path: {resolved}"
    assert "reliabilityml\\__init__.py" in resolved or "reliabilityml/__init__.py" in resolved


def test_v2_src_contains_monitoring_contract():
    """Confirm V2 src has M05+ modules that V1 lacks."""
    assert (SRC_V2 / "reliabilityml" / "monitoring_contract.py").is_file()
    assert (SRC_V2 / "reliabilityml" / "dashboard_evidence.py").is_file()
