from contextlib import closing
import os
from pathlib import Path
import sqlite3
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from reliabilityml import api, config, model_runtime
from reliabilityml.evaluation_foundation import EXPECTED_FILES
from reliabilityml.evaluation_runner import sha256, validate_export
from reliabilityml.inference import predict_endpoint_rul


@pytest.mark.skipif(
    not (os.environ.get("RELIABILITYML_PARITY_MODEL_DIR") and os.environ.get("RELIABILITYML_PARITY_RAW_DIR")),
    reason="Opt-in original FD001 assets are not configured",
)
def test_real_private_dashboard_replay_records_only_explicit_predictions(private_service, monkeypatch):
    model_dir = Path(os.environ["RELIABILITYML_PARITY_MODEL_DIR"])
    raw_dir = Path(os.environ["RELIABILITYML_PARITY_RAW_DIR"])
    root = Path(__file__).resolve().parents[1]
    trust = validate_export(model_dir)
    registry = model_dir.resolve().parents[1] / "mlflow.db"
    watched = [model_dir / name for name in trust["files"]]
    watched += [raw_dir / name for name in EXPECTED_FILES]
    watched += [registry, *[Path(str(registry) + suffix) for suffix in ("-wal", "-shm")]]

    def fingerprints():
        paths = watched + sorted((root / "evidence").rglob("*"))
        return {str(path): sha256(path) if path.is_file() else None for path in paths}

    before = fingerprints()
    assert registry.is_file()
    for name, metadata in EXPECTED_FILES.items():
        assert before[str(raw_dir / name)] == metadata["sha256"]
    monkeypatch.setenv("RELIABILITYML_FD001_TEST_PATH", str(raw_dir / "test_FD001.txt"))
    monkeypatch.setenv("RELIABILITYML_MODEL_URI", str(model_dir))
    model_runtime.get_model.cache_clear()
    try:
        model = model_runtime.get_model()
        model.n_jobs = 1
        spy = Mock(wraps=model.predict)
        monkeypatch.setattr(model, "predict", spy)
        with TestClient(api.app) as client:
            assert client.get("/dashboard").status_code == 200
            for route in ("/dashboard/engines", "/dashboard/engines/1", "/dashboard/events"):
                assert client.get(route).status_code == 401
            assert not config.get_v2_db_path().exists()
            client.headers["X-API-Key"] = private_service
            catalog = client.get("/dashboard/engines").json()
            assert len(catalog["items"]) == 100
            assert catalog["source"]["partition"] == "official_test"
            assert catalog["source"]["sha256"] == EXPECTED_FILES["test_FD001.txt"]["sha256"]
            observed = client.get("/dashboard/engines/1", params={"through_cycle": 31})
            assert observed.status_code == 200
            data = observed.json()
            assert len(data["history"]) == data["observed_cycle"] == 31
            assert "rul" not in str(data["history"]).lower()
            assert client.get("/dashboard/events").status_code == 503
            assert not config.get_v2_db_path().exists()
            spy.assert_not_called()
            rows = [{"engine_id": data["engine_id"], "cycle": row["cycle"],
                     "setting_1": row["setting_1"], "setting_2": row["setting_2"], **row["sensors"]}
                    for row in data["history"]]
            expected = round(predict_endpoint_rul(pd.DataFrame(rows), model), 2)
            spy.reset_mock()
            response = client.post("/predict", json={"engine_id": data["engine_id"], "history": data["history"]})
            assert response.status_code == 200
            assert response.json()["predicted_rul_cycles"] == expected
            assert spy.call_count == 1
            first = client.get("/dashboard/events").json()
            second = client.get("/dashboard/events").json()
            assert first == second
            assert len(first["items"]) == 1
            assert first["items"][0]["predicted_rul_cycles"] == expected
            assert spy.call_count == 1
            with closing(sqlite3.connect(config.get_v2_db_path())) as connection:
                assert connection.execute("SELECT count(*) FROM prediction_events").fetchone()[0] == 1
            client.headers.pop("X-API-Key")
            assert client.get("/dashboard/events").status_code == 401
            assert "no-store" in response.headers["cache-control"]
            print(f"Dashboard real replay: engines=100 prefix_cycles=31 explicit_posts=1 events=1 RUL_cycles={expected}")
    finally:
        model_runtime.get_model.cache_clear()
        assert fingerprints() == before, "Original data/model/registry/evidence changed"
