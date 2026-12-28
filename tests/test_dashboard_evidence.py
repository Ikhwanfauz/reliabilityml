import hashlib
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from reliabilityml import api, config, dashboard_evidence as module


@pytest.fixture
def client(private_service, monkeypatch):
    # Exercise the actual middleware without changing the parent's router integration.
    original_routes = list(api.app.router.routes)
    if not any(getattr(route, "path", None) == "/dashboard/evidence"
               for route in original_routes):
        api.app.include_router(module.router)
    monkeypatch.setattr(api, "get_model", Mock(side_effect=AssertionError("No model load")))
    monkeypatch.setattr(api, "initialize_storage", Mock(side_effect=AssertionError("No DB open")))
    monkeypatch.setattr(api, "record_prediction", Mock(side_effect=AssertionError("No write")))
    try:
        yield TestClient(api.app, headers={"X-API-Key": private_service})
    finally:
        api.app.router.routes[:] = original_routes
    assert not config.get_v2_db_path().exists()


def _snapshots():
    return {source_id: (module.ROOT / "evidence" / source_id).read_bytes()
            for source_id in module._ALLOWLIST}


def _install_sources(monkeypatch, snapshots):
    def read(source_id):
        payload = snapshots[source_id]
        return json.loads(payload), {"id": source_id,
                                    "sha256": hashlib.sha256(payload).hexdigest()}
    monkeypatch.setattr(module, "_read_source", read)


def _change(snapshots, source_id, change, rehash=True):
    data = json.loads(snapshots[source_id])
    change(data)
    snapshots[source_id] = json.dumps(data).encode()
    links = {
        f"{module._A}/evaluation.json": "evaluation_text_sha256",
        f"{module._B}/full-summary.json": "full_summary_sha256",
        f"{module._C}/summary.json": "summary_sha256",
    }
    if rehash and source_id in links:
        verifier_id = source_id.rsplit("/", 1)[0] + "/verification.json"
        verifier = json.loads(snapshots[verifier_id])
        verifier[links[source_id]] = hashlib.sha256(snapshots[source_id]).hexdigest()
        snapshots[verifier_id] = json.dumps(verifier).encode()


@pytest.mark.local_evidence
def test_existing_evidence_scopes_counts_and_redaction(client):
    response = client.get("/dashboard/evidence")
    assert response.status_code == 200
    result = response.json()
    official, tree, sequence, fd003 = result["contexts"]
    assert all(context["status"] == "available" for context in result["contexts"])
    assert [len(context["items"]) for context in result["contexts"]] == [1, 4, 3, 9]
    assert official["items"][0]["count"] == 100
    assert official["items"][0]["designation"] == "approved_serving_version_2"
    assert {item["model"] for item in tree["items"]} == {
        "rf48-l8", "rf48-d10", "rf48-mf07", "xgb48"}
    assert tree["stored_rf48_reference"]["model"] == "rf48-reference"
    assert all(item["count"] == 80 for item in tree["items"] + sequence["items"])
    assert {item["model"] for item in sequence["items"]} == {"lstm32", "gru32", "rf48-matched"}
    assert {(item["model"], item["fold"], item["count"]) for item in fd003["items"]} == {
        (model, fold, 34 if fold == 1 else 33)
        for model in ("lstm32", "gru32", "rf-matched") for fold in (1, 2, 3)}
    assert "pooled" not in fd003
    rows = [item for context in result["contexts"] for item in context["items"]]
    rows.append(tree["stored_rf48_reference"])
    assert len(rows) + len(result["sensitivity"]["items"]) <= 30
    for item in rows:
        payload = (module.ROOT / "evidence" / item["source"]["id"]).read_bytes()
        assert item["source"]["sha256"] == hashlib.sha256(payload).hexdigest()
        assert set(item) == {"model", "count", "mae", "rmse", "mean_signed_error",
                             "designation", "source"} | ({"fold"} if "fold" in item else set())
    for context in result["contexts"]:
        assert context["units"] == "operating cycles"
        assert context["clipping"] == "zero_clipped"
    for private in (str(module.ROOT), "resources", "gpu_adapters", "runtime",
                    "reserved_seconds", "budget", "run_id", "threadpools"):
        assert private not in response.text
    assert result["uncertainty"] == {"status": "NOT CALIBRATED", "intervals": []}
    assert result["serving"]["version"] == "2"


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-Role": "admin"}])
def test_authentication_precedes_source_reads(client, monkeypatch, headers):
    reader = Mock(side_effect=AssertionError("Must not read"))
    monkeypatch.setattr(module, "_read_source", reader)
    response = TestClient(api.app).get("/dashboard/evidence", headers=headers)
    assert response.status_code == 401
    reader.assert_not_called()


@pytest.mark.local_evidence
def test_query_paths_ignored_and_exact_allowlist_only(client, monkeypatch):
    original = module._read_source
    reader = Mock(wraps=original)
    monkeypatch.setattr(module, "_read_source", reader)
    response = client.get("/dashboard/evidence", params={
        "filepath": "C:/private/secret.json", "path": "/data/arbitrary", "dataset": "other"})
    assert response.status_code == 200
    assert {call.args[0] for call in reader.call_args_list} == module._ALLOWLIST
    assert len(reader.call_args_list) == 15
    assert not any("summary" in call.args[0] and "fd003" in call.args[0]
                   for call in reader.call_args_list)
    with pytest.raises(ValueError):
        original("/data/arbitrary")


@pytest.mark.parametrize("mutation", [
    lambda data: data.update(status="FAIL"),
    lambda data: data.update(phase="pilot"),
    lambda data: data.update(assessment="independent_validation"),
    lambda data: data.update(case="unexpected-model"),
    lambda data: data.update(fold=True),
    lambda data: data["zero_clipped"].update(count=100),
    lambda data: data["zero_clipped"].update(count=True),
    lambda data: data["zero_clipped"].update(mae=-1),
    lambda data: data["zero_clipped"].update(rmse=float("inf")),
    lambda data: data["zero_clipped"].update(mean_signed_error=float("nan")),
    lambda data: data["zero_clipped"].update(mae=True),
])
@pytest.mark.local_evidence
def test_invalid_fd003_is_unavailable_without_cross_pooling(client, monkeypatch, mutation):
    snapshots = _snapshots()
    _change(snapshots, f"{module._D}/lstm32-f1.json", mutation)
    _install_sources(monkeypatch, snapshots)
    contexts = client.get("/dashboard/evidence").json()["contexts"]
    assert [context["status"] for context in contexts] == ["available"] * 3 + ["unavailable"]
    assert contexts[3]["items"] == []
    assert contexts[3]["reason"] == "Evidence missing or invalid"


@pytest.mark.parametrize("target,mutation,rehash,index", [
    (f"{module._A}/verification.json", lambda d: d.update(status="FAIL"), True, 0),
    (f"{module._B}/verification.json", lambda d: d.update(status="FAIL"), True, 1),
    (f"{module._C}/verification.json", lambda d: d.update(status="FAIL"), True, 2),
    (f"{module._A}/evaluation.json", lambda d: d["metrics"].update(count=99), True, 0),
    (f"{module._B}/full-summary.json", lambda d: d["models"].pop("xgb48"), True, 1),
    (f"{module._C}/summary.json", lambda d: d.update(phase="pilot"), True, 2),
    (f"{module._C}/summary.json", lambda d: d.update(extra="changed"), False, 2),
])
@pytest.mark.local_evidence
def test_invalid_context_isolated(client, monkeypatch, target, mutation, rehash, index):
    snapshots = _snapshots()
    _change(snapshots, target, mutation, rehash)
    _install_sources(monkeypatch, snapshots)
    contexts = client.get("/dashboard/evidence").json()["contexts"]
    assert contexts[index]["status"] == "unavailable"
    assert contexts[index]["items"] == []
    assert all(context["status"] == "available" for n, context in enumerate(contexts) if n != index)


def test_source_failure_is_generic_and_partial(client, monkeypatch):
    original = module._read_source
    def read(source_id):
        if source_id == f"{module._A}/evaluation.json":
            raise OSError("C:/private/secret hardware budget")
        return original(source_id)
    monkeypatch.setattr(module, "_read_source", read)
    response = client.get("/dashboard/evidence")
    assert response.json()["contexts"][0]["status"] == "unavailable"
    assert response.json()["contexts"][1]["status"] == "available"
    assert "private" not in response.text
    assert "hardware" not in response.text


@pytest.mark.parametrize("payload", [
    b'{"mae":NaN}', b'{"mae":Infinity}', b'{"mae":1e999}',
    b'{"a":1,"a":2}', b'[]', b'not-json', b'\xff', b' ' * (2 * 1024 * 1024 + 1),
], ids=lambda payload: f"n={len(payload)}")
def test_reader_rejects_invalid_or_oversized_json(monkeypatch, payload):
    stream = BytesIO(payload)
    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: stream)
    with pytest.raises((ValueError, UnicodeError)):
        module._read_source(f"{module._A}/evaluation.json")
    assert stream.closed


def test_reader_is_bounded_and_hashes_same_bytes(monkeypatch):
    payload = b'{"status":"PASS"}'
    class Stream(BytesIO):
        def read(self, size=-1):
            assert size == 2 * 1024 * 1024 + 1
            return super().read(size)
    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: Stream(payload))
    data, source = module._read_source(f"{module._A}/evaluation.json")
    assert data == {"status": "PASS"}
    assert source["sha256"] == hashlib.sha256(payload).hexdigest()


def test_reader_refuses_resolved_escape(monkeypatch):
    monkeypatch.setattr(Path, "resolve", lambda *args, **kwargs: module.ROOT / "outside.json")
    opener = Mock(side_effect=AssertionError("Must not open"))
    monkeypatch.setattr(Path, "open", opener)
    with pytest.raises(ValueError):
        module._read_source(f"{module._A}/evaluation.json")
    opener.assert_not_called()


def test_sensitivity_is_explicitly_historical_not_artifact(client):
    sensitivity = client.get("/dashboard/evidence").json()["sensitivity"]
    assert sensitivity["status"] == "historical_report_only"
    assert sensitivity["artifact_available"] is False
    assert sensitivity["source"] == {
        "kind": "project_conversation", "id": "prior M02-E handoff",
        "date": "2026-12-22", "evidence_file": False}
    assert sensitivity["endpoint_count_reported"] == 100
    assert sensitivity["seed"] == 42
    assert sensitivity["repeats"] == 1
    assert sensitivity["repeat_variability"] == "not estimable"
    assert sensitivity["score_units"] == "operating cycles"
    assert sensitivity["method"] == "mean absolute change in predictions after grouped permutation"
    assert sensitivity["items"] == [{"sensor": f"sensor_{sensor}", "score": score} for sensor, score in (
        (11, 11.705515), (14, 7.275364), (9, 6.996897), (4, 6.605721),
        (15, 4.286960), (12, 3.741205), (7, 3.299387), (13, 2.738603),
        (8, 2.470702), (3, 2.461712))]
    assert "not independently verified now" in sensitivity["caveat"]
    assert "not per-engine" in sensitivity["caveat"]
