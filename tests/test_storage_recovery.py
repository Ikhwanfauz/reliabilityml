from contextlib import closing
import hashlib
import sqlite3
import threading
import time

import pytest

from reliabilityml import monitoring, storage_recovery as recovery


def record(path, engine=7):
    monitoring.record_prediction(
        path, engine_id=engine, observed_cycle=31, predicted_rul_cycles=17.5,
        model_uri="models:/ReliabilityML-FD001-RUL/2", endpoint_inputs={"sensor_2": 642.3},
    )


def rows(path):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert connection.execute("PRAGMA application_id").fetchone()[0] == monitoring._APPLICATION_ID
        assert connection.execute("PRAGMA user_version").fetchone()[0] == monitoring._SCHEMA_VERSION
        return connection.execute("SELECT * FROM prediction_events ORDER BY id").fetchall()


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.delenv("RELIABILITYML_V2_DB", raising=False)
    source, backup, restored = [tmp_path / name for name in ("source.db", "snapshot.db", "restored.db")]
    record(source)
    record(source, engine=8)
    return source, backup, restored


def test_online_roundtrip_preserves_committed_rows_and_allows_new_writes(paths):
    source, backup, restored = paths
    original = source.read_bytes()
    receipt = recovery.backup_database(source, backup)
    assert source.read_bytes() == original
    assert receipt["record_count"] == 2
    assert receipt["schema_version"] == monitoring._SCHEMA_VERSION
    assert receipt["application_id"] == monitoring._APPLICATION_ID
    assert receipt["sha256"] == hashlib.sha256(backup.read_bytes()).hexdigest()
    assert rows(source) == rows(backup)
    record(source, engine=9)
    before_restore = source.read_bytes()
    result = recovery.restore_database(backup, restored, expected_sha256=receipt["sha256"])
    assert result["record_count"] == 2
    assert rows(restored) == rows(backup)
    assert source.read_bytes() == before_restore
    record(restored, engine=10)
    assert len(rows(restored)) == 3
    assert len(rows(backup)) == 2


@pytest.mark.parametrize("kind", ["corrupt", "empty", "unowned", "newer", "wrong-owner", "changed-schema"])
def test_invalid_source_rejected_without_output_or_source_mutation(paths, kind):
    source, backup, _ = paths
    if kind == "corrupt":
        source.write_bytes(b"not a SQLite backup")
    elif kind == "empty":
        source.write_bytes(b"")
    else:
        with closing(sqlite3.connect(source)) as connection:
            sql = {
                "unowned": "PRAGMA application_id=0",
                "newer": "PRAGMA user_version=99",
                "wrong-owner": "PRAGMA application_id=123",
                "changed-schema": "ALTER TABLE prediction_events ADD COLUMN unexpected TEXT",
            }[kind]
            connection.execute(sql)
            connection.commit()
    before = source.read_bytes()
    with pytest.raises((ValueError, sqlite3.Error)):
        recovery.backup_database(source, backup)
    assert not backup.exists()
    assert source.read_bytes() == before
    with pytest.raises((ValueError, sqlite3.Error)):
        recovery.restore_database(source, backup, expected_sha256=hashlib.sha256(before).hexdigest())
    assert not backup.exists()


def test_missing_source_never_created(paths):
    _, backup, restored = paths
    with pytest.raises(ValueError):
        recovery.backup_database(backup, restored)
    assert not backup.exists() and not restored.exists()


@pytest.mark.parametrize("digest", [None, "", "bad", "a" * 64])
def test_restore_requires_matching_recorded_digest(paths, digest):
    source, backup, _ = paths
    with pytest.raises(ValueError):
        recovery.restore_database(source, backup, expected_sha256=digest)
    assert not backup.exists()


@pytest.mark.parametrize("suffix", ["", "-journal", "-wal", "-shm"])
def test_existing_destination_and_sidecars_never_overwritten(paths, suffix):
    source, backup, _ = paths
    existing = backup.with_name(backup.name + suffix)
    existing.write_bytes(b"must survive")
    with pytest.raises(FileExistsError):
        recovery.backup_database(source, backup)
    assert existing.read_bytes() == b"must survive"
    if suffix:
        assert not backup.exists()


def test_active_destination_refused_even_if_not_created(paths, monkeypatch):
    source, backup, _ = paths
    monkeypatch.setenv("RELIABILITYML_V2_DB", str(backup))
    with pytest.raises(ValueError, match="Active V2"):
        recovery.backup_database(source, backup)
    assert not backup.exists()
    with pytest.raises(ValueError):
        recovery.backup_database(source, source)


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), 121])
def test_invalid_deadline_rejected(paths, timeout):
    source, backup, _ = paths
    with pytest.raises(ValueError):
        recovery.backup_database(source, backup, timeout=timeout)
    assert not backup.exists()


def test_locked_source_fails_with_bounded_wait_and_no_output(paths):
    source, backup, _ = paths
    with closing(sqlite3.connect(source, isolation_level=None)) as writer:
        writer.execute("BEGIN EXCLUSIVE")
        try:
            start = time.monotonic()
            with pytest.raises((sqlite3.Error, TimeoutError)):
                recovery.backup_database(source, backup, timeout=0.2)
            assert time.monotonic() - start < 1.5
            assert not backup.exists()
        finally:
            writer.rollback()


def test_unwritable_destination_fails_without_removing_preexisting_files(paths, monkeypatch):
    source, backup, _ = paths
    original = source.read_bytes()
    def denied(*args, **kwargs):
        raise PermissionError("simulated host ACL denial")
    monkeypatch.setattr(recovery.os, "open", denied)
    with pytest.raises(PermissionError):
        recovery.backup_database(source, backup)
    assert not backup.exists() and source.read_bytes() == original


@pytest.mark.parametrize("failure", ["connect", "count", "deadline"])
def test_failed_copy_cleans_only_its_new_destination(paths, monkeypatch, failure):
    source, backup, _ = paths
    before = source.read_bytes()
    if failure == "connect":
        original_connect = sqlite3.connect
        def connect(path, *args, **kwargs):
            if path == backup:
                raise PermissionError("destination connection denied")
            return original_connect(path, *args, **kwargs)
        monkeypatch.setattr(recovery.sqlite3, "connect", connect)
    else:
        validate = recovery._validate_snapshot
        calls = []
        def changed(connection):
            count = validate(connection)
            calls.append(count)
            if len(calls) == 2:
                if failure == "deadline":
                    raise TimeoutError("injected operation deadline")
                return count + 1
            return count
        monkeypatch.setattr(recovery, "_validate_snapshot", changed)
    with pytest.raises((ValueError, PermissionError, TimeoutError)):
        recovery.backup_database(source, backup)
    assert not backup.exists()
    assert not any(backup.with_name(backup.name + suffix).exists() for suffix in ("-journal", "-wal", "-shm"))
    assert source.read_bytes() == before


def test_source_is_opened_readonly(paths, monkeypatch):
    source, backup, _ = paths
    original_connect = sqlite3.connect
    calls = []
    def connect(path, *args, **kwargs):
        calls.append((path, kwargs))
        return original_connect(path, *args, **kwargs)
    monkeypatch.setattr(recovery.sqlite3, "connect", connect)
    recovery.backup_database(source, backup)
    assert calls[0][0] == source.as_uri() + "?mode=ro"
    assert calls[0][1]["uri"] is True


def test_locked_existing_destination_is_never_opened_or_overwritten(paths):
    source, backup, _ = paths
    record(backup, engine=99)
    before = backup.read_bytes()
    with closing(sqlite3.connect(backup, isolation_level=None)) as connection:
        connection.execute("BEGIN EXCLUSIVE")
        try:
            with pytest.raises(FileExistsError):
                recovery.backup_database(source, backup)
        finally:
            connection.rollback()
    assert backup.read_bytes() == before


def test_online_snapshot_is_consistent_during_another_writer(paths, monkeypatch):
    source, backup, _ = paths
    validate = recovery._validate_snapshot
    inserted = threading.Event()
    errors = []
    calls = []

    def write():
        try:
            with closing(sqlite3.connect(source, timeout=2.0)) as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    "INSERT INTO prediction_events SELECT NULL, recorded_at_utc, 99, "
                    "observed_cycle, predicted_rul_cycles, model_uri, endpoint_inputs_json, provenance_json "
                    "FROM prediction_events LIMIT 1"
                )
                inserted.set()
                connection.commit()
        except Exception as error:
            errors.append(error)
            inserted.set()

    writer = threading.Thread(target=write)

    def snapshot(connection):
        count = validate(connection)
        calls.append(count)
        if len(calls) == 1:
            writer.start()
            assert inserted.wait(1.0)
            assert not errors
        return count

    monkeypatch.setattr(recovery, "_validate_snapshot", snapshot)
    try:
        result = recovery.backup_database(source, backup)
    finally:
        if writer.ident is not None:
            writer.join(4)
    assert not writer.is_alive()
    assert not errors
    assert result["record_count"] == 2
    assert len(rows(backup)) == 2
    assert len(rows(source)) == 3
