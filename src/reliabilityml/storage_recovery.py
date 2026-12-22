"""Operator-only V2 SQLite snapshots; never overwrite a destination."""

import argparse
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import time

from reliabilityml import config, monitoring


def _sha256(path, check):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            check()
            digest.update(block)
    return digest.hexdigest()


def _validate_snapshot(connection):
    """Reuse the schema contract without ever initializing unknown storage."""
    if (connection.execute("PRAGMA application_id").fetchone()[0] != monitoring._APPLICATION_ID
            or connection.execute("PRAGMA user_version").fetchone()[0] not in (1, monitoring._SCHEMA_VERSION)):
        raise ValueError("Backup ownership or schema version mismatch")
    if connection.execute("PRAGMA journal_mode").fetchone()[0].lower() != "delete":
        raise ValueError("Backup requires the V2 DELETE journal contract")
    monitoring._verify_or_initialize(connection)
    if connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise ValueError("Backup integrity check failed")
    return connection.execute("SELECT count(*) FROM prediction_events").fetchone()[0]


def _transfer(source, destination, *, expected_sha256=None, timeout=5.0):
    start = time.monotonic()
    if not math.isfinite(timeout) or not 0 < timeout <= 120:
        raise ValueError("Timeout must be finite, positive and at most 120 seconds")
    deadline = start + timeout

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError("SQLite recovery operation deadline exceeded")

    source = config.validate_v2_db_path(source)
    destination = config.validate_v2_db_path(destination)
    if source == destination or not source.is_file():
        raise ValueError("Existing source and distinct new destination required")
    active = os.environ.get("RELIABILITYML_V2_DB")
    if active and destination == Path(active).resolve():
        raise ValueError("Active V2 database cannot be a recovery destination")
    if destination.exists() or any(Path(str(destination) + s).exists() for s in ("-journal", "-wal", "-shm")):
        raise FileExistsError("Recovery destination or sidecar already exists")
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
            raise ValueError("Recorded backup SHA-256 is required")
        if _sha256(source, check) != expected_sha256:
            raise ValueError("Backup SHA-256 mismatch")

    owned_file = None
    try:
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True,
                                     timeout=min(timeout, 1.0), isolation_level=None)) as origin:
            origin.execute("PRAGMA query_only = ON")
            origin.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            origin.execute("BEGIN")
            count = _validate_snapshot(origin)
            check()
            fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                stat = os.fstat(fd)
                owned_file = (stat.st_dev, stat.st_ino)
            finally:
                os.close(fd)
            with closing(sqlite3.connect(destination, timeout=min(timeout, 1.0), isolation_level=None)) as target:
                target.execute("PRAGMA synchronous = FULL")
                target.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
                origin.backup(target, pages=64, progress=lambda *_: check(), sleep=0.05)
                restored_count = _validate_snapshot(target)
                restored_version = target.execute("PRAGMA user_version").fetchone()[0]
                if restored_count != count:
                    raise ValueError("Snapshot record count mismatch")
            origin.rollback()
        check()
        if expected_sha256 is not None and _sha256(source, check) != expected_sha256:
            raise ValueError("Backup changed during restore")
        checksum = _sha256(destination, check)
        return {
            "record_count": restored_count, "application_id": monitoring._APPLICATION_ID,
            "schema_version": restored_version, "sha256": checksum,
            "wall_seconds": time.monotonic() - start,
        }
    except BaseException:
        if owned_file is not None and destination.exists():
            stat = destination.stat()
            if (stat.st_dev, stat.st_ino) == owned_file:
                destination.unlink()
                for suffix in ("-journal", "-wal", "-shm"):
                    Path(str(destination) + suffix).unlink(missing_ok=True)
        raise


def backup_database(source, destination, *, timeout=5.0):
    """Create a validated online snapshot from a read-only source connection."""
    return _transfer(source, destination, timeout=timeout)


def restore_database(source, destination, *, expected_sha256, timeout=5.0):
    """Restore a recorded snapshot into a new file; never activate it automatically."""
    if expected_sha256 is None:
        raise ValueError("Recorded backup SHA-256 is required")
    return _transfer(source, destination, expected_sha256=expected_sha256, timeout=timeout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("backup", "restore"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args()
    if args.operation == "restore":
        if args.expected_sha256 is None:
            parser.error("Restore requires the recorded --expected-sha256")
        result = restore_database(args.source, args.destination, expected_sha256=args.expected_sha256, timeout=args.timeout)
    else:
        result = backup_database(args.source, args.destination, timeout=args.timeout)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
