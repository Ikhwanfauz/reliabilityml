"""Verify local FD003 source read-only and freeze metadata; never fit models."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

from importlib.metadata import version

from reliabilityml.fd003_foundation import (
    ARCHIVE_SHA256,
    FROZEN_DIR,
    freeze_splits_and_endpoints,
    verify_fd003,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = FROZEN_DIR
PROVENANCE_FILES = (
    "src/reliabilityml/fd003_foundation.py",
    "scripts/freeze_fd003_evaluation.py",
    "src/reliabilityml/evaluation.py",
    "src/reliabilityml/evaluation_metrics.py",
    "src/reliabilityml/evaluation_supervisor.py",
)


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def build_artifacts(source):
    dataset, train, test = verify_fd003(source)
    splits, endpoints = freeze_splits_and_endpoints(train, test)
    provenance = {
        "protocol": "fd003-evaluation-v1",
        "generator": "scripts/freeze_fd003_evaluation.py",
        "source_archive_sha256": ARCHIVE_SHA256,
        "source_archive_note": "Local CMAPSSData.zip read-only; download chain not authenticated.",
        "source_hash_encoding": "SHA-256 of UTF-8 source text with LF newlines",
        "source_sha256": {
            name: hashlib.sha256((ROOT / name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            for name in PROVENANCE_FILES
        },
        "runtime": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "pandas", "scikit-learn")},
        },
        "raw_data": "Supplied read-only source; no absolute path or raw data stored",
        "nested_checksum_encoding": "SHA-256 of sorted-key compact ASCII JSON, no newline",
    }
    dataset["provenance"] = provenance
    payloads = {
        "dataset.json": json_bytes(dataset),
        "splits.json": json_bytes(splits),
        "endpoints.json": json_bytes(endpoints),
    }
    payloads["checksums.json"] = json_bytes({
        "schema_version": 1,
        "encoding": "SHA-256 of ASCII artifact text with LF newlines, including final LF; CRLF checkout normalization is allowed",
        "files": {name: hashlib.sha256(payload).hexdigest() for name, payload in payloads.items()},
    })
    return payloads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Approved local CMAPSSData.zip or read-only FD003 directory")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true", help="Reproduce and compare without writing")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT) or output == ROOT or ".git" in output.relative_to(ROOT).parts:
        parser.error("Output must be a subdirectory inside the V2 workspace, outside .git")
    source = args.source.resolve()
    if not source.exists():
        parser.error("Source does not exist")
    if output == source or output.is_relative_to(source) or (source.is_file() and source.is_relative_to(output)):
        parser.error("Source and metadata output directories must be separate")
    payloads = build_artifacts(source)
    if args.check:
        for name, payload in payloads.items():
            target = output / name
            if not target.is_file() or target.read_text(encoding="ascii").encode("ascii") != payload:
                raise SystemExit(f"Reproduction mismatch: {name}")
    else:
        output.mkdir(parents=True, exist_ok=True)
        for name, payload in payloads.items():
            target = output / name
            if target.is_symlink():
                raise SystemExit("Artifact targets must not be symlinks")
            target.write_bytes(payload)
    print(f"{'Verified' if args.check else 'Wrote'} {len(payloads)} FD003 metadata artifacts; no models trained or loaded.")


if __name__ == "__main__":
    main()
