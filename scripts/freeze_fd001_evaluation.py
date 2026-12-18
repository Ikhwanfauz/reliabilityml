"""Verify local FD001 and freeze metadata only; never train or load models."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

from reliabilityml.evaluation_foundation import (
    V1_COMMIT,
    freeze_splits_and_endpoints,
    verify_fd001,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "configs/evaluation/fd001-v1"
PROVENANCE_FILES = (
    "src/reliabilityml/baseline.py", "src/reliabilityml/data.py",
    "src/reliabilityml/evaluation.py", "src/reliabilityml/features.py",
    "src/reliabilityml/windows.py", "src/reliabilityml/model.py",
    "src/reliabilityml/tf_model.py", "src/reliabilityml/evaluation_foundation.py",
    "src/reliabilityml/evaluation_metrics.py", "scripts/freeze_fd001_evaluation.py",
)


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def build_artifacts(raw_dir):
    dataset, train, test = verify_fd001(raw_dir)
    splits, endpoints = freeze_splits_and_endpoints(train, test)
    provenance = {
        "v1_logic_commit": V1_COMMIT,
        "v2_implementation_baseline": "242e1630b0c92af035100b845a29cc7c3abf3a97",
        "generator": "scripts/freeze_fd001_evaluation.py",
        "source_hash_encoding": "SHA-256 of UTF-8 source text with LF newlines",
        "source_sha256": {
            name: hashlib.sha256((ROOT / name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            for name in PROVENANCE_FILES
        },
        "runtime": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "pandas", "scikit-learn")},
        },
        "raw_data": "Supplied read-only directory; no absolute path or raw data stored",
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
    parser.add_argument("--raw-dir", type=Path, required=True, help="Approved local FD001 directory (read only)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true", help="Reproduce and compare without writing")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT) or output == ROOT or ".git" in output.relative_to(ROOT).parts:
        parser.error("Output must be a subdirectory inside the V2 workspace, outside .git")
    raw_dir = args.raw_dir.resolve()
    if output == raw_dir or output.is_relative_to(raw_dir) or raw_dir.is_relative_to(output):
        parser.error("Raw input and metadata output directories must be separate")
    payloads = build_artifacts(raw_dir)
    if args.check:
        for name, payload in payloads.items():
            if not (output / name).is_file() or (output / name).read_text(encoding="ascii").encode("ascii") != payload:
                raise SystemExit(f"Reproduction mismatch: {name}")
    else:
        output.mkdir(parents=True, exist_ok=True)
        for name, payload in payloads.items():
            target = output / name
            if target.is_symlink():
                raise SystemExit("Artifact targets must not be symlinks")
            target.write_bytes(payload)
    print(f"{'Verified' if args.check else 'Wrote'} {len(payloads)} metadata artifacts; no models trained or loaded.")


if __name__ == "__main__":
    main()
