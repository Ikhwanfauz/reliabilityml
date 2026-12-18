"""Run the pinned champion on descriptive official endpoints, without fitting."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

from reliabilityml.evaluation_runner import ROOT, text_hash, validate_export
from reliabilityml.evaluation_supervisor import bounded_environment, supervise


EVIDENCE = ROOT / "evidence/m02-a-batch2"


def run(raw_dir, model_dir, output_dir=EVIDENCE):
    output = Path(output_dir).resolve()
    if output != EVIDENCE or not output.is_relative_to(ROOT):
        raise ValueError("Outputs are restricted to evidence/m02-a-batch2")
    raw, model = Path(raw_dir).resolve(), Path(model_dir).resolve()
    if not raw.is_dir() or not model.is_dir():
        raise ValueError("Expected local read-only input directories")
    if any(path == output or path.is_relative_to(output) or output.is_relative_to(path) for path in (raw, model)):
        raise ValueError("Inputs and evidence must be separate")
    trust = validate_export(model)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "evaluation.json"
    # Avoid stale success evidence or overwriting an earlier reviewed run.
    if destination.exists() or destination.is_symlink():
        raise ValueError("Evidence already exists; choose a reviewed new evidence version")
    sources = [ROOT / "scripts/evaluate_frozen_fd001.py", ROOT / "src/reliabilityml/evaluation_runner.py", ROOT / "src/reliabilityml/evaluation_worker.py", ROOT / "src/reliabilityml/evaluation_supervisor.py"]
    provenance = {path.relative_to(ROOT).as_posix(): text_hash(path) for path in sources}
    with tempfile.TemporaryDirectory(prefix="scratch-", dir=output) as directory:
        scratch = Path(directory)
        snapshot = scratch / "model"
        snapshot.mkdir()
        for name in trust["files"]:
            shutil.copyfile(model / name, snapshot / name)
        validate_export(snapshot)
        command = [sys.executable, "-B", "-m", "reliabilityml.evaluation_worker", "--raw-dir", str(raw), "--model-dir", str(snapshot), "--result", str(scratch / "worker.json")]
        resources = supervise(command, cwd=scratch, environment=bounded_environment(ROOT, scratch), timeout=600, threads=4)
        worker_result = scratch / "worker.json"
        if resources["timed_out"]:
            result = {"status": "FAIL", "error_category": "timeout"}
        elif not worker_result.is_file():
            result = {"status": "FAIL", "error_category": "worker_failed"}
        else:
            result = json.loads(worker_result.read_text(encoding="utf-8"))
            if resources["exit_code"] != 0:
                result["status"] = "FAIL"
        result.update(resources=resources, runner_source_sha256=provenance,
                      runner_baseline="9bc51996268a95e0813316b28ccb4ef984148a32")
        validate_export(model)
    # All children and disposable model/cache copies are gone before publishing.
    if resources["active_processes_after_cleanup"] != 0 or resources["peak_job_commit_bytes"] <= 0:
        raise RuntimeError("Unverified cleanup; evidence not published")
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "evidence": "evidence/m02-a-batch2/evaluation.json", "metrics": result.get("metrics"), "resources": resources}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.raw_dir, args.model_dir)
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
