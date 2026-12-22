"""Run the isolated M03 rehearsal inside the existing Windows resource supervisor."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

from reliabilityml.evaluation_supervisor import bounded_environment, supervise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--execute-authorized", action="store_true")
    args = parser.parse_args()
    if not args.execute_authorized:
        parser.error("Separate CEO rehearsal authorization required")
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="reliabilityml-m03-supervisor-") as scratch:
        scratch = Path(scratch)
        result_path = scratch / "result.json"
        code = (
            "import json,sys; from pathlib import Path; "
            "from reliabilityml.lifecycle_rehearsal import rehearse; "
            "result=rehearse(Path(sys.argv[1]),Path(sys.argv[2]),execute_authorized=True); "
            "Path(sys.argv[3]).write_text(json.dumps(result),encoding='utf-8')"
        )
        resources = supervise(
            [sys.executable, "-B", "-c", code, str(args.model_dir.resolve()),
             str(args.raw_dir.resolve()), str(result_path)],
            cwd=root, environment=bounded_environment(root, scratch, threads=4),
            timeout=120, threads=4,
        )
        if resources["timed_out"] or resources["exit_code"] != 0 or not result_path.is_file():
            raise RuntimeError(f"Isolated rehearsal failed: {resources}")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        result["resources"] = resources
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
