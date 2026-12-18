"""Internal worker entry point. Use the supervised CLI, not this directly."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if args.result.resolve().parent != Path.cwd().resolve():
        raise SystemExit("Worker result must be inside its disposable working directory")
    try:
        from reliabilityml.evaluation_runner import evaluate
        result = evaluate(args.raw_dir, args.model_dir)
    except Exception as error:
        args.result.write_text(json.dumps({"status": "FAIL", "error_category": "verification_or_prediction_failed", "error_type": type(error).__name__}) + "\n", encoding="utf-8")
        raise SystemExit(1)
    args.result.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
