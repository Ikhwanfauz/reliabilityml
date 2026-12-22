"""Disposable local activation rehearsal, never a production registry tool."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from reliabilityml import model_runtime
from reliabilityml.evaluation_runner import MODEL_SHA256, validate_export


class IsolatedLifecycle:
    """Single-process rehearsal using two temporary copies of the same RF48.

    Approval is an exact identity assertion, not authentication. The operator
    must separately obtain approval; no new model version is approved here.
    """

    def __init__(self, root, source):
        self.root = Path(root).resolve()
        if not self.root.is_dir() or any(self.root.iterdir()):
            raise ValueError("Empty temporary rehearsal directory required")
        trust = validate_export(source)
        self.identities = {}
        for slot in ("slot-a", "slot-b"):
            shutil.copytree(source, self.root / slot)
            validate_export(self.root / slot)
            self.identities[slot] = {
                "deployment": slot,
                "model_name": trust["model_name"], "model_version": trust["model_version"],
                "model_id": trust["model_id"], "run_id": trust["run_id"],
                "model_sha256": MODEL_SHA256,
            }
        self.state = {"active": None, "previous": None}

    def switch(self, target, *, approval, verify):
        """Activate, refresh the actual serving cache, verify, then record state.

        Failed activation restores and re-verifies the previous identity. If
        recovery fails, clear the configured URI/cache so serving fails closed.
        """
        if target not in self.identities or approval != self.identities[target]:
            raise PermissionError("Explicit approval of the exact target identity required")
        previous = self.state.copy()
        validate_export(self.root / target)

        def activate(slot):
            validate_export(self.root / slot)
            os.environ["RELIABILITYML_MODEL_URI"] = str(self.root / slot)
            model_runtime.get_model.cache_clear()
            model = model_runtime.get_model()
            verify(model)
            return model

        try:
            model = activate(target)
            next_state = {"active": self.identities[target].copy(), "previous": previous["active"]}
            pending = self.root / "registry.pending.json"
            pending.write_text(json.dumps(next_state, sort_keys=True), encoding="utf-8")
            pending.replace(self.root / "registry.json")
            self.state = next_state
            return model
        except Exception:
            try:
                if previous["active"] is None:
                    os.environ.pop("RELIABILITYML_MODEL_URI", None)
                    model_runtime.get_model.cache_clear()
                else:
                    activate(previous["active"]["deployment"])
            except Exception as recovery_error:
                os.environ.pop("RELIABILITYML_MODEL_URI", None)
                model_runtime.get_model.cache_clear()
                raise RuntimeError("Recovery failed; serving disabled in rehearsal process") from recovery_error
            raise


def rehearse(model_dir, raw_dir, *, execute_authorized=False):
    """Run A -> B -> A using trusted RF48 copies and prediction-only checks."""
    if not execute_authorized:
        raise PermissionError("Separate CEO rehearsal authorization required")
    if model_runtime.get_model.cache_info().currsize:
        raise RuntimeError("Run in a fresh isolated process, not an active serving process")
    import time
    import mlflow
    from threadpoolctl import threadpool_limits
    from reliabilityml.data import load_history
    from reliabilityml.evaluation_foundation import EXPECTED_FILES
    from reliabilityml.evaluation_runner import sha256, load_trusted_model
    from reliabilityml.features import build_std_features
    from reliabilityml.inference import predict_endpoint_rul

    start = time.monotonic()
    registry = Path(model_dir).resolve().parents[1] / "mlflow.db"
    watched = [Path(model_dir) / name for name in validate_export(model_dir)["files"]]
    watched += [Path(raw_dir) / name for name in EXPECTED_FILES]
    if not registry.is_file():
        raise FileNotFoundError("Original registry required for before/after integrity check")
    watched += [registry, *[Path(str(registry) + suffix) for suffix in ("-wal", "-shm")]]
    before = {str(path): sha256(path) if path.is_file() else None for path in watched}
    for name, expected in EXPECTED_FILES.items():
        if before[str(Path(raw_dir) / name)] != expected["sha256"]:
            raise ValueError("FD001 checksum mismatch")
    history = load_history(Path(raw_dir) / "test_FD001.txt").rename(columns={"unit_id": "engine_id"})
    prefixes = [history.loc[history.engine_id == engine].head(31) for engine in (1, 20, 100)]
    features = [build_std_features(prefix).tail(1) for prefix in prefixes]
    old_uri = os.environ.get("RELIABILITYML_MODEL_URI")
    old_tracking = mlflow.get_tracking_uri()
    max_difference = 0.0
    outcomes = []
    try:
        with tempfile.TemporaryDirectory(prefix="reliabilityml-m03-") as temporary, threadpool_limits(limits=4):
            reference = load_trusted_model(model_dir)
            reference.n_jobs = 1
            expected = np.array([reference.predict(frame)[0] for frame in features])

            def verify(model):
                nonlocal max_difference
                model.n_jobs = 1
                predictions = np.array([predict_endpoint_rul(prefix, model) for prefix in prefixes])
                if not np.isfinite(predictions).all():
                    raise ValueError("Non-finite rehearsal predictions")
                difference = float(np.max(np.abs(predictions - expected)))
                max_difference = max(max_difference, difference)
                if difference > 1e-10:
                    raise ValueError("Post-switch prediction parity failed")

            lifecycle = IsolatedLifecycle(temporary, model_dir)
            models = []
            for slot in ("slot-a", "slot-b", "slot-a"):
                models.append(lifecycle.switch(slot, approval=lifecycle.identities[slot].copy(), verify=verify))
                outcomes.append(json.loads((Path(temporary) / "registry.json").read_text()))
            assert models[0] is not models[1] and models[1] is not models[2]
            assert outcomes[-1]["active"] == outcomes[0]["active"]
    finally:
        if old_uri is None:
            os.environ.pop("RELIABILITYML_MODEL_URI", None)
        else:
            os.environ["RELIABILITYML_MODEL_URI"] = old_uri
        model_runtime.get_model.cache_clear()
        mlflow.set_tracking_uri(old_tracking)
        after = {str(path): sha256(path) if path.is_file() else None for path in watched}
        if after != before:
            raise RuntimeError("Source assets or original registry changed during rehearsal")
    return {
        "status": "PASS", "transitions": outcomes, "prefix_count": len(prefixes),
        "max_prediction_abs_difference": max_difference,
        "source_registry_sha256": before[str(registry)],
        "source_integrity_unchanged": True, "temporary_registry_deleted": True,
        "same_model_deployment_rehearsal_only": True, "wall_seconds": time.monotonic() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--execute-authorized", action="store_true")
    args = parser.parse_args()
    print(json.dumps(rehearse(args.model_dir, args.raw_dir, execute_authorized=args.execute_authorized), indent=2))


if __name__ == "__main__":
    main()
