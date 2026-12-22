"""Bounded, read-only evidence projections; the service middleware owns auth."""

import hashlib
import json
import math
from pathlib import Path

from fastapi import APIRouter


router = APIRouter(prefix="/dashboard")
ROOT = Path(__file__).resolve().parents[2]
_MAX_BYTES = 2 * 1024 * 1024
_A = "m02-a-batch2"
_B = "m02-b-batch2-v2-full"
_C = "m02-c-v1-full"
_D = "m02-d-fd003-v1-full"
_CONTINUATION = "m02-d-fd003-v1-full-continue-attempt-2"
_FD003_CASES = (
    (_D, "lstm32", 1), (_D, "lstm32", 2), (_D, "gru32", 1),
    (_D, "rf-matched", 1), (_CONTINUATION, "lstm32", 3),
    (_CONTINUATION, "gru32", 2), (_CONTINUATION, "gru32", 3),
    (_CONTINUATION, "rf-matched", 2), (_CONTINUATION, "rf-matched", 3),
)
_ALLOWLIST = frozenset((
    f"{_A}/evaluation.json", f"{_A}/verification.json",
    f"{_B}/full-summary.json", f"{_B}/verification.json",
    f"{_C}/summary.json", f"{_C}/verification.json",
    *(f"{directory}/{model}-f{fold}.json"
      for directory, model, fold in _FD003_CASES),
))
_FD003_ASSESSMENT = (
    "within_FD003_engine_grouped_CV_descriptive_not_independent_generalization_no_cross_dataset_transfer"
)
_REASON = "Evidence missing or invalid"
_TOP10 = (
    (11, 11.705515), (14, 7.275364), (9, 6.996897), (4, 6.605721),
    (15, 4.286960), (12, 3.741205), (7, 3.299387), (13, 2.738603),
    (8, 2.470702), (3, 2.461712),
)


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite JSON")
    return number


def _reject_constant(value):
    raise ValueError("Invalid JSON constant")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _read_source(source_id):
    if source_id not in _ALLOWLIST:
        raise ValueError("Unknown source")
    path = ROOT / "evidence" / source_id
    # Refuse symlink/junction escapes, including a redirected evidence directory.
    path.resolve(strict=True).relative_to(ROOT / "evidence")
    with path.open("rb") as stream:
        payload = stream.read(_MAX_BYTES + 1)
    if len(payload) > _MAX_BYTES:
        raise ValueError("Oversized source")
    data = json.loads(
        payload, parse_float=_finite_float, parse_constant=_reject_constant,
        object_pairs_hook=_unique_object,
    )
    if not isinstance(data, dict):
        raise ValueError("Invalid source object")
    return data, {"id": source_id, "sha256": hashlib.sha256(payload).hexdigest()}


def _item(model, metrics, count, designation, source, fold=None):
    if type(metrics["count"]) is not int or metrics["count"] != count:
        raise ValueError("Unexpected count")
    result = {"model": model, "count": count}
    for name in ("mae", "rmse", "mean_signed_error"):
        value = metrics[name]
        if (type(value) not in (int, float) or not math.isfinite(value)
                or (name != "mean_signed_error" and value < 0)):
            raise ValueError("Invalid metric")
        result[name] = value
    result.update(designation=designation, source=source)
    if fold is not None:
        result["fold"] = fold
    return result


def _verified(directory, filename, hash_field, raw_required=True):
    data, source = _read_source(f"{directory}/{filename}")
    verification, verification_source = _read_source(f"{directory}/verification.json")
    if (verification.get("status") != "PASS"
            or type(verification.get("schema_version")) is not int
            or verification["schema_version"] != 1
            or hash_field not in verification
            or (raw_required and verification.get(hash_field) != source["sha256"])):
        raise ValueError("Invalid verification")
    return data, source, verification_source


def _official(context):
    data, source, verification = _verified(_A, "evaluation.json", "evaluation_text_sha256", raw_required=False)
    if (data.get("status") != "PASS" or data.get("schema_version") != 1
            or data.get("assessment") != "previously examined/descriptive"
            or data.get("dataset_partition") != "official_test"
            or type(data.get("engine_count")) is not int or data["engine_count"] != 100
            or type(data.get("sample_count")) is not int or data["sample_count"] != 100
            or data["model"]["model_name"] != "ReliabilityML-FD001-RUL"
            or data["model"]["model_version"] != "2"
            or data.get("prediction_postprocessing") !=
            "maximum(prediction, 0), identical to V1 evaluation scripts"):
        raise ValueError("Unexpected official evidence")
    context["items"] = [_item("rf48", data["metrics"], 100,
                              "approved_serving_version_2", source)]
    context["verification_source"] = verification


def _grouped(context, directory, filename, hash_field, models):
    data, source, verification = _verified(directory, filename, hash_field)
    if (data.get("phase") != "full"
            or data.get("assessment") != "reused_development_CV_descriptive"
            or data.get("ranking") is not None or set(data["models"]) != set(models)):
        raise ValueError("Unexpected grouped evidence")
    items = [_item(model, data["models"][model]["zero_clipped"]["pooled"],
                   80, "descriptive_candidate_not_promoted", source) for model in models]
    reference = None
    if directory == _B:
        reference = _item("rf48-reference", data["stored_rf48_reference"]["zero_clipped"]["pooled"],
                          80, "stored_reference_not_a_tuned_candidate", source)
    context["items"] = items
    if reference is not None:
        context["stored_rf48_reference"] = reference
    context["verification_source"] = verification


def _fd003(context):
    items = []
    for directory, model, fold in _FD003_CASES:
        data, source = _read_source(f"{directory}/{model}-f{fold}.json")
        if (data.get("status") != "PASS"
                or data.get("phase") not in ("full", "full-continue")
                or data.get("assessment") != _FD003_ASSESSMENT
                or data.get("evaluation_scope") != "within_FD003_only_not_cross_dataset_transfer"
                or data.get("case") != model or type(data.get("fold")) is not int
                or data["fold"] != fold):
            raise ValueError("Unexpected FD003 case")
        designation = ("exploratory_grouped_cv_leader_not_promoted_per_ceo"
                       if model == "lstm32" else "exploratory_not_promoted")
        items.append(_item(model, data["zero_clipped"], 34 if fold == 1 else 33,
                           designation, source, fold))
    context["items"] = items


def _context(context_id, dataset, protocol, scope):
    return {
        "id": context_id, "dataset": dataset, "protocol": protocol, "scope": scope,
        "clipping": "zero_clipped", "units": "operating cycles",
        "assessment": "descriptive_not_independent_validation",
        "status": "unavailable", "reason": _REASON, "items": [],
    }


@router.get("/evidence")
def evidence():
    contexts = [
        _context("fd001-official", "FD001", "official_test_previously_examined",
                 "100 official test endpoints; frozen RF48 version 2 reproduction"),
        _context("fd001-grouped-tree-tuning", "FD001", "engine_grouped_development_cv",
                 "80 development endpoints per model, pooled within model across folds"),
        _context("fd001-matched30cycle-sequence", "FD001", "matched_30_cycle_engine_grouped_cv",
                 "80 matched development endpoints per model, pooled within model across folds"),
        _context("fd003-per-fold", "FD003", "within_fd003_engine_grouped_cv",
                 "Per-fold only; counts 34/33/33 per model; no pooled summary or transfer claim"),
    ]
    loaders = (
        _official,
        lambda context: _grouped(context, _B, "full-summary.json", "full_summary_sha256",
                                 ("rf48-l8", "rf48-d10", "rf48-mf07", "xgb48")),
        lambda context: _grouped(context, _C, "summary.json", "summary_sha256",
                                 ("lstm32", "gru32", "rf48-matched")),
        _fd003,
    )
    for context, load in zip(contexts, loaders):
        try:
            load(context)
        except Exception:
            # Neither source metadata nor exception text crosses the response boundary.
            context["items"] = []
            context.pop("stored_rf48_reference", None)
            context.pop("verification_source", None)
        else:
            context.update(status="available", reason=None)
    return {
        "schema_version": 1,
        "contexts": contexts,
        "serving": {"dataset": "FD001", "model": "rf48", "version": "2",
                    "designation": "approved_serving"},
        "comparison_policy": "No cross-model or cross-dataset pooling; no automatic ranking or promotion",
        "source_integrity": "SHA256 identifies bytes read now; linked verification checked where supplied; not an immutable manifest",
        "uncertainty": {"status": "NOT CALIBRATED", "intervals": []},
        "sensitivity": {
            "status": "historical_report_only", "artifact_available": False,
            "source": {"kind": "project_conversation", "id": "prior M02-E handoff",
                       "date": "2026-12-22", "evidence_file": False},
            "endpoint_count_reported": 100, "seed": 42, "repeats": 1,
            "repeat_variability": "not estimable", "score_units": "operating cycles",
            "grouping": "raw + mean_5 + std_5 for each sensor",
            "method": "mean absolute change in predictions after grouped permutation",
            "precision": "historically reported rounded six decimals",
            "caveat": "Cohort-level prediction sensitivity, not per-engine explanation, causal effect or accuracy importance. No persisted machine-readable artifact located. Endpoint identities and results are not independently verified now; sensitivity was not rerun.",
            "items": [{"sensor": f"sensor_{sensor}", "score": score}
                      for sensor, score in _TOP10],
        },
    }
