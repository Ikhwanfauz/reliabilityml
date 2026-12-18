# FD001 evaluation foundation, protocol v1

This freezes the existing V1 assessment design for descriptive replay. It is
not a new model comparison, a new holdout, or evidence of improved accuracy.
No model training, tuning, loading or prediction occurs in the generator.

## Data and provenance

The [NASA catalog](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)
describes FD001 as 100 training and 100 test engines, with one operating
condition and one HPC degradation fault mode. Training runs reach failure;
test runs are truncated and have a separate endpoint RUL answer vector.
The catalog was inspected for this batch. Its column-description text contains
an apparent final sensor-number typo: the validated local 26-column schema is
2 identifiers + 3 settings + 21 sensors, as recorded in V1 `data/README.md`.

`configs/evaluation/fd001-v1/dataset.json` records the existing local file
SHA-256 values, actual row/engine counts, schema checks, uncapped target in
cycles, runtime versions and source-code hashes. Local bytes match V1's data
contract. We have not independently authenticated the original archive's
download chain or redownloaded it. Raw data and individual RUL labels are not
included in the artifacts. Input paths are supplied at runtime and never
stored in the manifests.

Train and test IDs are **separate namespaces**: train engine 1 is not test
engine 1. For training, target = that engine's final recorded cycle minus the
observation cycle. For official test evaluation, row i of the RUL vector is
the answer for test engine i at its last observed cycle. This protocol does
not score earlier test cycles or cap labels.

## Frozen splits and endpoints

`splits.json` reproduces `baseline.split_engine_ids` at V1 commit
`3f333d351e4ef201846b589eb54107d86f762cf6`: sort unique training engine IDs;
call NumPy `default_rng(42).permutation`; take the first `ceil(0.20*N)` IDs for
validation and the remainder for training. The exact **ordered** arrays are
stored: 80 training / 20 validation. Row order remains the validated original
file order. The three CV folds reproduce V1's unshuffled
`GroupKFold(n_splits=3)` over those 80 engines. GroupKFold balances row counts,
not just numbers of engines; exact memberships, row counts and hashes are
stored instead of assuming fold membership from a seed alone.

`endpoints.json` freezes one engine/cycle key per evaluation context. The
outer validation and each CV check fold restart `default_rng(42)`, visit
engines sorted by ID and choose one V1 row index uniformly from cycles
`31 <= cycle < final_cycle`. The RNG stream depends on context membership,
so the same engine need not have the same cycle in a different context.
These V1 choices are frozen rather than replaced with a new keyed RNG.
Official test endpoints are each engine's last observed cycle. Offline
simulated sampling uses full training lengths to exclude terminal rows;
those lengths are not feature inputs or online information.

Every comparable model must use the same ordered keys in the same context.
`align_endpoint_results` rejects missing, extra or duplicate result keys and
aligns reordered results. It does not silently intersect model outputs.
Never concatenate contexts without adding their dataset/context namespace.

The common **30-cycle-window subset** consists of the same frozen keys with
a complete same-engine contiguous window `[endpoint-29, endpoint]`. No model
may resample a short history to get an easier endpoint. Eligibility and key
checksums are recorded for every context, even when every engine qualifies.
For a tabular-versus-window comparison, **both** models' training samples must
also use the identical training engine/cycle rows with `cycle >= 30`, including
terminal rows, as V1's LSTM comparison did. Counts and hashes of those training
keys are recorded. This prevents unequal training eligibility being confused
with a feature/model improvement.

V1 comparison scripts applied `maximum(prediction, 0)` before scoring.
`endpoint_metrics` scores exactly the predictions supplied and performs no
implicit clipping. Any future replay runner must explicitly apply identical
documented V1 postprocessing across models. API inference is unchanged.

## Metrics and leakage checks

`endpoint_metrics` returns count, MAE, RMSE and mean signed error, defined as
`predicted - actual`; positive values overestimate remaining life. It also
reports actual-RUL bands `[0,30]`, `(30,100]` and `(100,infinity)`, labeled
`0-30`, `31-100`, `>100` for integral FD001 targets. Empty bands return zero
count and null metrics. Inputs must be finite matching nonempty vectors;
negative actual labels are rejected. Predictions are not silently clipped.

Implemented checks and tests:

- Hash/schema/count validation before freezing; exact split/fold reproduction,
  disjoint memberships and complete coverage.
- `observation_inputs` whitelists only engine ID and existing `BASE_FEATURES`,
  sorts complete per-engine prefixes and rejects gaps/duplicates.
- `truncate_at_endpoints` removes labels, nonselected engines and future rows.
  Existing 33/48/93 feature builders and 30-cycle windows are checked for label
  independence, future-value independence and engine boundary isolation.
- `preprocess_partitions` rejects overlapping engine partitions and fits only
  preprocessing statistics on training features. Synthetic StandardScaler
  checks use no predictive-model training and demonstrate that evaluation
  outliers/labels do not affect training means/scales.
- Exact key alignment and eligibility tests demonstrate identical evaluation
  rows for tabular and window inputs, including short-history exclusion.

Not implemented or established: an enforced end-to-end training/evaluation
runner; automatic prevention of misuse by legacy scripts; runtime TensorFlow
normalization verification (its source adapts supplied training windows, but
TensorFlow is not required or imported here); new unseen test data; nested
selection, statistical significance, confidence intervals or production
generalization. These are handover limitations, not verified controls.

## Prior assessment exposure

The old future-intent wording in `data/README.md` and "untouched" messages in
some legacy scripts do **not** describe current evidence. V1 examined the
20-engine validation partition and the official 100-engine test, including
feature/model comparisons. These are reused descriptive assessments. The
registered champion was subsequently trained on all 100 training engines:
using it to score the 80/20 split or CV folds would not provide holdout/OOF
metrics. This batch generates no model scores. A frozen protocol does not
undo prior exposure.

## Reproduction

Use the existing environment and approved read-only raw directory; do not
copy raw files into Git. From the V2 repository, with `src` on `PYTHONPATH`:

```powershell
python -B scripts/freeze_fd001_evaluation.py --raw-dir $env:FD001_RAW_DIR
python -B scripts/freeze_fd001_evaluation.py --raw-dir $env:FD001_RAW_DIR --check
python -B -m pytest -q -p no:cacheprovider
```

The output defaults to `configs/evaluation/fd001-v1`. Output is restricted to
the V2 workspace and kept separate from raw inputs. `--check` compares exact
normalized text without writing. No timestamps or absolute machine paths enter
the artifacts. `checksums.json` hashes ASCII artifact text normalized to LF,
including final LF, so Git CRLF checkout conversion is permitted;
nested array hashes use compact sorted-key ASCII JSON without a final LF.
Code provenance hashes normalize source newlines to LF. Recorded dependency
versions matter: a changed runtime or source implementation intentionally
causes a reproduction mismatch requiring review.
