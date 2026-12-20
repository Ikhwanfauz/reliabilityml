# FD003 CPU LSTM32 / GRU32 / matched Random Forest protocol v1

Implementation and synthetic verification are not execution approval. Importing
either module or running the default CLI never fits a model, allocates a phase
namespace, creates a claim/budget or activates resources:

```powershell
python -B scripts/run_fd003_dl.py
```

The approved read-only source can be the local `CMAPSSData.zip` or a directory
containing the three verified FD003 text files. Source bytes are never modified
or extracted.

## Dataset and explicit FD001 feature difference

FD003 has the same 26-column schema as FD001 but different contents:

| File | Rows | Engines | Cycles per engine | SHA-256 |
| --- | ---: | ---: | ---: | --- |
| `train_FD003.txt` | 24,720 | 100 | 145-525 | `2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2` |
| `test_FD003.txt` | 16,596 | 100 | 38-475 | `299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790` |
| `RUL_FD003.txt` | 100 | 100 | RUL 6-145 | `df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb` |

The local archive itself was verified read-only with SHA-256
`74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`; its original
download chain is not authenticated.

The FD001 48-feature whitelist is **not reused**. FD001 omitted sensors 1, 5, 10,
16, 18 and 19, while FD003 has variable `sensor_1`, `sensor_5` and `sensor_10`
and constant `sensor_16`, `sensor_18`, `sensor_19` plus constant `setting_3`.
Every outer training fold independently selects candidate channels from its fit
fold only: retain finite channels with `max - min > 1e-12`. Selected channels
form the causal 30-cycle neural inputs. The matched tabular RF representation is
those selected channels plus trailing five-cycle mean and standard deviation per
selected sensor. The selected channel/feature lists and hashes are recorded in
each case identity and checked equal across the three model families within a
fold. Outer check-fold data and labels never influence selection or scaling.

## Frozen within-FD003 protocol

- Frozen metadata lives in `configs/evaluation/fd003-v1/` and is anchored by
  `configs/evaluation/fd003-dl-v1.json`.
- Engine-grouped 3-fold CV, seed 42, partitions all 100 training engines once
  (34 / 33 / 33 check engines) using `numpy.random.default_rng(42).permutation`.
  Fit and check engines are disjoint in every fold.
- One frozen endpoint per fold check engine is selected deterministically with
  `minimum_cycle=30`, seed 42. All RF/LSTM32/GRU32 cases share identical frozen
  endpoints. Official-test endpoints are frozen for future separate assessment
  but the training runner never opens test or RUL files.
- Windows are float32 `(30, selected_channels)`, same-engine, contiguous and
  causal through the prediction cycle. Features are computed only on truncated
  histories before endpoint scoring.
- Training representations use matched `cycle >= 30` eligible rows, including
  terminal training rows. RF training rows and neural terminal windows use the
  same frozen engine/cycle keys.
- A frozen engine-disjoint 20% inner stopping split (seed 42 + fold) provides
  independent inner-engine validation for neural early stopping. Its engine set
  is disjoint from outer check engines. A fresh neural model is refit on all
  outer-training windows for the selected epoch count; normalization is refit on
  outer-training windows only.
- Model architectures and RF hyperparameters are unchanged: LSTM/GRU 32 units,
  Dense(16, ReLU), Dense(1), Adam 0.001, MAE loss, batch 256, float32, no dropout,
  seed 42; RF 120 trees, max depth 12, minimum leaf 3, `max_features=1.0`,
  `n_jobs=4`, seed 42. Only the selected channel/feature widths are FD003-specific.
- Predictions are scored raw and zero-clipped on the identical endpoints. Future
  outputs record MAE, RMSE, mean signed error (positive means life overestimate),
  actual-RUL bands `0-30`, `31-100`, `>100`, fold variation, runtime, memory and
  SHA-256 hashes. These are **within-FD003** development CV results, not
  cross-dataset transfer and not independent generalization.

## Separate one-time execution namespaces and budgets

Default CLI is read-only preflight. Real execution requires explicit authorization:

| Phase | Cases | Namespace | Budget | Per-case caps |
| --- | --- | --- | ---: | --- |
| Pilot | Fold 1: `lstm32`, `gru32`, `rf-matched` | `evidence/m02-d-fd003-v1-pilot` + claim | 1,200 s | neural 360 s, RF 120 s |
| Pilot Attempt 2 | Fold 1: `lstm32`, `gru32`, `rf-matched` | `evidence/m02-d-fd003-v1-pilot-attempt-2` + claim | 1,200 s | neural 360 s, RF 120 s |
| Full | Folds 1-3 × three families = 9 cases | `evidence/m02-d-fd003-v1-full` + claim | 4,500 s | neural 600 s, RF 120 s |

All phases share the exclusive execution lock `evidence/m02-b-execution.lock`.
Each phase/attempt uses a persistent one-time claim (`O_EXCL` creation),
non-refundable reservations, deadline/clock-rollback checks, exclusive creation
or intact resume, and fail-closed restart protection. Pilot results are
capacity evidence only (`ranking: null`); full requires separate CEO approval,
the exact finalized pilot hash and a passing projection. Continuation and
cleanup use the existing Windows Job Object supervisor with CPU
affinity/thread pools limited to four, TensorFlow CPU-only isolation, GPU
visibility disabled, fresh RAM/CPU/disk preflight per case and descendant
cleanup. RAM is monitored, not OS-capped.

### Separate one-time Attempt 2 pilot

`--attempt-id attempt-2` selects only the fixed pilot namespace
`evidence/m02-d-fd003-v1-pilot-attempt-2` and its claim. Attempt 1 claim,
budget and failure evidence are never modified. Before Attempt 2 is bound or
reused, the raw claim and Attempt 1 evidence bytes and exact Attempt 1 file set
are verified against fixed SHA-256 anchors; it never substitutes the old
source-bound `read_phase` verification. The Attempt 2 binding records
`attempt_id` and the immutable Attempt 1 audit reference while keeping the
frozen dataset, splits, model/protocol settings, deadlines and resource limits
unchanged. Duplicate, corrupt, expired, interrupted or anchor-changed Attempt 2
state fails closed without recreation. Attempt 2 is limited to pilot execution:
full FD003 remains blocked until separately reviewed support for a finalized
Attempt 2 pilot reference exists and is explicitly approved, with no automatic
pilot-to-full continuation. The CLI `--attempt-id` flag is therefore rejected
for the full phase.

## Pre-claim TensorFlow CPU startup probe

Before any phase claim is created, `preflight()` runs a supervised, bounded
`startup_probe` through the existing Windows Job Object supervisor under the
shared execution lock. It is skipped when an ordinary preflight blocker already
exists. The child:

- runs with GPU visibility disabled and bounded thread environment variables;
- imports TensorFlow, requires a CPU-only build, hides GPUs and applies the same
  deterministic threading settings as the neural worker;
- rechecks the post-import hardware report, including at least 4 GiB available
  RAM, CPU/memory pressure, available logical CPUs and minimum free disk;
- never creates a model, fits data or writes outside its disposable probe
  scratch (strict, bounded `probe-result.json`).

Invalid or missing readings, import/GPU failures, probe timeouts, supervisor
control failures, descendant-cleanup failures and probe scratch cleanup failures
are fail-closed: preflight reports `tensorflow_startup_probe_failed` and no
claim, budget or phase namespace is created. A probe result is not accepted on
unverified data; the probe report is part of the read-only preflight output and
is not persisted into successful case schemas.

### Standalone startup-probe CLI

`--startup-probe-only` is a default-safe standalone diagnostic path that runs
only the existing supervised CPU-only startup probe. It requires normal
hardware, disk and integrity gates to pass, uses the same bounded timeout,
at-most-four thread configuration and descendant cleanup, and prints the JSON
probe report. It exits `0` only when `execution_ready` is true and the probe
report is a verified `PASS` with no failure or stop reasons; otherwise it exits
`1`. It is read-only: it creates no claim, budget, phase namespace, lock or
evidence, and it rejects combination with execution, allocation, review,
attempt or worker flags. The normal default CLI remains read-only preflight.

## Worker failure diagnostics

Worker exceptions write a strict, atomic `worker-error.json` (at most 8 KiB)
inside disposable scratch before the process exits. It records an allowlisted
stage (`worker_startup`, `transfer_validation`, `runtime_validation`,
`cpu_affinity`, `tensorflow_import`, `resource_check`, `training`,
`result_validation`), exception type and a bounded sanitized message. Messages
are capped at 240 characters and redact absolute paths, environment-style
assignments and secret-like values; raw sensor data, labels, secrets and full
environment dumps are never included.

The coordinator reads the worker diagnostic from scratch before cleanup and
persists a bounded `failure_diagnostics` object in the FAIL case report. It
contains the selected stage/error/message, stage provenance (`worker` or
`coordinator`), the worker diagnostic verification status (`recorded`,
`missing`, `invalid`, `not_applicable`), a sanitized coordinator failure record
and the allowlisted supervisor fields (exit code, timeout, wall time, peak
committed memory, CPU limits, descendant cleanup/job process counts and CPU
time). Missing, malformed, oversized or unexpected worker diagnostics are never
trusted and fall back to the coordinator stage/message. The existing top-level
`error_type`, supervisor validation, one-time claims, budgets, no-retry behavior
and successful result schemas are unchanged. Persistent scratch cleanup failure
remains fail-closed and is itself diagnosed as `scratch_cleanup`.

## Synthetic verification

`tests/test_fd003_foundation.py` and `tests/test_fd003_runner.py` use synthetic
fixtures and mocked model fitting only. They check frozen split/endpoint replay,
feature consistency and FD001 differences, engine/future-cycle leakage,
train-only selection/scaling, inner validation and fresh refit, matched
endpoints, budget/namespace separation, hash tampering, restart, timeout and
cleanup. They also cover Attempt 1 raw-byte anchors and exact file set, the
isolated Attempt 2 namespace/claim/budget/shared-lock binding, duplicate,
corrupt, expired and interrupted state fail-closed behavior, Attempt 2 worker
spec propagation and full-phase blocking, standalone probe CLI PASS/FAIL and
gate safety with no evidence creation, and bounded/sanitized worker
diagnostics, safe handling of missing/invalid scratch diagnostics,
supervisor-field preservation, FAIL report persistence before scratch cleanup,
probe PASS and fail-closed paths, and post-import 4 GiB RAM/CPU/disk rechecks
using a fake TensorFlow module and mocked supervisor (no live TensorFlow
startup probe and no Attempt 2 execution). No synthetic test fits real data
or touches official-test labels.
