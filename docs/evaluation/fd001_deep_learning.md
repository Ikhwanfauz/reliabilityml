# FD001 CPU LSTM32 / GRU32 / matched RF48 protocol v1

Implementation/synthetic testing is not execution approval. Default CLI is
read-only preflight; it never fits, predicts, acquires the lock or creates claims:

```powershell
python -B scripts/run_fd001_dl.py
```

## Fair data and validation

The original runtime validates the original manifests, provenance sources, raw
training-file hash and replayed engine memberships/endpoints. It does not open
official-test inputs/labels. The outer 20 engines are excluded. The 80 check
endpoints remain identical across three grouped folds (27/26/27 engines).
Every fitting example ends at cycle >=30, including terminal training rows:
9,606 / 9,704 / 9,608 examples. Frozen common key checksums are enforced.
RF48 training keys equal sequence terminal keys; RF features are unchanged.
The historical all-cycle RF48 score is context only, not this fair comparator.

Windows are float32 (30,18), same-engine, contiguous and causal through the
prediction cycle. Evaluation prefixes are truncated before windows/features.
Inputs whitelist the original 18 channels; RUL/final-cycle labels never become
features. Targets are uncapped final training-engine cycle minus observed cycle.
Check labels stay in the main coordinator and are never transferred to workers.

For each outer fitting fold, sort engine IDs, permute with numpy default_rng
(42+fold), take ceil(20%) as inner stopping engines, and freeze both exact ID
lists in the configuration. Counts are 42/11, 43/11, 42/11. Inner endpoints use
the legacy deterministic selector with seed 42+fold, on inner-stopping engines
only; hashes are recorded. No outer endpoint metric informs epoch selection.

Both recurrent models use one 32-unit recurrent layer, Dense(16, ReLU), Dense(1),
Adam .001, MAE loss, batch 256, float32, no dropout, seed 42. LSTM has about 7,073
parameters; default reset-after GRU about 5,537. Normalization adapts only to
inner-training windows. EarlyStopping monitors inner endpoint val_loss, patience
3, min_delta .1, restore_best_weights. Up to 20 epochs are allowed. The epoch
count follows that callback's improvement rule. Then a NEW model/normalizer is
initialized and refitted on all outer-fitting windows for that fixed count, with
no validation data. Thus each full neural case contains two fits, up to 40
epochs total. RF48 uses the locked 120-tree/depth12/leaf3/seed42/four-thread model.

## Runtime boundary (no environment changes)

Main: Python 3.11.17, numpy2.4.6, pandas3.0.6, sklearn1.9.1. Existing sibling
`reliabilityml-tf` environment: Python3.11.17, TensorFlow2.21.0, Keras3.15.1,
numpy2.4.6, pandas3.1.0, sklearn1.9.1, threadpoolctl3.7.0. Interpreter byte hashes
and separate metadata profiles bind claims. No installation or automatic fallback.
The coordinator retains the exact original frozen-runtime check; the TF worker
does not run CSV/pandas preparation under its different pandas version.

Private per-case scratch contains numeric NPY arrays and a hashed JSON schema.
Its digest is recorded in the parent's active RUNNING ledger reservation BEFORE
launch. The child checks claim, source/config/frozen-source hashes, interpreter,
runtime, payload names, hashes, dimensions, dtype, finiteness and file lengths.
NPY headers are checked BEFORE allocation, allow_pickle=False, max64MiB per
array/max256MiB total. Outer labels are absent. Predictions return through a
bounded float32 vector; the main runtime computes metrics. No pickle/model
loading, raw data, per-engine predictions or model binaries enter final evidence.
Scratch is removed within cleanup allowance; uncertain crash leftovers block
restart and require separately approved manual handling. Windows Job containment
is process/resource isolation, not a hostile-code security sandbox.

TF is imported only inside its authorized worker. GPU visibility is disabled
before import, CPU-only build required, intra-op=4/inter-op=1, deterministic ops
required. Job affinity and numerical pools are <=4 CPUs; helper OS threads can
exceed four. No GPU fallback. Runtime import/fit capacity is not established by
synthetic tests or metadata preflight; a separately approved pilot establishes it.

## Approval, budgets and controls

Preflight requires >=4GiB available RAM, memory load <90%, CPU busy <95%, >=1GiB
free disk, valid existing M02-B references, exact runtime/config/dataset hashes,
and sufficient phase capacity. RAM is monitored, not OS-capped. Resource pressure
is checked before each case and again inside workers before each fit/refit,
after runtime import; there is no mid-batch RAM kill threshold. TensorFlow
framework overhead can dominate the approximately20MiB training-window tensor.

| Phase | Namespace under evidence/ | Absolute budget | Reservations |
| --- | --- | --- | --- |
| Pilot | m02-c-v1-pilot | 900s | two fold1 neural workers ×(360+5)=730s |
| Full | m02-c-v1-full | 4,500s | six neural ×(600+5) + three RF ×(120+5)=4,005s |

Pilot runs <=5 inner-training epochs for LSTM and GRU; no outer predictions or
scores and no final refit. Full runs six neural cases (12 fits) plus three RF
fits, sequentially. Pilot metrics cannot select models. Its measured timings
must pass a conservative full projection: 1.5 × seconds/epoch ×20×(1+outer/inner
training-row ratio), plus observed non-fit overhead and cleanup, <=600s/case.
Projection is not a runtime guarantee; hard deadlines still apply.

Only AFTER separate CEO pilot approval:

```powershell
python -B scripts/run_fd001_dl.py --raw-dir <approved-directory> --phase pilot --execute-authorized --create-attempt
```

STOP for resource review and a separate CEO full approval, then:

```powershell
python -B scripts/run_fd001_dl.py --raw-dir <approved-directory> --phase full --execute-authorized --create-attempt --review-pilot-sha <pilot-finalized.json-byte-sha256>
```

Atomic exclusive claims consume each namespace once. Partial creation, corrupted,
expired, failed/interrupted or changed state fails closed. No reset, replacement
attempt, refund or automatic retry. Explicit --resume-attempt only skips intact
completed cases in an unfinished, unexpired phase. Complete phases cannot reactivate.
The existing global m02-b-execution.lock excludes all concurrent experiments;
old evidence/claims/ledgers remain untouched. Idle time after each phase claim
counts. Human review happens between phases, before the full claim exists.

Finalization binds budget/summary/case hashes. Full references finalized pilot
hashes read-only, including after pilot expiry. Evidence records raw/clipped
MAE/RMSE/signed error, RUL bands, pooled80 counts, fold variation, clipping counts,
epochs, normalization receipts, runtime profiles, source/config hashes, Job
commit peak and cleanup. Claims/locks/mutable budgets stay out of Git. Protected
V1/backup/champion before/after inventories are an external execution-approval
gate, as with M02-B; this runner does not traverse preservation roots itself.

Stop on mismatches, leakage, nonfinite outputs, missing controls, timeouts,
resource pressure, exhausted budget or cleanup failure. No automatic epoch,
matrix or deadline reduction. Comparisons reuse previously examined development
CV; not independent generalization. Different sequence/tabular representations
also prevent attributing outcomes solely to the recurrent-cell algorithm.
