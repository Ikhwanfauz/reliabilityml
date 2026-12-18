# FD001 CPU feature ablation v1

Implementation and synthetic verification do not authorize real-data execution.
The default CLI only prints a read-only hardware preflight and the matrix. It
does not read raw FD001, create evidence, launch a worker, fit or predict.
**Separate CEO approval is required before using `--execute-authorized`.**
The flag records an operator assertion of approval, not an authentication
system. This batch performs no real-data fitting, pilot or full experiment.

## Fixed matrix and assessment

Pilot: RF33, RF48 and RF93 with 12 trees, plus Ridge33, on frozen CV fold 1
(53 fit / 27 check engines). Pilot scores are engineering/capacity evidence
only; they are never ranked or used as final model-selection evidence.
Full: the same four configurations over all three frozen folds (27/26/27
check engines, pooled 80). RF uses 120 trees, depth 12, minimum leaf 3,
random_state 42 and n_jobs 4. Ridge uses a fold-local StandardScaler followed
by alpha 10. No search, automatic parameter adjustment or champion promotion.

All configurations use identical complete training-engine rows (all cycles,
not a cycle-30 training filter) and identical frozen per-engine check keys.
All frozen check endpoints are >=31 and also satisfy 30-cycle eligibility.
This matrix has no LSTM/window model. A future window comparison would need
the separately frozen common training-window subset for every compared model.

The runner reads **only train_FD001.txt**, with the approved byte hash, finite
26-column schema, 20,631 rows, 100 separate training engines and contiguous
cycles. It does not open test_FD001.txt, RUL_FD001.txt or the champion export.
The fixed checksum-file hash anchors all M02-A manifests; source hashes and
runtime versions are verified, and train-only outer memberships, CV folds
and context-specific sampled endpoints are replayed. The outer 20 engines
are excluded from fitting/scoring. The official-test-only runner is unchanged.

RUL is uncapped final training-engine cycle minus observation cycle. Labels
are derived separately, never included in feature inputs. Check histories
are truncated before the existing 33/48/93 causal builders run. Features are
whitelisted and sorted per engine. Scaling fits within each training fold
only. Cross-configuration row/key checks reject unequal eligibility.

Case evidence records counts, input/feature/key/source hashes, full runtime
versions, fit and total wall time, native thread controls, raw AND zero-clipped
MAE/RMSE/signed error (`prediction - actual`), RUL bands and clipping counts,
minimum prediction and maximum adjustment. No raw histories, per-row labels or
fitted model binaries are persisted. Full summaries report unweighted fold
means and sample SD (`ddof=1`) separately from count-weighted pooled metrics.
Pooled RMSE uses weighted squared fold RMSE; 80 distinct check engines are
required. Pilot metrics are excluded from full summaries. No automatic winner
is published. Development data were previously examined; reused CV is not
independent generalization evidence.

## Budgets, restart and hardware

Workers execute serially through the existing Windows Job Object supervisor.
Affinity permits at most four logical CPUs; RF and native computational pools
are each limited to four threads. CUDA/HIP/ROCm visibility is disabled in the
worker environment; only CPU estimators are constructed. OS helper threads
may exceed four. Suspended job assignment, timeout termination, descendant
cleanup and zero-active-process verification are reused without modification.

Each pilot case has a 60-second deadline; each full case has 240 seconds.
Before launch, the persistent ledger irreversibly reserves that deadline plus
five seconds for cleanup. Four pilot + twelve full cases reserve 3,200 seconds
total; unused reservations are not refunded. In addition, the entire batch
has an absolute 3,600-second deadline from its first authorized start, counting
preflight, overhead and idle time between invocations. Remaining global time
minus cleanup bounds every worker deadline. Monotonic time protects an active
session; persistent UTC timestamps detect rollback and preserve the deadline
on restart. This conservative design can expire a batch while it is idle.

An OS file lock covers the whole batch session and rejects concurrent runs;
it releases when the process exits, including crashes. Ledger/evidence writes
use flushed/fsynced temporary files and atomic replacement. Completed cases
are skipped only after evidence hash verification. Configuration/source/runtime
changes, corruption, pending writes, missing ledger with existing evidence,
or RUNNING/FAIL cases block automatic continuation. Interrupted reservations
remain spent. There is no automatic retry, budget reset, partial-model ranking
or overwrite of completed case evidence. Deleting all evidence, malicious
coordinated ledger edits, and storage/power failure durability are outside this
trusted-operator local ledger's guarantees; it is not tamper-proof storage.

Read-only preflight samples CPU activity and reads physical RAM via Windows
`GetSystemTimes` and `GlobalMemoryStatusEx`; GPU descriptions are inspected in
the read-only display registry without loading a GPU runtime. Unknown GPU
visibility is reported honestly and does not trigger GPU use. Unknown CPU/RAM
controls, CPU busy >=95%, memory load >=90% or available RAM <2 GiB stop before
each case. A 100 ms sample is a snapshot, not a guarantee of future capacity.
RAM is **monitoring-only**: peak committed Job Object memory is recorded, not
an enforced RAM cap. Pressure is checked between cases, not continuously during
native fitting. Containment is Windows-only and is not a filesystem/network
sandbox for untrusted code. The supervisor process is outside child accounting.

## Operator workflow (future approval required)

```powershell
# Safe now: read-only, no execution flag, no evidence directory creation.
python -B scripts/run_fd001_ablation.py
# ONLY after separate CEO pilot execution approval:
python -B scripts/run_fd001_ablation.py --raw-dir $env:FD001_RAW_DIR --phase pilot --execute-authorized
# ONLY after separate approval for full execution, with successful pilot evidence:
python -B scripts/run_fd001_ablation.py --raw-dir $env:FD001_RAW_DIR --phase full --execute-authorized
```

Use the existing environment with `src` on PYTHONPATH. Outputs and disposable
worker specifications/caches stay in `evidence/m02-b-batch1`; absolute input
paths occur only in temporary specifications, removed after child cleanup.
Case JSON, phase summaries and budget bindings record reviewable provenance;
frozen manifests, API, prior runner and champion remain untouched. Stop on any
input/schema/key mismatch, nonfinite predictions, pressure, deadline, lock or
cleanup failure. A failed/incomplete matrix produces no final comparison.
Budget/containment tests use synthetic clocks/processes; predictive fitting is
mocked, and the only fitted preprocessing statistics use synthetic fixtures.
