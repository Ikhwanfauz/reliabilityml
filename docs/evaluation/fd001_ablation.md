# FD001 CPU feature ablation v1

Implementation and synthetic verification do not authorize real-data execution.
The original pilot completed under earlier approval; this revision only adds
Attempt 2 support. Its implementation/testing does not create or activate a
real Attempt 2 or authorize further training.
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

One shared OS file lock (`evidence/m02-b-execution.lock`) covers the whole
execution session across the original namespace and Attempt 2; it rejects
concurrent entry before either ledger is opened or an attempt is created.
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

## One independently authorized Attempt 2

No configuration, hyperparameter, frozen-manifest or supervisor changes are
needed. The only additional accepted namespace is `--attempt-id attempt-2`,
for the **full** matrix. It has a fixed sibling evidence location:
`evidence/m02-b-batch1-attempt-2/`. The original six pilot/ledger files stay
read-only and byte-for-byte unchanged. Their approved SHA-256 byte anchors
are pinned in runner source from checkpoint
`1b6a38350719c678906d3e7d7ea96aca179ea54a`. Reference verification checks the
four passed pilot cases, bound config/runtime, unchanged CLI/supervisor,
eligible rows, deadlines, CPU controls and zero remaining child processes.
The historical runner hash is retained as historical provenance; the new,
reviewed runner's source hash is independently bound to Attempt 2.

The original pilot's budget is never entered, checkpointed, copied or reset.
An expired original budget can still supply verified **completed** pilot
evidence. Only file hashes and its approved checkpoint/directory are referenced
by the new attempt; original metrics/cases/charges are not copied into its
ledger. The new allowance has twelve full fits only, reserving 2,940 seconds
including cleanup. The entire pending matrix must fit both the remaining
absolute time and reservation balance before any worker is dispatched.

First creation requires **both** separate CEO execution approval and explicit
`--create-attempt`. Under the shared execution lock, exclusive file creation
(`open(..., 'x')`, O_EXCL) writes/fsyncs a one-use receipt at
`evidence/m02-b-batch1-attempt-2.claim.json`; exclusive `mkdir` then creates
the namespace. The initial ledger uses the receipt's original timestamp and
a binding containing its exact byte hash, current sources/config/runtime and
verified pilot reference. No old start time is extended or reused.

An existing receipt OR directory rejects creation, even if empty, expired,
corrupt or partially initialized. A crash after the receipt consumes this
creation right; there is no automatic deletion, rollback or reconstruction.
Deleting only the directory or budget cannot obtain a new allowance because
the separate receipt remains. Pending writes and missing state fail closed.

`--resume-attempt` is a separate, mutually exclusive action. It requires the
same intact receipt, ledger, bindings and referenced pilot files; preserved
birth time; verified completed-case hashes; unexpired 3,600-second deadline;
and sufficient time for all remaining fits. It never refreshes the original
start time/deadline or refunds reservations. A clean stop between cases can resume; a RUNNING,
FAIL or completed attempt cannot reactivate. Interrupted in-flight work
remains charged and blocked, with existing kill-on-close cleanup unchanged.
Worker validation also requires the receipt-bound identity and its active
case reservation; workers cannot use the original budget as Attempt 2 state.

```powershell
# Read-only selection: no attempt directory, receipt, lock or training created.
python -B scripts/run_fd001_ablation.py --attempt-id attempt-2 --phase full
# ONLY after separate CEO approval to create/execute Attempt 2:
python -B scripts/run_fd001_ablation.py --raw-dir $env:FD001_RAW_DIR --phase full --attempt-id attempt-2 --create-attempt --execute-authorized
# ONLY to continue the same approved, intact, unexpired allocation:
python -B scripts/run_fd001_ablation.py --raw-dir $env:FD001_RAW_DIR --phase full --attempt-id attempt-2 --resume-attempt --execute-authorized
```

Default CLI behavior remains non-training, including with an attempt ID but
without execution authorization. Unsupported IDs, ambiguous actions and
creation/resume without approval flags are rejected. All four-CPU/thread,
240-second fit, hardware pressure, source-integrity, timeout and descendant
cleanup checks remain in force. No pilot rerun, test-set evaluation, outer
20-engine scoring or champion promotion is added. RAM remains monitoring-only.
Windows scratch-handle cleanup may be retried after verified job termination,
but only within the original worker timeout plus five-second cleanup deadline;
failure still stops execution and no cleanup exception is suppressed.

Limitations: exclusive creation and fsync/atomic replacement are local
filesystem guarantees, not immutable external audit storage. Administrator
deletion/coordinated rewriting of **all** receipts/history, old runner binaries
that ignore the shared lock, and storage/power failures are outside the
trusted-operator model. No automatic repair is offered. Raw-byte pilot
anchoring deliberately rejects even newline-only edits to original evidence.
Testing uses only temporary synthetic pilot/attempt state and mocked workers;
real evidence and real attempt state must not be activated during these tests.
