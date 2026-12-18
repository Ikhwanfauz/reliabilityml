# FD001 Batch 2 optimization (experiment v1, budgets v2)

Implementation and synthetic verification do not authorize execution. No real
Batch 2 claim or experiment is created by a default invocation:

```powershell
python -B scripts/run_fd001_ablation.py --batch-id batch-2 --raw-dir <approved-FD001-directory>
```

This is a read-only preflight: RAM >=2 GiB available, memory load <90%, CPU
busy <95%, disk >=512 MiB free, original pilot and finalized Batch 1 hashes,
frozen manifests/source/runtime, training-file hash, CPU-only XGBoost 3.2.0,
and phase allocation integrity/capacity. Missing or unverifiable inputs block
execution. It neither creates budgets nor obtains an execution lock.

## Frozen matrix

All cases use 48 unchanged causal features, the same 80 development engines,
three frozen engine-grouped folds, all eligible training cycles and identical
frozen endpoint keys. Every worker checks its feature names, training row keys
and evaluation keys against the corresponding finalized Batch 1 RF48 result.
Only train_FD001.txt is read; neither official-test evaluation nor outer 20-engine
assessment is implemented here. Labels and future check-engine sensor values
are excluded from features. No evaluation set or early stopping is used.

Reference RF48: 120 trees, depth 12, leaf 3, max_features 1.0, bootstrap true,
squared-error criterion, min split 2, seed 42, n_jobs 4. Changes are separate:

| Case | Change from reference |
| --- | --- |
| RF48-L8 | min_samples_leaf=8 |
| RF48-D10 | max_depth=10 |
| RF48-MF07 | max_features=0.7 |
| XGB48 | 200 trees, depth 3, learning_rate=.05, min_child_weight=5, subsample=.9, colsample_bytree=.9, reg_lambda=1, reg_alpha=0, gamma=0, max_bin=256, hist, cpu, seed 42, n_jobs 4, squared-error objective |

The unchanged experiment configuration and all 15 finalized Batch 1 reference hashes reside in
`configs/evaluation/fd001-optimization-v1.json`. Native import/build metadata
checks compatibility without fitting; actual XGB fit capacity is unverified.
Separate phase budgets are pinned in `configs/evaluation/fd001-optimization-budgets-v2.json`;
the loader also verifies the original experiment configuration byte hash.

## Separate execution approval and pilot review

The CEO must separately approve pilot execution, then review its finalized
resource evidence and separately approve full execution. Supported commands
after the corresponding approval are:

```powershell
python -B scripts/run_fd001_ablation.py --batch-id batch-2 --phase pilot --raw-dir <approved-directory> --execute-authorized --create-attempt
# STOP: operator inspects pilot-summary.json and pilot-xgb48-f1.json resource evidence.
python -B scripts/run_fd001_ablation.py --batch-id batch-2 --phase full --raw-dir <approved-directory> --execute-authorized --create-attempt --pilot-resource-review <exact-pilot-result-sha256>
```

Each phase exclusively creates its own claim and evidence directory:

| Phase | Directory under evidence/ | Persistent budget | Worker reservations |
| --- | --- | --- | --- |
| Pilot | m02-b-batch2-v2-pilot | 180s | 1 × (120s worker + 5s cleanup) = 125s |
| Full | m02-b-batch2-v2-full | 1,620s | 12 × (120s worker + 5s cleanup) = 1,500s |

Claims use the same phase name with `.claim.json` appended. Creation uses
exclusive filesystem operations under the shared global execution lock.
Partial creation consumes that phase namespace and fails closed. Existing,
corrupted, expired, failed or interrupted state cannot be recreated, reset or
repaired automatically. Completed phases cannot be activated again. An intact
unfinished phase can explicitly resume with `--resume-attempt`; completed case
reservations are not refunded, completed fits are skipped, interrupted/failed
fits are never retried. Clock rollback or source/config changes block continuation.

Any old `m02-b-batch2/` or `m02-b-batch2.claim.json` state blocks the new workflow;
no migration or new allowance is silently substituted for consumed legacy state.
Existing Batch 1 configurations, ledgers, pilot/Attempt 2 evidence and the original
Batch 2 configuration remain unchanged. The shared `m02-b-execution.lock` excludes
all attempts concurrently; its existing bytes and untracked status are retained.

The engineering pilot runs only XGB48 fold 1. Before its 180s deadline, it writes
`finalized.json`, binding its claim, final budget ledger, summary and result hashes.
These completed files become read-only references. Missing or inconsistent
finalization blocks full creation. Finalized pilot evidence remains reviewable
after its execution deadline; this permits reading, never resuming the pilot.
The exact pilot result hash must be explicitly supplied after human resource
review. The separate full claim permanently binds all finalized pilot hashes and
the operator's review assertion. Successful pilot execution never starts or
allocates the full phase automatically. Full execution independently runs all
12 fits; pilot scores are excluded from model comparison.

The phase deadlines total the original 1,800s allowance: 180 + 1,620. Human review
occurs between allocations and consumes no full budget because the full deadline
begins only at its exclusive claim, after authorization and fresh read-only
preflight. Idle time within an allocated phase still counts. Pilot and full have
55s and 120s respectively beyond worker/cleanup reservations for orchestration.
These are wall-clock allowances, not CPU-core-seconds; no unused pilot time is
transferred or added to the full allowance. Each sequential worker retains
<=120s plus <=5s cleanup, four-CPU affinity/thread-pool limits, GPU visibility
disabled, Windows Job containment and descendant cleanup. Capacity is checked
before phase execution and each worker; insufficient time stops execution.
No resets, extensions, replacement attempts or automatic retries are available.
RAM is monitored, not OS-capped; peak Job commit bytes include the
process tree and are not equivalent to peak resident RAM. Unexpected OS cleanup
failure stops execution rather than promising an absolute cleanup guarantee.

Per-case evidence records raw and zero-clipped MAE/RMSE/signed error/RUL bands,
clipping counts, fit/worker runtime, memory, thread pools and process cleanup.
Full summaries pool 80 endpoints, record fold mean/sample SD and compare with
stored RF48 results. No histories, predictions per engine or model binaries
are saved. Configuration, code/runtime, data, manifest, reference and claim
hashes bind evidence. Pilot/full budgets remain separate and auditable; finalized
budget hashes are captured without copying historical ledgers. Mutable budget/lock
state must not be committed.

These reused development folds were previously examined; results are descriptive,
not independent generalization estimates. No automatic ranking or model promotion
occurs. Protected V1/backup/registry integrity also requires external before/after
inventory checks at execution approval; this runner does not traverse those roots.
