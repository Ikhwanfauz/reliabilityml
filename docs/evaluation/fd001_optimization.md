# FD001 Batch 2 optimization (v1)

Implementation and synthetic verification do not authorize execution. No real
Batch 2 claim or experiment is created by a default invocation:

```powershell
python -B scripts/run_fd001_ablation.py --batch-id batch-2 --raw-dir <approved-FD001-directory>
```

This is a read-only preflight: RAM >=2 GiB available, memory load <90%, CPU
busy <95%, disk >=512 MiB free, original pilot and finalized Batch 1 hashes,
frozen manifests/source/runtime, training-file hash, CPU-only XGBoost 3.2.0,
and existing allocation integrity/capacity. Missing or unverifiable inputs block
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

Exact configuration and all 15 finalized Batch 1 reference hashes reside in
`configs/evaluation/fd001-optimization-v1.json`. Native import/build metadata
checks compatibility without fitting; actual XGB fit capacity is unverified.

## Separate execution approval and pilot review

Following separate CEO approval, the supported commands are:

```powershell
python -B scripts/run_fd001_ablation.py --batch-id batch-2 --phase pilot --raw-dir <approved-directory> --execute-authorized --create-attempt
# STOP: operator inspects pilot-summary.json and pilot-xgb48-f1.json resource evidence.
python -B scripts/run_fd001_ablation.py --batch-id batch-2 --phase full --raw-dir <approved-directory> --execute-authorized --resume-attempt --pilot-resource-review <exact-pilot-result-sha256>
```

The first command exclusively claims `evidence/m02-b-batch2.claim.json` and
creates `evidence/m02-b-batch2/`. Partial creation consumes the namespace and
fails closed. Existing, corrupted, expired or failed/interrupted state cannot
be recreated or repaired automatically. Batch 1 evidence and mutable ledgers
are never copied, overwritten or reset. The shared `m02-b-execution.lock`
excludes all Batch 1/Attempt 2/Batch 2 execution concurrently.

The engineering pilot runs only XGB48 fold 1. Its exact result hash must be
explicitly supplied after human resource review. This records a durable review
receipt; successful pilot execution alone cannot start the full matrix. Full
execution independently runs all 12 fits; pilot scores are excluded from model
comparison. Restart skips intact completed cases, never retries failed fits.

One persistent 1,800-second deadline covers pilot, review idle time and full
execution. Each sequential worker has <=120 seconds plus <=5 seconds cleanup,
four-CPU affinity and thread-pool limits, GPU visibility disabled, Windows Job
containment and descendant cleanup. Nonrefundable reservations are 125 seconds
per case: pilot 125 + full 1,500 = 1,625 seconds. At most 175 seconds remain
unreserved; review time can exhaust the allowance. Capacity is checked before
creation, before full execution and before each worker. No reset or extension
is available. A separate new authorization/design is needed if review takes
too long. RAM is monitored, not OS-capped; peak Job commit bytes include the
process tree and are not equivalent to peak resident RAM. Unexpected OS cleanup
failure stops execution rather than promising an absolute cleanup guarantee.

Per-case evidence records raw and zero-clipped MAE/RMSE/signed error/RUL bands,
clipping counts, fit/worker runtime, memory, thread pools and process cleanup.
Full summaries pool 80 endpoints, record fold mean/sample SD and compare with
stored RF48 results. No histories, predictions per engine or model binaries
are saved. Configuration, code/runtime, data, manifest, reference and claim
hashes bind evidence. Mutable budget/lock state must not be committed.

These reused development folds were previously examined; results are descriptive,
not independent generalization estimates. No automatic ranking or model promotion
occurs. Protected V1/backup/registry integrity also requires external before/after
inventory checks at execution approval; this runner does not traverse those roots.
