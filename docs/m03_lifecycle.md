# M03 Local Lifecycle Rehearsal

RF48 version 2 remains the approved serving champion. Batch 1's pinned
export hashes, metadata, signature and skops types remain the trust boundary.
No live registry is opened by this rehearsal and no alias is changed.

## Boundaries

The rehearsal copies the existing trusted export into disposable `slot-a`
and `slot-b` directories. Both have the **same model/version/run/hash**;
only deployment identity and local export path differ. This demonstrates
controlled activation, actual serving-cache refresh, prediction verification
and rollback, not promotion of a different trained estimator. Historical
version 1 is not an approved rollback candidate. No new candidate is approved.

Each switch requires an explicit assertion of the complete target identity.
The gate is an operator approval assertion, not authentication. After a
successful switch, temporary `registry.json` records active and previous
identities. A load, verification or publication failure restores and verifies
the previous deployment. If recovery fails, the rehearsal process removes
its model URI and clears its cache, disabling serving in that process.
The temporary registry is single-process only, not a production transaction
or concurrent registry implementation. Run only in a fresh isolated process.

Three FD001 test-engine prefixes (engines 1, 20, 100 through cycle 31) are
compared with the unchanged trusted source predictions at every activation.
The absolute tolerance is `1e-10` cycles. Features use full observed prefixes;
no training, labels, intervals or accuracy claims are involved.

## Reproduction

Use the existing `reliabilityml` Conda environment, without installing anything.
From the V2 workspace in PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\src"
& "C:\Users\ikhwa\miniconda3\envs\reliabilityml\python.exe" -B -m pytest -q tests/test_lifecycle_rehearsal.py
& "C:\Users\ikhwa\miniconda3\envs\reliabilityml\python.exe" -B scripts/rehearse_lifecycle.py --model-dir "C:\Users\ikhwa\ReliabilityML\local_models\v2" --raw-dir "C:\Users\ikhwa\ReliabilityML\data\raw" --execute-authorized
```

The execution flag requires separate CEO authorization. The launcher reuses
the existing Windows Job Object supervisor: four-CPU affinity, thread-pool
limits, 120-second deadline and process-tree cleanup. RAM is monitored only.
It prints JSON to stdout; generated exports, registry and result files exist
only in temporary directories, deleted on normal completion. The original
export, all three FD001 files and original `mlflow.db` plus existing WAL/SHM
sidecars are hashed before and after; no original registry client is opened.
Concurrent writes by another process invalidate the integrity check.

## Integration Decisions

- RF48 version 2 stays the approved serving champion; FD003 LSTM32 is not promoted.
- Explanation remains offline, descriptive prediction-instability sensitivity.
- Uncertainty remains **NOT CALIBRATED**: no untouched, model-unseen calibration
  and assessment partitions have been established; no intervals are exposed.
- IsolationForest remains exploratory, without fault-diagnosis claims or
  automatic serving integration. No relationship to RUL errors is established.

Exit evidence is the focused test output and bounded rehearsal stdout,
including the A -> B -> A identities, prediction differences and integrity
checks. This does not authorize a real registry transition or cloud deployment.

## Measured Batch 2 Result

On 2026-12-22 at baseline HEAD `972a111` with Batch 1 working-tree changes:

- Focused lifecycle tests: **20 passed in 6.49 seconds**; synthetic exports,
  real serving-cache behavior, approval/corruption rejection, failed activation
  recovery, and recovery-failure shutdown. No real registry accessed by tests.
- One isolated real-export rehearsal: **PASS**, `slot-a -> slot-b -> slot-a`.
  Each slot retained `ReliabilityML-FD001-RUL` version 2, model ID
  `m-a1b25acf5e3b414c87b28db2e7d068d7`, run ID
  `76f8cec63df847fd9dd0889f2253f5c2`, and SHA-256
  `437d2c985cfb9abaac766f9090c5edda622efedf542ce5efb82b8effd2faf661`.
- Previous identity was captured on each switch; three distinct loaded
  model objects demonstrated cache refresh. Final active identity equaled
  the initial identity. Maximum prediction difference: **0 cycles**, for
  all three prefixes at every activation (tolerance `1e-10`).
- Rehearsal work: **9.797 seconds**; supervised wall time **19.984 seconds**,
  below the 120-second deadline. Affinity mask 15 (four logical CPUs), peak
  job committed memory **394,006,528 bytes**, zero active processes after cleanup.
- Source export, all FD001 raw files and original registry/sidecar integrity
  were unchanged. Original registry SHA-256:
  `c6433d5e2fd7682098364ff22e5b7d8d1796779a5e99a1fb67894bbfffb855aa`.
  Temporary exports, registry and supervisor result were deleted.

Remaining disposition: CEO/JEXSS acceptance of this same-model deployment
rehearsal and the integration decisions. No different-model promotion or
production registry transition was attempted or implied.
