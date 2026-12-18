# Bounded FD001 champion replay

This runner reproduces previously examined, descriptive official-test metrics.
It makes no independent holdout, model improvement or generalization claim.
The champion was trained on all 100 FD001 training engines; the 20-engine
development assessment is explicitly unavailable without an eligible model
that excluded those engines. No development or CV scores are calculated.

## Trust and validation

`configs/evaluation/fd001-champion-export.json` pins all eight existing export
file hashes, model/run identities and restricted skops trusted types. Those
hashes were compared with the M00-B preservation manifest before use. The
payload hash is additionally anchored in runner source. Alternate models,
extra files, altered metadata, unexpected serialized types, different feature
order/count or any estimator other than the exact RandomForestRegressor class
are rejected. No registry URI, MLflow model loader or arbitrary model code is
used. The original export is only read; the child deserializes a verified
disposable copy that is removed after all job members have exited.

Before loading, the worker checks all frozen manifest checksums, schema
versions, normalized source hashes and recorded Python/NumPy/pandas/sklearn
versions. It verifies all three FD001 byte hashes, schemas, counts and exact
uncapped target definitions, and replays the original split/fold/endpoint
algorithms to compare all frozen memberships and keys. A self-consistently
rehashed but changed split/endpoint/target is still rejected. Input hashes
are checked again after evaluation. This does not authenticate the original
NASA download chain, which remains a documented inherited limitation.

Only the 100 official test engines' frozen endpoints are scored. Inputs are
whitelisted and truncated per engine, then processed by the unchanged
48-feature builder. Schema/signature checks precede prediction. Schema
verification reads official label shape/values but never passes them into
features or model decisions. Scoring labels are separately loaded/aligned
after predictions. The recorded V1 evaluation convention clips predictions
at zero; metrics otherwise use the Batch 1 implementation. Predictions are
not rounded before scoring. The historical 20.58/28.96 values are rounded
references; full-precision metrics and differences are recorded honestly.

## Compute and cleanup

The Windows-only supervisor uses `CreateProcessW(CREATE_SUSPENDED)` and assigns
the child to a Job Object before resuming its primary thread. Job assignment
failure terminates the suspended worker and fails closed. No uncontained
fallback is offered. Kill-on-close and no breakaway are configured; remaining
descendants are terminated on normal exit as well as timeout/error. The
supervisor verifies zero active job processes before publishing evidence.
Windows may count a console host helper as an additional job process.

The deadline is **600 seconds** of worker/supervisor-launch wall time, with a
separate bounded five-second cleanup allowance. Tests use short synthetic
timeouts rather than waiting ten minutes. CPU affinity restricts the job to
at most four available logical CPUs. Native-library environment settings and
`threadpoolctl` limit each computational pool to four threads; RF `n_jobs=4`
is changed only in memory as an execution control. Learned model parameters
and artifacts remain unchanged. Runtime pool/affinity checks are recorded.
This is not a claim that Python/OS helper thread count never exceeds four.

Peak memory is the OS-maintained Job Object **peak committed bytes**, covering
job members, not RSS. It is **monitoring-only**: no process/job memory-cap flags
are set and no enforced memory limit is claimed. A safe 16 MiB synthetic
allocation verifies that the counter reports memory. Tests also prove cleanup
of a sleeping descendant on both timeout and early parent exit, rejection of
failed job assignment before worker execution, and failure exit handling.
These mechanisms follow the Microsoft documentation for
[Job Objects](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects),
[process creation](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-createprocessw)
and [peak job memory](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information).

This is resource/process containment for a **trusted** export, not a filesystem
or network security sandbox for hostile code. Parent processes outside the
job are not subject to its CPU/memory accounting. No cross-platform guarantee
is made; Windows controls must be available or the run stops.

## Run and evidence

Use the existing environment with `src` on `PYTHONPATH`, and approved local
read-only inputs. No installation, training or registry modification occurs:

```powershell
python -B scripts/evaluate_frozen_fd001.py --raw-dir $env:FD001_RAW_DIR --model-dir $env:FD001_TRUSTED_EXPORT
```

Outputs are restricted to `evidence/m02-a-batch2`. Temporary model/cache files
live there and are removed after containment cleanup. `evaluation.json` holds
aggregate metrics, band counts, model/artifact hashes, manifest and runtime
versions, source hashes, endpoint identity, resource counters and limitations.
It contains no absolute machine paths, raw histories, individual labels or
credentials. Existing evidence is never silently overwritten. Additional runs
require an explicitly reviewed new evidence version/location in source; the
current command is deliberately single-output and bounded.

Input hashes and endpoint choices are exact. Parallel RF reduction order can
cause floating-point roundoff in full-precision metrics; comparison to the
historical rounded references uses two decimal places. Wall time, CPU time,
peak memory and process accounting naturally vary by run/machine.
Tests and protected-asset checks are summarized separately in `verification.json`.
The API, feature code, frozen Batch 1 artifacts and training code are unchanged.
