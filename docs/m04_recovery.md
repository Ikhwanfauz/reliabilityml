# M04 Operator Backup and Recovery

These are operator-only local commands, not HTTP administration routes.
Private API authentication, RF48 calculations and mandatory event commits are
unchanged. Use the existing environment; no installations are needed.

## Storage and Access Rules

Reuse the [V2 storage contract](m04_private_service.md). Sources must already
be owned schema-version-1 databases (`application_id=0x524D4C32`), not V1 or
MLflow databases. Both source and destination paths undergo the same external
directory, symlink/hardlink and model-store protections as the private service.
The operator must provision local directories and restrictive OS permissions.

Backup uses SQLite's **online backup API**, opening its source read-only.
A stable read transaction keeps validation/counting and copying consistent;
with DELETE journaling, writer commits can briefly wait for that transaction.
This is not a promise of zero-impact backups. The default operation deadline is
five seconds with bounded lock waits; `--timeout` may be set up to 120 seconds.

Every destination must be new. Existing files, journal sidecars, the source
path and the configured active V2 path are refused. There is no overwrite flag.
Outputs are created exclusively with mode 0600 on Unix; Windows protection
depends on inherited operator-provisioned ACLs. A normal failure removes only
the new partial output owned by that operation. Abrupt termination/power loss
can leave partial files: never accept a file without a successful receipt.

## Backup

First provision a protected backup directory outside both repositories,
artifact stores and evidence. Keep backups on separate durable storage when
requiring protection from device failure; same-device snapshots are insufficient.
In PowerShell, with the existing V2 database configured:

```powershell
$python = "C:\Users\ikhwa\miniconda3\envs\reliabilityml\python.exe"
$env:PYTHONPATH = "$PWD\src"
$snapshot = "C:\operator-v2-backups\events-" + (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssfffffffZ") + ".sqlite3"
$receipt = (& $python -B -m reliabilityml.storage_recovery backup --source $env:RELIABILITYML_V2_DB --destination $snapshot | ConvertFrom-Json)
if ($LASTEXITCODE -ne 0) { throw "Backup failed; do not use its output" }
```

Record the snapshot's name, UTC time and returned SHA-256, record count,
application ID and schema version in a protected operator receipt. Preserve
the digest independently from the backup. No API key is needed by this local
operator command and no secret should be placed in the receipt.

Both source and output are checked for SQLite integrity, journal mode, exact
schema and ownership/version. Output count must equal the source snapshot
count. Later source commits intentionally are not part of that snapshot.

## Restore and Activation

Choose a new filename in an operator-provisioned recovery directory. Use the
digest recorded when the backup was accepted, not a new digest of an unknown
or suspect file:

```powershell
& $python -B -m reliabilityml.storage_recovery restore --source $snapshot --destination "C:\operator-owned-v2-storage\recovered-new.sqlite3" --expected-sha256 $receipt.sha256
if ($LASTEXITCODE -ne 0) { throw "Restore failed; do not activate its output" }
```

Restore validates the recorded digest before and after copying, SQLite
integrity, exact schema, ownership/version and record count. It uses the
backup API again; it never copies a live database file directly, migrates
unknown storage or changes the active configuration. A digest detects changes
relative to the trusted receipt; it is not a signature or protection against
an attacker who can replace both backup and receipt.

Activation requires separate operator control: stop the single service,
record its old path, set `RELIABILITYML_V2_DB` to the accepted restored path,
restart, and check authenticated `/ready` and a prediction commit. Keep the
old database untouched for review/rollback. Do not rename restored data over
the live database or point serving at a file still being copied. No automated
activation, rollback merge, replay or deduplication is provided.

## Retention and Recovery Limits

- Retain all events and accepted snapshots by default. No automatic deletion,
  rotation or overwrite exists. Manual pruning requires an approved operator
  retention decision; no retention duration was supplied by the CEO.
- Take a protected snapshot before planned storage changes and on an
  operator-approved schedule. Monitor free space. RPO is bounded by the age
  of the last accepted snapshot; there is no approved production RPO/RTO SLA.
- Recovery cannot include commits after the snapshot. Local rehearsal timing
  does not establish production recovery time or survive-device-failure claims.
- Protect backup/receipt directories as private sensor/prediction data.
  Provisioning ACLs, external durable media, scheduling, TLS and host access
  remain operator responsibilities. There is no new encryption framework.
- SQLite FULL synchronization depends on local filesystem/hardware behavior.
  Power-cut recovery, container recreation and real deployment recovery were
  not exercised. This procedure does not back up MLflow or RF48 artifacts.

## Disposable Verification

Focused tests use only scratch databases:

```powershell
& $python -B -m pytest -q tests/test_storage_recovery.py tests/test_storage_contract.py tests/test_monitoring.py
```

With separate authorization, run the bounded rehearsal:

```powershell
& $python -B scripts/rehearse_storage_recovery.py --model-dir "C:\Users\ikhwa\ReliabilityML\local_models\v2" --raw-dir "C:\Users\ikhwa\ReliabilityML\data\raw" --execute-authorized
```

The existing Windows Job Object supervisor caps execution at four logical
CPUs and 120 seconds, monitors RAM and cleans up child processes. The worker
uses a **synthetic prediction model**, authenticated in-process FastAPI clients
and temporary databases. It checks close/reopen and a new application lifespan,
not a real deployment or power-cycle. It hashes the original export/data,
registry/sidecars and historical evidence before/after without opening any
original database. Generated databases and result files are deleted afterward.

## Measured Batch 2 Result

On 2026-12-22, resuming the saved Batch 2 module at baseline HEAD `a001cfa`:

- No previous Python/test process remained active; the interrupted test-writing
  agent was cancelled. No completed recovery test/rehearsal result existed.
- Focused suite: **79 passed in 6.83 seconds**. It includes online consistency
  during a concurrent writer, row/metadata/integrity parity, corrupt/incompatible
  source refusal, digest mismatch, exclusive destination protection, real locked
  source/destination cases, injected permission/copy failures and cleanup.
- Exactly one bounded disposable rehearsal: **PASS**. Two committed API events
  survived close/reopen and a new application lifespan. Three events were backed
  up; the live store later held four. Restore recovered the snapshot's exact
  three rows into a new file without changing the live store. A post-recovery
  authenticated prediction increased the restored count to four; backup stayed
  at three. Unknown callers received `401` without creating a database.
- Backup **0.015 seconds**, restore **0.031 seconds**; worker **1.875 seconds**,
  supervised wall time **11.468 seconds**, below the 120-second deadline.
  Four logical CPUs; peak job committed memory **207,507,456 bytes**; zero
  active child processes after cleanup. Temporary stores/results were deleted.
- Original export/raw-data hashes and registry/sidecars were unchanged, as were
  all **100 historical evidence files**. Registry SHA-256 remained
  `c6433d5e2fd7682098364ff22e5b7d8d1796779a5e99a1fb67894bbfffb855aa`.

No production database operation, model training, new dependency, cloud action,
Git staging/commit or full regression occurred. The restart was a simulated
application-lifespan restart, not a power-cycle or real deployment recovery.
