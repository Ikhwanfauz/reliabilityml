# M04 Private Service and Storage Contract

This supersedes the historical unauthenticated/optional-monitoring serving
examples. It is a single-organization, single-instance local service, not a
tenant system. RF48 prediction calculations, response rounding and trusted
artifact validation are unchanged. No new public data or administration routes
are provided. Backup/restore is deferred to Batch 2.

## Configuration and Secrets

Required settings:

- `RELIABILITYML_API_KEY`: operator-generated random URL-safe key, 32-256 ASCII
  letters, digits, underscore or hyphen. Use at least 32 random bytes; the
  format check alone cannot prove entropy. One configured key grants access
  to the existing private routes, not filesystem administration privileges.
- `RELIABILITYML_V2_DB`: absolute, non-symlink path to a dedicated new SQLite
  file under an existing operator-provisioned local directory. No network
  shares, relative paths, hardlinks, project/V1 directories, model artifact
  stores or historical database names. The database filename may be new;
  the parent must already exist. No fallback to `RELIABILITYML_MONITORING_DB`.
- `RELIABILITYML_MODEL_URI`: unchanged approved RF48 export configuration.
  Prefer the read-only V1 export path; do not register or train another model.

Run under a dedicated OS account. Restrict the storage directory to that
account and the operator (Windows ACLs; Unix directory mode 0700). Keep model
artifacts read-only and separate. SQLite connections inherit that account's
access; database schema ownership is also marked and verified. Python does
not provision Windows ACLs. Do not place the database inside this repository,
the V1 repository, evidence, MLflow or export directories.

PowerShell setup, with a new external storage directory provisioned and ACLs
restricted by the operator beforehand:

```powershell
$python = "C:\Users\ikhwa\miniconda3\envs\reliabilityml\python.exe"
$env:PYTHONPATH = "$PWD\src"
$env:RELIABILITYML_V2_DB = "$env:LOCALAPPDATA\ReliabilityML-v2-private\events.sqlite3"
$env:RELIABILITYML_MODEL_URI = "C:\Users\ikhwa\ReliabilityML\local_models\v2"
$env:RELIABILITYML_API_KEY = (& $python -c "import secrets; print(secrets.token_urlsafe(32))").Trim()
& $python -B -m uvicorn reliabilityml.api:app --host 127.0.0.1 --port 8000
```

The generator output is captured into the environment, not displayed. Do not
echo keys, paste real keys into source/commands, place them in URLs, commit
them, or enable request-header/body tracing. Startup rejects missing/invalid
key or storage-path configuration. Configuration is checked on private
requests as well. Rotate by provisioning a new random key through the service
environment and restarting the service and authorized clients; the old key
then stops working. Use the same securely provisioned key in the client:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ready -Headers @{"X-API-Key" = $env:RELIABILITYML_API_KEY}
```

`scripts/smoke_api.py` and `scripts/replay_monitoring.py` now send this header;
the replay script writes the mandatory V2 store and must not target V1 data
storage. Historical drift/replay instructions are not authorization to open
or migrate V1 databases. No dotenv loader or new secret-management framework
was added. Environment/secret files and SQLite files are excluded from Docker
build contexts; `.env*` is excluded from Git.

## Route Policy

- Only **GET `/health`** is anonymous and returns liveness, not readiness or
  a persistence guarantee. A missing startup configuration prevents normal
  Uvicorn startup even though the health handler itself is independent.
- `/ready`, `/predict` and all other requests require exactly one `X-API-Key`
  header. Missing, invalid, malformed or duplicate keys receive generic `401`.
  Credentials are compared server-side with `secrets.compare_digest`.
- Caller `Authorization`, role, user, owner and engine-ID assertions confer
  no access. Engine IDs remain observation identifiers, not tenant ownership.
- `/docs`, `/redoc` and `/openapi.json` are disabled (unauthenticated requests
  get `401`; authenticated requests get `404`). No storage HTTP route exists.
- Authentication precedes body parsing, model loading and database writes.
  Request logs contain generated IDs/status/categories, not credentials.
- Authenticated `/ready` loads the trusted model and initializes/verifies
  the dedicated store. It fails `503` if persistence is unavailable.

## Mandatory Durability and Migrations

Prediction success (`200`) requires a committed event. Failure returns generic
`503` without a prediction result; it is no longer best-effort monitoring.
Invalid configuration also fails `503`. A lost response after commit can leave
an event despite client uncertainty; retries may create duplicates. Exactly-once
delivery/idempotency is not promised.

Storage uses per-operation, explicitly closed connections, a one-second lock
timeout, DELETE journaling and `synchronous=FULL`. An explicit `BEGIN IMMEDIATE`
transaction initializes an empty version-0 database with application ID
`0x524D4C32` and schema version 1, or verifies an existing owned version-1 schema.
Schema/version/ownership mismatch, unexpected objects and WAL databases are
refused without automatic conversion. **Unowned historical tables are never
adopted or migrated.** Future changes require an explicit reviewed migration.
Initialization and event insertion roll back together if insertion/commit fails.

Persisted fields remain timestamp, engine/cycle, rounded prediction, configured
model URI and the 17 endpoint inputs. Do not change model configuration in a
running process: the model cache remains fixed until restart. There is no
automatic deletion or retention job; the operator must monitor storage growth.
FULL synchronization relies on local filesystem/hardware guarantees and is
not a backup or an availability guarantee.

## Container Boundary

Both Dockerfiles default to loopback and UID/GID 10001. They include the pinned
trust manifest and use `/app/src` so trusted-loader metadata resolves to the
packaged configuration. The image's storage directory is mode 0700 and owned
by UID/GID 10001. **The container writable layer is not durable deployment
storage.** Mount an operator-owned persistent directory there; do not deploy
without that mount. Recreated-container persistence is not verified in Batch 1.

To deliberately allow Docker forwarding, override the in-container bind but
publish only host loopback. Set the key in the parent environment, never inline:

```powershell
docker run --rm -p 127.0.0.1:8000:8000 --env RELIABILITYML_API_KEY --env RELIABILITYML_MODEL_URI=/app/model --mount "type=bind,source=C:\Users\ikhwa\ReliabilityML\local_models\v2,target=/app/model,readonly" --mount "type=bind,source=C:\operator-owned-v2-storage,target=/var/lib/reliabilityml-v2" reliabilityml-api:private python -m uvicorn reliabilityml.api:app --host 0.0.0.0 --port 8000
```

The operator must build the named image separately and provision compatible
mount permissions. No image build/deployment or cloud action is implied here.
Do not expose plain HTTP keys beyond loopback. Nonlocal use requires an approved
TLS termination/private-network boundary and secure key delivery. Docker
administrators and the host operator remain trusted; a shared key is not
multi-user accountability or a rate limiter.

## Focused Verification

Use the existing environment with disposable external scratch databases:

```powershell
& $python -B -m pytest -q tests/test_private_service.py tests/test_storage_contract.py tests/test_monitoring.py tests/test_api.py tests/test_api_hardening.py tests/test_config.py tests/test_model_runtime.py tests/test_serving_trust.py tests/test_serving_parity.py
```

Artifact parity remains opt-in using the existing parity asset environment
variables; only test scratch databases are initialized/migrated. Historical
evidence, V1 databases and registry state must remain untouched. No backup,
restore, retention deletion or real-store migration is part of Batch 1.

## Batch 1 Verification

On 2026-12-22 at HEAD `a001cfa`, the targeted private-service, storage,
monitoring, API hardening, configuration, model runtime/trust, inference and
artifact-parity suite completed with **194 passed, 1 skipped in 29.94 seconds**,
with affinity limited to four logical CPUs. The skipped symlink test requires
Windows symlink privileges; hardlink/path rejection tests passed.

Coverage includes missing/malformed/duplicate/forged/revoked credentials,
authentication before body parsing or writes, sanitized configuration/storage
errors, versioned initialization/idempotence, refusal of unowned and altered
schemas, transaction rollback on DDL/insert/commit failures, explicit connection
closure, and bounded lock failures. Database tests used disposable storage.

Real RF48 parity passed for 15 prefixes: maximum feature difference **0**,
maximum raw prediction difference **5.6843418860808015e-14 cycles** (limit
`1e-10`), and maximum API rounding difference **0.004610423301443234 cycles**
(limit `0.005 + 1e-10`). Original export and raw-data hashes matched before
and after. No real V1 or MLflow databases were migrated or written.

Container bind/user/manifest defaults were checked statically only. No image
build, host ACL provisioning, container recreation, TLS deployment or
backup/restore verification was performed. Durable mounting/OS permissions
remain operator responsibilities; recovery verification remains Batch 2.

## Batch 2 Follow-Up

The separate [operator recovery procedure](m04_recovery.md) documents the
online-backup/new-destination-restore additions. It does not change Batch 1
authentication, mandatory recording or the historical verification above.

## M05 Dashboard Integration

The approved private dashboard adds exactly three anonymous GET resources:
`/dashboard`, `/dashboard/app.js` and `/dashboard/style.css`. They contain no
private data or embedded credentials. This is the explicit M05 exception to
the original health-only anonymous policy; other methods/paths remain private.
All responses are `no-store`, `no-referrer`, `nosniff` and frame-denied, with a
same-origin-only content security policy. No remote libraries/CDNs are used.

Authenticated reads are `/dashboard/engines`, `/dashboard/engines/{engine_id}`
and `/dashboard/events`. The first two use only the explicitly configured
absolute `RELIABILITYML_FD001_TEST_PATH` pointing to `test_FD001.txt`, checking
its pinned hash and strict schema on each request. No source-directory scan,
training histories, RUL labels or fallback path is exposed. Source reads are
capped at 8 MiB; observed prefixes at 303 rows and the configured inference
history limit. Catalogue pages are capped at 100 engines.

Event reads use an explicitly closed read-only/query-only SQLite connection,
ownership/schema checks, keyset pagination (at most 100 rows) and a one-second
query/lock budget. They do not initialize storage, create indexes, run model
inference or write events. Filtering a large unindexed event table can hit the
read budget and return `503`. Paths/raw model URIs and full endpoint inputs are
not exposed; unknown historical provenance is labeled, not inferred.

The browser key is only in memory and sent in `X-API-Key`, never URLs, cookies
or browser storage. Lock aborts requests and invalidates callbacks before
clearing private views. Browser extensions, developer tools and an operator's
password manager remain outside application control. Nonlocal use still
requires an approved TLS/private-network boundary; this is not a public demo.

## M06 Event Provenance Follow-Up

New writes use owned storage schema 2, adding nullable `provenance_json`.
An exact, owned schema-1 V2 database is migrated only by the existing writer
transaction; migration and insert/commit failures roll back together. Original
V1, unowned or altered databases remain refused. Read-only event/monitoring
views and backup/restore accept exact owned schemas 1 and 2 without migration.
No real database migration was performed during M06 development or replay.

Provenance schema 2 binds events to the actual object returned by the trusted
cached loader: canonical name/version, model/run IDs and approved artifact
SHA-256. It does not obtain that identity from the currently configured URI.
Changing the environment without clearing/restarting the model cache therefore
cannot relabel the cached estimator. The URI column remains for compatibility.
Legacy/null or invalid provenance is explicitly unverified and excluded from
eligible monitoring counts, even when its URI names the champion. New verified
events from a local export or alias no longer fail literal URI filtering.

Operator-only `RELIABILITYML_MONITORING_RUN_ID` and optional
`RELIABILITYML_MONITORING_SOURCE_SHA256` label controlled replays. The latter
must be the approved FD001 test hash and requires a run ID. These are source
declarations, not proof that caller observations came from that source; the
isolated replay verifies every committed endpoint input against its generated
payload before accepting its cohort. Browsers cannot set server provenance.
The ordinary production dashboard still has no verified healthy reference and
must not infer one from official-test endpoints, replay or an early-life proxy.
