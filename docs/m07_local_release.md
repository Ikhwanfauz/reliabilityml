# M07 Local Reproducible Release — Operator Runbook

ReliabilityML V2 runs as a private localhost container. No cloud deployment,
no public tunnel, no externally exposed API. The container binds to
`127.0.0.1:8000` only.

## Prerequisites

- Docker available on the host
- The dedicated `reliabilityml` conda environment (or any Python 3.11)
- The approved RF48 model export at `local_models/v2` (gitignored, not in repo)
- An operator-provisioned host directory for V2 SQLite storage, outside this
  repository, outside `C:\Users\ikhwa\ReliabilityML` (V1), outside MLflow and
  outside `evidence/`

## 1. Provision storage and API key

Provision a host directory for the V2 SQLite database. The parent directory
must already exist; the `events.sqlite3` file is created inside it on first
startup.

Generate an operator API key (captured into the environment, not displayed):

```powershell
$env:RELIABILITYML_API_KEY = (& "C:\Users\ikhwa\miniconda3\envs\reliabilityml\python.exe" -c "import secrets; print(secrets.token_urlsafe(32))").Trim()
```

Do not echo, paste, URL-encode, commit, or log the key.

## 2. Configure environment

Copy `.env.example` to `.env` and fill in the three values:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:
- `RELIABILITYML_API_KEY` — the generated key from step 1
- `RELIABILITYML_V2_DB_HOST_DIR` — absolute path to the provisioned host directory
- `RELIABILITYML_MODEL_HOST_DIR` — absolute path to `local_models/v2`

Never commit `.env`. It is gitignored.

## 3. Build

```powershell
docker compose build
```

This builds the `Dockerfile` image: installs V2 source at `/app/src`, sets
`PYTHONPATH=/app/src`, runs as non-root UID/GID 10001, binds to `127.0.0.1`,
port 8000.

## 4. Startup

```powershell
docker compose up -d
```

The container:
- Mounts `local_models/v2` read-only at `/app/model`
- Sets `RELIABILITYML_MODEL_URI=/app/model`
- Sets `RELIABILITYML_V2_DB=/var/lib/reliabilityml-v2/events.sqlite3`
- Persists SQLite data in the named Docker volume `reliabilityml-v2-data`,
  which survives container recreation/replacement
- Reads `RELIABILITYML_API_KEY` from the parent environment via `.env`

Startup fails closed if the key or storage path is missing or invalid.

## 5. Shutdown

```powershell
docker compose down
```

The named volume and its SQLite data persist. To remove data too:
`docker compose down -v` (destructive).

## 6. API-key provisioning (no key in logs)

The key is supplied through `.env`, never inline on the command line, never
in a URL, never in request logs. Request logs contain generated request IDs,
status codes and error categories only. Rotate by generating a new key,
updating `.env`, and restarting the container; authorized clients must use
the new key.

## 7. Model URI and V2 database configuration

- `RELIABILITYML_MODEL_URI=/app/model` — read-only mounted RF48 export
- `RELIABILITYML_V2_DB=/var/lib/reliabilityml-v2/events.sqlite3` — dedicated
  V2 SQLite storage, schema 2, DELETE journal, `synchronous=FULL`
- Storage is outside the project and outside V1/historical stores, enforced
  by `config.validate_v2_db_path()`

## 8. Persistent volume ownership and permissions

The image creates `/var/lib/reliabilityml-v2` at mode `0700` owned by
UID/GID 10001. The named Docker volume `reliabilityml-v2-data` persists the
SQLite file across container replacement. The operator is responsible for
host-side volume permissions if accessing the volume from outside the
container. Do not mount additional storage over the database path.

## 9. Authenticated readiness verification

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ready -Headers @{"X-API-Key" = $env:RELIABILITYML_API_KEY}
```

Returns `{"status": "ready"}` only when the trusted model loads and V2
storage initializes. Unauthenticated requests receive `401`. Missing or
invalid configuration returns `503`.

The public `/health` endpoint returns `{"status": "ok"}` without
authentication (liveness only, not readiness).

## 10. Authenticated prediction

```powershell
$payload = @{
  engine_id = 1
  history = @(
    @{ cycle = 1; setting_1 = 0.0; setting_2 = 0.0; sensors = @{} }
  )
}
$payload.history[0].sensors = @{ sensor_1 = 0.0; sensor_2 = 0.0; ... }  # all 15 sensors

Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body ($payload | ConvertTo-Json) -Headers @{"X-API-Key" = $env:RELIABILITYML_API_KEY}
```

Unauthenticated `/predict` returns `401`.

## 11. Prediction-event persistence across container restart

Successful predictions commit an event to the V2 SQLite database in the
named volume. Recreate the container (`docker compose down && docker compose
up -d`) and verify events remain queryable via
`GET /dashboard/events` (authenticated) or direct SQLite reads from the
volume.

## 12. SQLite backup/restore

Backup (online snapshot, read-only source, SHA-256 verified):

```powershell
docker compose exec api python -m reliabilityml.storage_recovery backup --source /var/lib/reliabilityml-v2/events.sqlite3 --destination /var/lib/reliabilityml-v2/backup-$(Get-Date -Format "yyyyMMdd-HHmmss").sqlite3
```

Restore into a new file (never overwrites destination, requires recorded
SHA-256):

```powershell
docker compose exec api python -m reliabilityml.storage_recovery restore --source /var/lib/reliabilityml-v2/backup-....sqlite3 --destination /var/lib/reliabilityml-v2/restored.sqlite3 --expected-sha256 <recorded-checksum>
```

Backup/restore CLI prints a JSON result with record count, application ID,
schema version and SHA-256 checksum.

## 13. Troubleshooting and recovery

| Symptom | Likely cause | Action |
|---------|-------------|--------|
| Container exits immediately | Missing/invalid `RELIABILITYML_API_KEY` or `RELIABILITYML_V2_DB` | Check `.env`; `docker compose logs api` |
| `/ready` returns 503 | Model URI wrong or storage path invalid | Verify `/app/model` mount and storage directory |
| `/predict` returns 401 | Wrong or missing API key | Verify key matches `.env`; exactly one `X-API-Key` header |
| `/predict` returns 503 | SQLite storage unavailable | Check volume mount and directory permissions |
| Data lost after restart | Named volume not used | Confirm `reliabilityml-v2-data` volume in `docker-compose.yml` |
| Import resolves to V1 code | `PYTHONPATH` not set to `/app/src` | Confirm compose `environment.PYTHONPATH=/app/src` |

## 14. Verification checklist

- [ ] `docker compose build` succeeds
- [ ] `docker compose up -d` starts the container
- [ ] `GET /health` → 200 `{"status": "ok"}` (no key)
- [ ] `GET /ready` → 200 `{"status": "ready"}` (with key)
- [ ] `POST /predict` without key → 401
- [ ] `POST /predict` with key → 200, RF48 prediction matches baseline
- [ ] Events persist across `docker compose down` / `up -d`
- [ ] `docker compose exec api python -m reliabilityml.storage_recovery backup` succeeds
- [ ] `restore` into new file with recorded SHA-256 succeeds
- [ ] `import reliabilityml` from clean env with `PYTHONPATH` set to v2/src resolves to V2

## 15. What is NOT in this release

No cloud deployment, no public endpoint, no TLS termination, no multi-user
authentication, no rate limiting, no automatic retention or deletion, no
backup scheduling. The model is not retrained or promoted. V1 assets and
historical evidence are untouched.
