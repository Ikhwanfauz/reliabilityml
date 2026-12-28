# ReliabilityML V2

Remaining Useful Life (RUL) forecasting for simulated turbofan engines, built on NASA C-MAPSS FD001 data.

ReliabilityML V2 is a private, local-first predictive maintenance service that estimates how many operating cycles remain before failure (RUL) from a window of observed engine sensor readings. It pairs a pinned, versioned Random Forest model (RF48) with an authenticated FastAPI inference service, schema-2 SQLite event storage, and bounded local monitoring — all containerized with Docker and verified against operator runbooks.

**Tech stack:** Python 3.11 · scikit-learn · XGBoost CPU · FastAPI · Uvicorn · MLflow (local tracking/registry) · SQLite · Docker · GitHub Actions · GitHub Pages (static showcase)

**Public static showcase:** https://ikhwanfauz.github.io/reliabilityml/ — a pre-rendered, recorded-results portfolio demo. It performs no live inference and hosts no backend or model.

---

## Project Preview

These project captures include historical development evidence and the V2 static showcase. The captions distinguish their scope; the API capture does not establish authenticated V2 execution.

![ReliabilityML V2 Overview — verified model metrics](docs/images/reliabilityml-v2-hero.png)

**Historical API prediction capture.** The image shows FD001 test engine 1 at observed cycle 31 returning 180.89 predicted RUL cycles. It is unchanged from the V1-era screenshot first committed at `3f333d35`; the server identity and authentication state of that capture are unverified. See the [Gate 1 QC note](docs/release_qc_gate1.md).

![Historical API prediction result showing 180.89 predicted RUL cycles](docs/images/api-prediction.png)

**MLflow model registry.** Version 2 uses 48 features and carries the `champion` alias.

![MLflow model registry showing the champion model](docs/images/mlflow-champion.png)

**Static portfolio showcase.** The GitHub Pages site at https://ikhwanfauz.github.io/reliabilityml/ renders recorded RF48 predictions, verified metrics, model identity, and a controlled normal-vs-shift monitoring replay. It is static: no API call, no backend, no model binary, and no database query happen on any page.

---

## Key Engineering Highlights

| Area | What was built and verified |
| --- | --- |
| ML experimentation | NASA C-MAPSS FD001 loaded and validated; causal sensor features engineered; models compared with engine-grouped validation; 48-feature Random Forest selected as champion and tracked in a local MLflow registry. |
| Authenticated API | FastAPI service on `127.0.0.1:8000`; `GET /health` anonymous (liveness only); `/ready` and `/predict` require a single `X-API-Key` compared with `secrets.compare_digest`; `/docs`, `/redoc`, `/openapi.json` disabled. |
| Storage | Mandatory dedicated V2 SQLite database (`RELIABILITYML_V2_DB`), schema 2, DELETE journaling, `synchronous=FULL`, `BEGIN IMMEDIATE` transactions, SHA-256-verified online backup/restore. Storage is outside the repository and outside V1/historical stores. |
| Monitoring | Versioned event provenance (schema 2 binds events to model identity + artifact SHA-256), controlled normal-vs-shift replay on FD001 test data, drift-style column-shift checks with a 1.0 reference-std threshold. Simulated only; not fault evidence. |
| Reproducible deployment | Docker Compose local release: non-root container (UID/GID 10001), loopback-only bind, read-only model mount, named volume for SQLite persistence, operator API key via `.env` (never committed). Full operator runbook in [docs/m07_local_release.md](docs/m07_local_release.md). |

---

### Software Engineering Perspective

Beyond model experimentation, ReliabilityML V2 demonstrates the engineering of a maintainable inference service: authenticated REST APIs, input validation, transactional event persistence, explicit failure handling, automated testing, and containerized deployment. The architecture separates ML development, private serving, persistent storage, and public presentation, making their responsibilities and operational boundaries clear.

---

## System Architecture

The diagram below separates the **private local serving boundary** (authenticated API + V2 storage + model export) from the **public static showcase boundary** (GitHub Pages, recorded results only, no live inference).

```mermaid
flowchart TD
    subgraph offline_dev["Offline ML development"]
        direction TB
        DATA["FD001 raw data<br/>data/raw/ (operator-downloaded, gitignored)"]
        TRAIN["Grouped training & comparison<br/>80/20 split · GroupKFold n_splits=3<br/>source code tracked in Git"]
        MLFLOW[("MLflow registry<br/>v2 champion · skops export<br/>mlflow.db runtime state, gitignored")]
        MODEL["RF48 export<br/>local_models/v2 (gitignored)"]
    end

    subgraph private_inference["Authenticated private inference (localhost:8000)"]
        direction TB
        API["FastAPI<br/>X-API-Key required<br/>GET /health · GET /ready · POST /predict"]
        DB[("Dedicated V2 SQLite<br/>schema 2 · event storage")]
        DASH_CLIENT["Dashboard client<br/>/dashboard · /dashboard/engines · /dashboard/events"]
    end

    subgraph public_showcase["Static GitHub Pages showcase"]
        direction TB
        SITE["site/ — index, explore, engineering<br/>Recorded results only<br/>No backend · No model · No live inference"]
        SNAPS["Recorded JSON snapshots<br/>site/data/demo_data.json<br/>site/data/demo_summary.json<br/>site/data/monitoring_replay.json"]
    end

    DATA -->|features & labels| TRAIN
    TRAIN --> MODEL
    MLFLOW -.-> MODEL
    MODEL --> API
    API --> DB
    DASH_CLIENT -->|authenticated GET| API
    SNAPS -->|renders| SITE

    style offline_dev fill:#eef6f2,stroke:#16666c,stroke-width:2px
    style private_inference fill:#f4efe7,stroke:#b54d29,stroke-width:2px
    style public_showcase fill:#fffefa,stroke:#56676a,stroke-width:2px,stroke-dasharray: 5 5
```

- Training and cross-validation keep all cycles of an engine within the same group. Inference uses only observed cycles from one engine to build its endpoint features.
- The champion is a Random Forest with 48 features (`min_samples_leaf=3`), registered as `ReliabilityML-FD001-RUL` version 2 with the `champion` alias.
- A separate manual Cloud Run CD trial deployed the existing version-2 model image to a private service, passed an authenticated prediction smoke test (180.89 cycles for test engine 1), then the service and repository were deleted and billing disabled. No cloud endpoint is active.

---

## ML Methodology & Results

All figures below are descriptive reproductions of previously examined results. They are **not** independent validation, and no statistical significance or confidence intervals are established. Official-test, grouped cross-validation, and all-rows validation metrics are never mixed.

### Data

- **Dataset:** NASA C-MAPSS FD001 — 100 training engines (run-to-failure) and 100 separate test engines (truncated, with a separate RUL answer vector). Train engine IDs and test engine IDs are separate namespaces.
- **Target:** uncapped RUL in operating cycles (`last recorded cycle − observation cycle`), not capped and not a failure probability.
- **Schema:** 26 columns — engine ID, cycle, 3 operating settings, 21 sensors. Raw files are operator-downloaded into `data/raw/` and excluded from Git. Checksums are recorded in [data/README.md](data/README.md).
- **Source:** https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data (original download chain not independently authenticated).

### Validation protocol

- Development uses an **engine-grouped** 80/20 split on the 100 training engines (80 train / 20 validation), with all cycles of an engine kept in one group.
- Model selection uses **grouped 3-fold cross-validation** (`GroupKFold`, n_splits=3) over the 80 development engines, one simulated endpoint per validation engine.
- **Official test:** each model is scored once on the final observed cycle of each of the 100 test engines, using the separate RUL answer vector. The official test was examined during earlier development, so official-test comparisons are descriptive, not an untouched final test.
- A common **30-cycle-window** subset enforces identical eligibility across compared models; short histories are excluded, not resampled.

### Feature engineering

- **33 features:** cycle, 2 operating settings, 15 current sensor readings, and their trailing five-cycle means (`mean_5`). Rolling features use only the current and earlier cycles of the same engine.
- **48 features (champion set):** the 33 features plus trailing five-cycle standard deviations (`std_5`) for the 15 selected sensors.
- **93 features:** adds rolling standard deviation, one-cycle lag, one-cycle change, and five-cycle trend per selected sensor to the 33 features.
- Features exclude labels and future-cycle values; preprocessing statistics are fit on training folds only.

### Models compared (grouped CV, 80 endpoints unless noted)

| Model | Configuration | CV MAE (cycles) | CV RMSE (cycles) | Source |
| --- | --- | ---: | ---: | --- |
| RF33 | Random Forest, 33 features | 25.02 | 35.38 | [evidence/m02-b-batch1-attempt-2/verification.json](evidence/m02-b-batch1-attempt-2/verification.json) |
| RF48 | Random Forest, 48 features, `min_samples_leaf=3` | 24.04 | 33.69 | [evidence/m02-b-batch2-v2-full/verification.json](evidence/m02-b-batch2-v2-full/verification.json) |
| RF93 | Random Forest, 93 features | 24.30 | 33.93 | [evidence/m02-b-batch1-attempt-2/verification.json](evidence/m02-b-batch1-attempt-2/verification.json) |
| Ridge33 | Ridge, fold-local StandardScaler, alpha 10, 33 features | 29.72 | 35.80 | [evidence/m02-b-batch1-attempt-2/verification.json](evidence/m02-b-batch1-attempt-2/verification.json) |
| RF48-D10 | RF48, `max_depth=10` | 24.23 | 33.89 | [evidence/m02-b-batch2-v2-full/verification.json](evidence/m02-b-batch2-v2-full/verification.json) |
| RF48-L8 | RF48, `min_samples_leaf=8` | 24.43 | 34.22 | [evidence/m02-b-batch2-v2-full/verification.json](evidence/m02-b-batch2-v2-full/verification.json) |
| RF48-MF07 | RF48, `max_features=0.7` | 24.77 | 35.29 | [evidence/m02-b-batch2-v2-full/verification.json](evidence/m02-b-batch2-v2-full/verification.json) |
| XGB48 | XGBoost CPU, 200 trees, depth 3, `learning_rate=0.05` | 24.72 | 34.06 | [evidence/m02-b-batch2-v2-full/verification.json](evidence/m02-b-batch2-v2-full/verification.json) |

- Additional RF48 variants (`max_depth=3` / `max_depth=5` XGBoost figures quoted in earlier notes) and a single TensorFlow LSTM configuration were evaluated under grouped CV; neither displaced RF48. Those figures have no accompanying results artifact in the repository and are not used for model selection.
- A V1 **constant median-RUL baseline** (104 cycles) scored MAE 50.82 and RMSE 59.87 across all validation rows on the grouped split. These all-rows scores are not endpoint scores and are not directly comparable to the table above.
- A V2 **33-feature Ridge** scored MAE 26.28 and RMSE 33.16 across all validation rows on the V1 grouped split. Also all-rows, not endpoint-comparable.

### Official test result — selected RF48 champion

The champion was trained on all 100 FD001 training engines and scored once on the official endpoint of each of the 100 test engines.

| Metric | Value (cycles) |
| --- | ---: |
| Test MAE | 20.58 |
| Test RMSE | 28.96 |
| Mean signed error (predicted − actual) | +11.08 (overestimates remaining life) |
| Endpoints | 100 |

- Source: [evidence/m02-a-batch2/evaluation.json](evidence/m02-a-batch2/evaluation.json) (matches the historical rounded reference 20.58 / 28.96 to two decimals).
- The official test had already been examined during earlier development; this is a descriptive reproduction, not independent validation.
- No development or out-of-fold scoring is available for the all-100-engines-trained champion: the 20-engine development assessment is explicitly unavailable without an eligible held-out model.

### Endpoint error analysis (grouped CV, RF48, 80 endpoints)

Pooled endpoint MAE was 24.04 cycles, stratified by actual RUL:

| Actual RUL band | Engines | MAE (cycles) | Note |
| --- | ---: | ---: | --- |
| 0–30 | 15 | 6.13 | Short remaining life |
| 31–100 | 39 | 21.80 | Mean signed error +13.82: model tends to overestimate |
| >100 | 26 | 37.74 | Long remaining life |

- These are cross-validation observations, not official test results or production monitoring. The mean score does not describe every engine.

### Model-selection rationale

RF48 (48 features, `min_samples_leaf=3`) recorded the lowest grouped-CV endpoint MAE among the compared settings and was selected as the champion. It was subsequently trained on all 100 training engines, registered as `ReliabilityML-FD001-RUL` version 2 with the `champion` alias, and exported to `local_models/v2` (gitignored, not shipped with the repository). Training run metadata records grouped CV endpoint MAE 24.13 and official test endpoint MAE 20.58.

---

## System Capabilities

- **Dashboard:** private shell at `/dashboard` (anonymous, no private data); authenticated reads `/dashboard/engines`, `/dashboard/engines/{engine_id}`, `/dashboard/events` against the configured `test_FD001.txt` source (pinned hash, strict schema, 8 MiB read cap). No training histories, RUL labels, or fallback paths are exposed.
- **Model serving:** authenticated `POST /predict` returns `{engine_id, observed_cycle, predicted_rul_cycles}` rounded to two decimals. Model is loaded once and cached until restart; changing the model URI without restart does not relabel the cached estimator.
- **Event persistence:** every successful prediction commits a schema-2 event (timestamp, engine/cycle, rounded prediction, model URI, 17 endpoint inputs, versioned provenance). A failed prediction returns `503` with no result; persistence failure also returns `503`. Exactly-once delivery is not promised.
- **Monitoring & recovery:** controlled normal-vs-shift replay (reference engines 31-60 vs current engines 1-30), SHA-256-verified online backup/restore into new files only, no automatic retention or deletion, operator-controlled activation. Disposable backup/restore verification completed (M04 focused suite 79 passed; one bounded rehearsal PASS). No production disaster-recovery or power-failure testing implied.
- **Static showcase:** GitHub Pages site (`site/`) renders recorded results only; no live backend, no public API, no model binary.

---

## Reproducible Quick Start

### 1. Portable source-code testing (no model or FD001 data required)

The portable selection uses small fixtures and tracked manifests/evidence. It does not require downloaded FD001 data, a local MLflow model, untracked historical execution state, or the separate TensorFlow environment. Use Python 3.11.17, the frozen dependency constraints and Node 22 (required by the DOM tests).

```powershell
# Create a fresh portable-test environment; retain existing operator environments
conda create -n reliabilityml-ci python=3.11.17 pip
conda activate reliabilityml-ci

# Install the same constrained package and pinned test tools used by CI
python -m pip install -c configs/model_constraints.txt -e . "pytest==9.1.1" "httpx2==2.16.0" "skops==0.16.0"

# Run the portable selection (Node 22 must already be available)
$env:PYTHONPATH = "$PWD\src"
python -B -m pytest -q -ra --strict-markers -p no:cacheprovider -m "not local_evidence and not isolated_runtime"
```

CI runs this selection and a dependent Docker image build on pushes to `main` and `upgrade/v2`, and on pull requests targeting either branch. CI verifies the image builds; it does not deploy. Keep disposable test storage outside the repository; Windows may require a short external temporary path.

**50 local-only cases remain available:** 49 `local_evidence` cases require original historical claims, budgets or receipts, and one `isolated_runtime` case requires the separately provisioned `reliabilityml-tf` environment. With those verified assets and environments available, select them explicitly:

```powershell
python -B -m pytest -q -ra --strict-markers -p no:cacheprovider -m "local_evidence or isolated_runtime"
```

An unfiltered pytest invocation still includes every test. Missing or corrupt local assets must fail the selected verification; do not fabricate receipts or recreate consumed budgets. Existing platform and real-model parity skips remain in force. Portable CI success does not verify the local-only checks; their per-test classification is recorded in [docs/development_history.md](docs/development_history.md).

### 2. Model inference (requires external artifacts)

Inference requires two external, operator-provided artifacts that are **not** in the repository:

1. **FD001 raw data:** download `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` from the NASA C-MAPSS catalog and place them in `data/raw/`. Checksums and the data contract are in [data/README.md](data/README.md).
2. **Approved RF48 model export:** point `RELIABILITYML_MODEL_URI` at a trusted 48-feature export (e.g. `local_models/v2`, gitignored). The repository does not ship model binaries; cloning the repository does not restore registered MLflow versions.

Then configure and run the private local service:

```powershell
# Provision an operator-owned directory for V2 SQLite storage (outside this repo,
# outside V1/historical stores, outside MLflow and evidence/).
# Generate the operator key (captured into the environment, never displayed):
$env:RELIABILITYML_API_KEY = (& python -c "import secrets; print(secrets.token_urlsafe(32))").Trim()

# Point at the approved RF48 export and the dedicated V2 database:
$env:RELIABILITYML_MODEL_URI = "<absolute path to local_models/v2>"
$env:RELIABILITYML_V2_DB = "<absolute path to an existing directory>\events.sqlite3"

$env:PYTHONPATH = "$PWD\src"
python -m uvicorn reliabilityml.api:app --host 127.0.0.1 --port 8000
```

Startup fails closed if the API key or V2 storage path is missing or invalid. Verify with:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ready -Headers @{"X-API-Key" = $env:RELIABILITYML_API_KEY}
```

For the containerized release, copy `.env.example` to `.env`, fill in the three values, then `docker compose build` and `docker compose up -d`. See [docs/m07_local_release.md](docs/m07_local_release.md) for the full operator runbook.

---

## API & Usage

Current V2 contracts (see [docs/m04_private_service.md](docs/m04_private_service.md) and [docs/m07_local_release.md](docs/m07_local_release.md)):

- `GET /health` — anonymous liveness, returns `{"status": "ok"}`. Not readiness or a persistence guarantee.
- `GET /ready` — requires `X-API-Key`; loads the trusted model and initializes/verifies the dedicated V2 store; returns `{"status": "ready"}`, or `503` if persistence/model is unavailable.
- `POST /predict` — requires `X-API-Key`; body (schematic; all 15 sensor keys required — `sensor_2`, `sensor_3`, `sensor_4`, `sensor_6`, `sensor_7`, `sensor_8`, `sensor_9`, `sensor_11`, `sensor_12`, `sensor_13`, `sensor_14`, `sensor_15`, `sensor_17`, `sensor_20`, `sensor_21`):

```json
{
  "engine_id": 1,
  "history": [
    { "cycle": 1, "setting_1": 0.0, "setting_2": 0.0, "sensors": { "sensor_2": 0.0, "sensor_3": 0.0, "sensor_4": 0.0, "sensor_6": 0.0, "sensor_7": 0.0, "sensor_8": 0.0, "sensor_9": 0.0, "sensor_11": 0.0, "sensor_12": 0.0, "sensor_13": 0.0, "sensor_14": 0.0, "sensor_15": 0.0, "sensor_17": 0.0, "sensor_20": 0.0, "sensor_21": 0.0 } }
  ]
}
```

  - History cycles must be ordered, unique, and consecutive from 1 (1..N).
  - Each observation needs exactly the 15 sensor keys shown above; settings and readings must be finite.
  - Returns `{ "engine_id", "observed_cycle", "predicted_rul_cycles" }` (prediction rounded to 2 decimals).
  - Unauthenticated requests return `401`; missing/duplicate/malformed keys return generic `401`; persistence failure returns `503`.

Example (PowerShell):

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ready -Headers @{"X-API-Key" = $env:RELIABILITYML_API_KEY}
```

Verified local result: FD001 test engine 1 at observed cycle 31 → predicted RUL **180.89 cycles**.

---

## Testing & Reliability

| Suite | Result | Notes |
| --- | --- | --- |
| Portable GitHub Actions, Ubuntu (2026-12-28) | 1,091 passed, 10 skipped, 50 deselected | [Verified run at `08bf185`](https://github.com/Ikhwanfauz/reliabilityml/actions/runs/52203030800); Docker build also passed; local-only cases excluded |
| Focused private-service / storage / monitoring / API hardening / config / model runtime / serving trust / parity | 194 passed, 1 skipped (2026-12-22) | Skip requires Windows symlink privileges; four logical CPUs |
| M06 monitoring verification | 344 passed, 1 skipped | Provenance, model binding, boundaries, recovery, private API semantics |
| M07 lifecycle rehearsal | 20 passed | Real-export rehearsal `slot-a → slot-b → slot-a`, max prediction difference 0 cycles |
| Storage recovery | 79 passed | Online backup, digest-checked restore, corrupt/incompatible source refusal |

Safeguards and evidence:

- Authentication precedes body parsing, model loading, and database writes; credentials compared server-side with `secrets.compare_digest`; request logs contain request IDs/status/categories, never credentials.
- V2 storage path validated: absolute, non-symlink, outside the repository, outside V1/historical stores, outside model-artifact stores; parent directory must be operator-provisioned.
- Prediction success requires a committed event; failures return `503` with no result. Schema/version/ownership mismatches, unexpected objects, and WAL databases are refused without automatic conversion. Unowned historical tables are never adopted or migrated.
- Model trust: every export byte validated against a pinned SHA-256 manifest before deserialization; restricted skops types only; arbitrary model code not used.
- Bounded execution: Windows Job Object containment, four-CPU affinity, computational thread-pool limits, per-case timeouts, descendant-process cleanup, monitoring-only memory (no enforced cap).
- Tests use disposable scratch databases and temporary directories; real V1 databases, MLflow state, the champion export, and historical evidence are never written or migrated. The portable regression result above excludes local-only verification and retains explicit platform/asset skips.

---

## Limitations

- **Simulated dataset:** NASA C-MAPSS FD001 is simulated engine data, not live telemetry. RUL is in operating cycles; sensor physical units are not established here.
- **Descriptive evaluation:** the official FD001 test was examined during earlier development, so all test/CV comparisons are descriptive reproductions. No independent generalization, statistical significance, or confidence intervals are established.
- **No calibrated uncertainty:** prediction intervals are **NOT CALIBRATED** and are not displayed. No engine-disjoint, model-unseen calibration partition exists.
- **No production claims:** no production readiness, independent generalization, or remote CI deployment is implied. The Cloud Run trial was cleaned up and billing disabled; no cloud endpoint is active. SQLite monitoring/drift remain local demonstrations without persistent cloud storage or live failure labels.
- **Static showcase is not live inference:** the GitHub Pages site renders recorded results only; it performs no API calls and hosts no model.
- **External artifacts required:** FD001 raw data and the approved RF48 model export are operator-provided and not shipped with the repository.
- **Local/private only:** the service binds to `127.0.0.1:8000`; nonlocal use requires an approved TLS/private-network boundary and secure key delivery. No multi-user authentication, rate limiting, TLS termination, or automatic retention.

---

## Documentation & History

Deeper technical material and preserved history:

- [docs/architecture.md](docs/architecture.md) — current V2 system architecture (this document's companion).
- [docs/ml_evaluation.md](docs/ml_evaluation.md) — detailed model experiments, comparison tables, evaluation protocols, limitations, and evidence references.
- [docs/development_history.md](docs/development_history.md) — preserved historical V0–V7 README material.
- [docs/m04_private_service.md](docs/m04_private_service.md) — private service and storage contract (authentication, V2 SQLite, route policy, durability).
- [docs/m04_recovery.md](docs/m04_recovery.md) — operator backup and recovery procedure.
- [docs/m03_lifecycle.md](docs/m03_lifecycle.md) — local lifecycle rehearsal (same-model deployment activation/rollback).
- [docs/m07_local_release.md](docs/m07_local_release.md) — operator local release runbook (Docker Compose).
- [docs/cloud_run_plan.md](docs/cloud_run_plan.md) — historical Cloud Run trial record (cleaned up; no active endpoint).
- [docs/m02-e-findings.md](docs/m02-e-findings.md) — explainability and uncertainty findings (uncertainty NOT CALIBRATED).
- [docs/evaluation/](docs/evaluation/) — FD001 foundation protocol, optimization, ablation, runner, deep-learning, and FD003 deep-learning protocol documents.
- [evidence/](evidence/) — tracked M02 batch evidence and verification artifacts. Additional claims, budgets and partial results may exist locally as untracked files; `.gitignore` does not blanket-exclude historical evidence. Review an explicit finalized-file allowlist before any evidence commit.

Earlier experiments (V0–V7) and prior README content are preserved in `docs/development_history.md` and Git history. The [Gate 1 QC note](docs/release_qc_gate1.md) records a pre-existing indentation-only V1 working-tree exception; this remediation does not edit V1, historical evidence or the MLflow registry.

---

## License & Attribution

**No license file is present in this repository.** No license is granted by default; all rights are reserved. Do not treat the absence of a `LICENSE` file as permission to reuse, modify, or distribute the code or data.

**Data attribution:** NASA C-MAPSS Jet Engine Simulated Data, https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data. FD001 used only. Raw files are operator-downloaded and excluded from Git.

Third-party dependencies are listed in `environment.yml` and `pyproject.toml` and remain subject to their own licenses.

---

*This document describes the local, private V2 system and its static GitHub Pages showcase. It is a portfolio document, not a production deployment claim.*
