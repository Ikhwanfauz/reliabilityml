# ReliabilityML V2 architecture

## Overview

ReliabilityML V2 is a private, local-first predictive maintenance service. It estimates remaining useful life (RUL) in operating cycles for simulated turbofan engines (NASA C-MAPSS FD001) using a pinned Random Forest model (RF48, 48 features) served by an authenticated FastAPI service, with mandatory dedicated SQLite event storage.

Two boundaries are intentionally separated:

- **Private local serving boundary** — `127.0.0.1:8000`, operator-only. Requires `RELIABILITYML_API_KEY` (`X-API-Key`) and a dedicated V2 SQLite database (`RELIABILITYML_V2_DB`). The model export (`RELIABILITYML_MODEL_URI`) is mounted read-only. This is the real inference system.
- **Public static showcase boundary** — GitHub Pages (`site/`). Pre-rendered HTML with recorded results only. No backend, no model binary, no database, no live inference.

## Architecture diagram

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

## Data flow

1. **Data:** Operator downloads FD001 raw files into `data/raw/` (excluded from Git). Checksums and the 26-column contract are in `data/README.md`.
2. **Features:** Causal sensor features are built from observed cycles only (current and earlier cycles of the same engine). No labels or future-cycle values enter features.
3. **Training & selection:** Engine-grouped 80/20 split on 100 training engines; grouped 3-fold cross-validation (`GroupKFold`, n_splits=3) over 80 development engines. RF48 (`min_samples_leaf=3`) selected as champion.
4. **Registry:** Champion registered locally in MLflow as `ReliabilityML-FD001-RUL` version 2 with the `champion` alias. MLflow DB and artifacts are local and gitignored; cloning the repository does not restore them.
5. **Export:** Champion exported to `local_models/v2` (gitignored, not shipped).
6. **Serving:** FastAPI loads the trusted export once (model cache fixed until restart). `GET /health` is anonymous liveness. `/ready` and `/predict` require `X-API-Key`; `/ready` initializes/verifies the dedicated V2 SQLite store. Successful predictions commit a schema-2 event; failures return `503` with no result.
7. **Dashboard:** Private authenticated reads (`/dashboard/engines`, `/dashboard/engines/{id}`, `/dashboard/events`) against the configured `test_FD001.txt` source (pinned hash, strict schema). The dashboard shell `/dashboard` is anonymous and contains no private data.
8. **Showcase:** GitHub Pages renders recorded RF48 predictions, metrics, model identity, and a controlled normal-vs-shift monitoring replay. It performs no live inference.

## Cloud deployment status

A manual Cloud Run CD trial deployed the existing version-2 model image (`reliabilityml-api:deploy-v2`) to a private Cloud Run service, passed an authenticated prediction smoke test (180.89 cycles for test engine 1, revision `reliabilityml-api-00003-bl6`), then the service and Artifact Registry repository were deleted and project billing was disabled. No cloud endpoint is active. The deployment workflow (`.github/workflows/deploy.yml`) is preserved but not currently runnable without restored billing, repository, and image.

## Key contracts

- Model: scikit-learn `RandomForestRegressor`, 48 features, serialized with skops; every export byte validated against a pinned SHA-256 manifest before deserialization.
- Authentication: `RELIABILITYML_API_KEY` (32–256 ASCII characters), exactly one `X-API-Key` header, compared with `secrets.compare_digest`.
- Storage: dedicated V2 SQLite, schema 2, DELETE journaling, `synchronous=FULL`, `BEGIN IMMEDIATE`, application ID `0x524D4C32`. Outside the repository, outside V1/historical stores, outside model-artifact stores.
- CI: `.github/workflows/ci.yml` runs pytest and builds the API Docker image on `main`; CI verifies the image builds but does not deploy.
- Pages: GitHub Pages is published from the `gh-pages` branch (Deploy from branch, root). The `site/` directory is the published content; publication is not driven by the `.github/workflows/pages.yml` workflow; no live backend is involved.
