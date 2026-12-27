# FD001 ML evaluation — detailed reference

This document records the full model-evaluation evidence behind ReliabilityML V2. Every numerical claim is traceable to an existing source file in the repository. Official-test, grouped cross-validation, and all-rows validation metrics are never mixed. All results are **descriptive reproductions of previously examined results**; they are not independent validation, and no statistical significance or confidence intervals are established.

## Sources

| Source file | Contents |
| --- | --- |
| `evidence/m02-a-batch2/evaluation.json` | Champion RF48 scored once on all 100 official FD001 test endpoints (official_test partition). |
| `evidence/m02-b-batch2-v2-full/verification.json` | Grouped 3-fold CV model comparison (80 pooled endpoints): RF48 reference, RF48-D10, RF48-L8, RF48-MF07, XGB48. |
| `evidence/m02-b-batch1-attempt-2/verification.json` | Grouped 3-fold CV model comparison (80 pooled endpoints): RF33, RF48, RF93, Ridge33. |
| `README.md` (historical, superseded by this document) | V1 baseline, V2 33-feature Ridge, LSTM comparison, and model-selection narrative retained in `docs/development_history.md`. |
| `data/README.md` | FD001 raw-file contract, row/engine counts, SHA-256 checksums. |
| `docs/evaluation/fd001_foundation.md` | Frozen evaluation protocol v1 (splits, endpoints, metrics, leakage checks). |

## Dataset: FD001

- **Source:** NASA C-MAPSS Jet Engine Simulated Data, https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data (original download chain not independently authenticated).
- **Files:** `train_FD001.txt` (20,631 rows, 26 columns, 100 training engines, run-to-failure), `test_FD001.txt` (13,096 rows, 26 columns, 100 separate test engines, truncated), `RUL_FD001.txt` (100 rows, one RUL answer per test engine at its last observed cycle).
- **Target:** uncapped RUL in operating cycles (`last recorded cycle − observation cycle`), not capped, not a failure probability.
- **Train/test IDs are separate namespaces:** train engine 1 is not test engine 1.
- **Raw files** are operator-downloaded into `data/raw/` and excluded from Git. Checksums are recorded in `data/README.md` and re-verified by the frozen evaluation protocol.

## Validation protocol (protocol v1)

- Development uses an engine-grouped 80/20 split on the 100 training engines (80 train / 20 validation); all cycles of an engine stay in one group.
- Model selection uses grouped 3-fold cross-validation (`GroupKFold`, n_splits=3) over the 80 development engines, one simulated endpoint per validation engine.
- Official test: each model scored once on the final observed cycle of each of the 100 test engines, using the separate RUL answer vector. The official test was examined during earlier development, so official-test comparisons are descriptive, not an untouched final test.
- A common 30-cycle-window subset enforces identical eligibility across compared models; short histories are excluded, not resampled.
- `endpoint_metrics` returns count, MAE, RMSE, and mean signed error (`predicted − actual`; positive = overestimates remaining life). Predictions are not silently clipped (V1 convention applies `maximum(prediction, 0)`; that postprocessing must be applied explicitly and identically across models for replay).

## Feature engineering

- **33 features:** cycle, 2 operating settings, 15 current sensor readings, and trailing five-cycle means (`mean_5`) for the 15 selected sensors. Rolling features use only current and earlier cycles of the same engine.
- **48 features (champion set):** the 33 features plus trailing five-cycle standard deviations (`std_5`) for the 15 selected sensors.
- **93 features:** the 33 features plus rolling standard deviation, one-cycle lag, one-cycle change, and five-cycle trend per selected sensor.
- Features exclude labels and future-cycle values; preprocessing statistics are fit on training folds only.
- Selected sensors: `sensor_2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21` (FD001 omits sensors 1, 5, 10, 16, 18, 19).

## Grouped cross-validation results (80 pooled endpoints)

These are cross-validation results on previously examined development folds — descriptive, not independent generalization evidence.

| Model | Configuration | CV MAE (cycles) | CV RMSE (cycles) | Source |
| --- | --- | ---: | ---: | --- |
| RF33 | Random Forest, 33 features | 25.02 | 35.38 | `evidence/m02-b-batch1-attempt-2/verification.json` |
| RF48 | Random Forest, 48 features, `min_samples_leaf=3` | 24.04 | 33.69 | `evidence/m02-b-batch2-v2-full/verification.json` |
| RF93 | Random Forest, 93 features | 24.30 | 33.93 | `evidence/m02-b-batch1-attempt-2/verification.json` |
| Ridge33 | Ridge, fold-local StandardScaler, alpha 10, 33 features | 29.72 | 35.80 | `evidence/m02-b-batch1-attempt-2/verification.json` |
| RF48-D10 | RF48, `max_depth=10` | 24.23 | 33.89 | `evidence/m02-b-batch2-v2-full/verification.json` |
| RF48-L8 | RF48, `min_samples_leaf=8` | 24.43 | 34.22 | `evidence/m02-b-batch2-v2-full/verification.json` |
| RF48-MF07 | RF48, `max_features=0.7` | 24.77 | 35.29 | `evidence/m02-b-batch2-v2-full/verification.json` |
| XGB48 | XGBoost CPU, 200 trees, depth 3, `learning_rate=0.05`, `min_child_weight=5`, `subsample=0.9`, `colsample_bytree=0.9`, `reg_lambda=1`, `reg_alpha=0`, `gamma=0`, `max_bin=256`, hist, seed 42, n_jobs 4 | 24.72 | 34.06 | `evidence/m02-b-batch2-v2-full/verification.json` |

- **Reference RF48 configuration** (used as the ablation baseline): 120 trees, `max_depth=12`, `min_samples_leaf=3`, `max_features=1.0`, bootstrap true, squared-error criterion, `min_split=2`, seed 42, `n_jobs=4` (`docs/evaluation/fd001_optimization.md`).
- XGBoost training was not independently fitted for runtime confirmation (`training_tested: false`); the figure above is the recorded batch result.
- Earlier notes quote additional XGBoost variants (`max_depth=3` → 24.94, `max_depth=5` → 25.17) and a single TensorFlow LSTM configuration (RF48 24.35 vs LSTM 32.70 endpoint MAE). Those figures appear only in historical experiment notes; no accompanying results artifact exists in the repository. They are not used for model selection and are excluded from the comparison table above.
- A single LSTM configuration does not establish that all LSTMs perform worse; different sequence vs tabular representations also prevent attributing outcomes solely to the recurrent-cell algorithm.

## All-rows validation scores (not endpoint-comparable)

These scores are computed across all validation rows, not at simulated endpoints, and must not be compared with the endpoint MAE/RMSE table above.

| Experiment | Configuration | MAE (cycles) | RMSE (cycles) | Source |
| --- | --- | ---: | ---: | --- |
| V1 baseline | Constant median-RUL (104 cycles), grouped 80/20 split | 50.82 | 59.87 | Historical README (`docs/development_history.md`) |
| V2 Ridge | 33 features, fold-local StandardScaler, alpha 10, V1 grouped split | 26.28 | 33.16 | Historical README (`docs/development_history.md`) |

## Official test result — selected RF48 champion

The champion (RF48, 48 features, `min_samples_leaf=3`) was trained on all 100 FD001 training engines and scored once on the official endpoint of each of the 100 test engines.

| Metric | Value (cycles) |
| --- | ---: |
| Test MAE | 20.58 |
| Test RMSE | 28.96 |
| Mean signed error (predicted − actual) | +11.08 (overestimates remaining life) |
| Endpoints | 100 |

- Source: `evidence/m02-a-batch2/evaluation.json` (full-precision: MAE 20.581004155788474, RMSE 28.95797029459798, mean signed error 11.078248738947694). Matches the historical rounded reference 20.58 / 28.96 to two decimals.
- The official test had already been examined during earlier development; this is a descriptive reproduction, not independent validation.
- No development or out-of-fold scoring is available for the all-100-engines-trained champion: the 20-engine development assessment is explicitly unavailable without an eligible held-out model.
- Model identity: `ReliabilityML-FD001-RUL` version 2, `champion` alias, model ID `m-a1b25acf5e3b414c87b28db2e7d068d7`, run ID `76f8cec63df847fd9dd0889f2253f5c2`, artifact SHA-256 `437d2c985cfb9abaac766f9090c5edda622efedf542ce5efb82b8effd2faf661`.
- Prediction postprocessing: `maximum(prediction, 0)`, identical to V1 evaluation scripts; predictions are not rounded before scoring (historical references rounded to two decimals).
- Training run metadata records grouped CV endpoint MAE 24.13 and official test endpoint MAE 20.58.

## Endpoint error analysis (grouped CV, RF48, 80 endpoints)

Pooled endpoint MAE was 24.04 cycles, stratified by actual RUL band:

| Actual RUL band | Engines | MAE (cycles) | Mean signed error (cycles) | Note |
| --- | ---: | ---: | ---: | --- |
| 0–30 | 15 | 6.13 | +2.98 | Short remaining life |
| 31–100 | 39 | 21.80 | +13.82 | Model tends to overestimate remaining life |
| >100 | 26 | 37.74 | +0.58 | Long remaining life |

- These are cross-validation observations, not official test results or production monitoring. The mean score does not describe every engine; the largest individual errors show that the band mean is not representative of each case.

## Model-selection rationale

RF48 (48 features, `min_samples_leaf=3`) recorded the lowest grouped-CV endpoint MAE among the compared settings and was selected as the champion. It was subsequently trained on all 100 training engines, registered as `ReliabilityML-FD001-RUL` version 2 with the `champion` alias, and exported to `local_models/v2` (gitignored, not shipped with the repository). Training-run metadata records grouped CV endpoint MAE 24.13 and official test endpoint MAE 20.58. No automatic ranking or model promotion occurs; the recommendation from the Batch 2 comparison is that the RF48 reference retains the lowest MAE/RMSE and no further experiments are authorized.

## FD003

FD003 experiments (LSTM32/GRU32/matched Random Forest, within-FD003 grouped CV) exist as protocols in `docs/evaluation/fd003_deep_learning.md` and as partial evidence under `evidence/m02-d-fd003-v1-*/`. No complete, finalized FD003 results artifact (verification/full summary) is present in the repository, so **no FD003 figures are published here**. FD003 results are within-dataset development CV only, not cross-dataset transfer or independent generalization. Include FD003 only when a complete, source-backed results artifact exists.

## Limitations

- Reused development folds: descriptive, not independent generalization; no statistical significance or confidence intervals.
- Official test previously examined; descriptive reproduction, not an untouched final test.
- No development/OOF scoring available for the all-100-engines-trained champion.
- Pilot scores are excluded from full model comparison; no official-test or outer-20 evaluation in the ablation batch.
- RAM monitored as peak Job committed bytes; no enforced memory cap; peak committed memory is not resident RSS.
- Four-CPU affinity and computational thread-pool limits; OS helper threads can exceed four.
- Parallel forest reduction order can cause floating-point roundoff; historical comparison uses two decimal places.
- No new generalization, statistical significance, or production claims.
