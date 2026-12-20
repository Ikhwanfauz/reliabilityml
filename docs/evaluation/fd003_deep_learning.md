# FD003 CPU LSTM32 / GRU32 / matched Random Forest protocol v1

Implementation and synthetic verification are not execution approval. Importing
either module or running the default CLI never fits a model, allocates a phase
namespace, creates a claim/budget or activates resources:

```powershell
python -B scripts/run_fd003_dl.py
```

The approved read-only source can be the local `CMAPSSData.zip` or a directory
containing the three verified FD003 text files. Source bytes are never modified
or extracted.

## Dataset and explicit FD001 feature difference

FD003 has the same 26-column schema as FD001 but different contents:

| File | Rows | Engines | Cycles per engine | SHA-256 |
| --- | ---: | ---: | ---: | --- |
| `train_FD003.txt` | 24,720 | 100 | 145-525 | `2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2` |
| `test_FD003.txt` | 16,596 | 100 | 38-475 | `299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790` |
| `RUL_FD003.txt` | 100 | 100 | RUL 6-145 | `df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb` |

The local archive itself was verified read-only with SHA-256
`74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`; its original
download chain is not authenticated.

The FD001 48-feature whitelist is **not reused**. FD001 omitted sensors 1, 5, 10,
16, 18 and 19, while FD003 has variable `sensor_1`, `sensor_5` and `sensor_10`
and constant `sensor_16`, `sensor_18`, `sensor_19` plus constant `setting_3`.
Every outer training fold independently selects candidate channels from its fit
fold only: retain finite channels with `max - min > 1e-12`. Selected channels
form the causal 30-cycle neural inputs. The matched tabular RF representation is
those selected channels plus trailing five-cycle mean and standard deviation per
selected sensor. The selected channel/feature lists and hashes are recorded in
each case identity and checked equal across the three model families within a
fold. Outer check-fold data and labels never influence selection or scaling.

## Frozen within-FD003 protocol

- Frozen metadata lives in `configs/evaluation/fd003-v1/` and is anchored by
  `configs/evaluation/fd003-dl-v1.json`.
- Engine-grouped 3-fold CV, seed 42, partitions all 100 training engines once
  (34 / 33 / 33 check engines) using `numpy.random.default_rng(42).permutation`.
  Fit and check engines are disjoint in every fold.
- One frozen endpoint per fold check engine is selected deterministically with
  `minimum_cycle=30`, seed 42. All RF/LSTM32/GRU32 cases share identical frozen
  endpoints. Official-test endpoints are frozen for future separate assessment
  but the training runner never opens test or RUL files.
- Windows are float32 `(30, selected_channels)`, same-engine, contiguous and
  causal through the prediction cycle. Features are computed only on truncated
  histories before endpoint scoring.
- Training representations use matched `cycle >= 30` eligible rows, including
  terminal training rows. RF training rows and neural terminal windows use the
  same frozen engine/cycle keys.
- A frozen engine-disjoint 20% inner stopping split (seed 42 + fold) provides
  independent inner-engine validation for neural early stopping. Its engine set
  is disjoint from outer check engines. A fresh neural model is refit on all
  outer-training windows for the selected epoch count; normalization is refit on
  outer-training windows only.
- Model architectures and RF hyperparameters are unchanged: LSTM/GRU 32 units,
  Dense(16, ReLU), Dense(1), Adam 0.001, MAE loss, batch 256, float32, no dropout,
  seed 42; RF 120 trees, max depth 12, minimum leaf 3, `max_features=1.0`,
  `n_jobs=4`, seed 42. Only the selected channel/feature widths are FD003-specific.
- Predictions are scored raw and zero-clipped on the identical endpoints. Future
  outputs record MAE, RMSE, mean signed error (positive means life overestimate),
  actual-RUL bands `0-30`, `31-100`, `>100`, fold variation, runtime, memory and
  SHA-256 hashes. These are **within-FD003** development CV results, not
  cross-dataset transfer and not independent generalization.

## Separate one-time execution namespaces and budgets

Default CLI is read-only preflight. Real execution requires explicit authorization:

| Phase | Cases | Namespace | Budget | Per-case caps |
| --- | --- | --- | ---: | --- |
| Pilot | Fold 1: `lstm32`, `gru32`, `rf-matched` | `evidence/m02-d-fd003-v1-pilot` + claim | 1,200 s | neural 360 s, RF 120 s |
| Full | Folds 1-3 × three families = 9 cases | `evidence/m02-d-fd003-v1-full` + claim | 4,500 s | neural 600 s, RF 120 s |

Both phases use the shared exclusive execution lock
`evidence/m02-b-execution.lock`, persistent one-time claims, non-refundable
reservations, deadline/clock-rollback checks, exclusive creation or intact
resume, and fail-closed restart protection. Pilot results are capacity evidence
only (`ranking: null`); full requires separate CEO approval, the exact finalized
pilot hash and a passing projection. Continuation and cleanup use the existing
Windows Job Object supervisor with CPU affinity/thread pools limited to four,
TensorFlow CPU-only isolation, GPU visibility disabled, fresh RAM/CPU/disk
preflight per case and descendant cleanup. RAM is monitored, not OS-capped.

## Synthetic verification

`tests/test_fd003_foundation.py` and `tests/test_fd003_runner.py` use synthetic
fixtures and mocked model fitting only. They check frozen split/endpoint replay,
feature consistency and FD001 differences, engine/future-cycle leakage,
train-only selection/scaling, inner validation and fresh refit, matched
endpoints, budget/namespace separation, hash tampering, restart, timeout and
cleanup. No synthetic test fits real data or touches official-test labels.
