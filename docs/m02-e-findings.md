# M02-E Findings — Explainability & Uncertainty

## Previous work found
Sol completed FD003 grouped-CV (9/9 PASS, verified) and added the full-continue
recovery path: `src/reliabilityml/fd003_runner.py`, `tests/test_fd003_runner.py`
(modified), and `tests/test_fd003_continue.py` (new, uncommitted). All preserved;
no reset/checkout/rewrite. No M02-E explainability or uncertainty code existed.

## New work completed
- Added `src/reliabilityml/explainability.py`: bounded, fixed-seed (`default_rng(42)`)
  grouped permutation importance for the existing RF champion. Groups each sensor's
  raw reading with its `mean_5` and `std_5` rolling features (cycle and settings as
  singletons), covers the ordered 48-feature contract, runs predictions under a
  four-thread CPU limit, uses prediction instability as the descriptive score
  (no labels, no retraining, no SHAP, no new frameworks).
- Added `tests/test_explainability.py`: 9 focused tests (no sklearn import at module
  level). All pass.

## Exact files changed
- Added: `src/reliabilityml/explainability.py`
- Added: `tests/test_explainability.py`
- Modified: none existing. FD003 evidence left untouched.

## Focused test results
`tests/test_explainability.py`: 9 passed — group coverage/order, fixed-seed
determinism, sensor-2 group isolation, non-negative importances, repeat bounds,
rejects model without predict, empty features, key mismatch, group members move
together.

## Explainability findings
Grouped permutation importance is computable on the champion's 48-feature endpoint
contract without labels or retraining. Results are descriptive only (prediction
instability under grouped permutation); no performance claims are made.

## Uncertainty verdict
NOT CALIBRATED. No untouched calibration/assessment partition exists; no
engine-disjoint, model-unseen calibration data is available. No intervals or
coverage fabricated.

## Remaining blockers / DONE status
M02-E explainability complete and tested. Uncertainty: NOT CALIBRATED (data gap,
not a code gap). DONE pending CEO/JEXSS review. No Git staging/commit performed.
