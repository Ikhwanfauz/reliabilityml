# Gate 1 targeted remediation record

Baseline: `upgrade/v2` at `08bf185ad29b76818086bb606b985df91250cdc8`.
Scope: documentation, five supporting links and a narrow ignore-rule proposal.

- The five links in `site/engineering.html` now target existing GitHub files
  pinned to the baseline commit. Each destination was checked through GitHub's
  file API and matched its local Git blob. No UI logic or displayed metrics changed.
- Portable CI selects tests outside `local_evidence` and `isolated_runtime`.
  The 50 excluded cases remain executable; no tests or assertions were edited.
- The ignore-rule proposal covers the named review ZIP, shared execution lock,
  root SQLite runtime files and root secret-like files. It preserves `.env.example`
  and leaves historical claims, budgets and result receipts visible for review.

## Screenshot provenance

`docs/images/api-prediction.png` is byte-identical to the image first committed
with V1 at `3f333d351e4ef201846b589eb54107d86f762cf6` (2026-10-30).
SHA-256: `a5be0bbcc7f297bb05c559855a7a8f915521865160e684d62ac1dc541cac7bbf`.
It displays the V1 directory and an empty `RELIABILITYML_AUTH` setting. The
commit establishes historical availability, not the capture's server identity
or authentication state. Authenticated V2 provenance remains unverified. The
image is retained unchanged and its README caption is neutral.

## V1 preservation exception

V1 remains on `main` at `3f333d351e4ef201846b589eb54107d86f762cf6`.
Its local `scripts/replay_monitoring.py` has an indentation-only working-tree
diff: two lines added and two removed inside the sensor dictionary comprehension.
The same file inventory was recorded before the CI recovery; the drift predates
this remediation. Its author/time are not established. It is recorded as a
preservation exception, not silently accepted as a pristine worktree or repaired.
No V1, backup, registry or evidence file is edited in this phase.

Website republishing requires separate CEO approval. This phase does not change
`gh-pages`, deploy the site, run tests/training, or stage/commit/push anything.
