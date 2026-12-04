# STEP 8-7 — Final OOS Integrity Audit
Run from project root: `python -m scripts.audit_oos --run-id audit87`.
Checks frozen plan and upstream hashes, 140 model file hashes, run linkage, CSV row counts, episode grids, Holm correction and overall/1x CEQ parity. No retraining, inference, or new hypothesis tests. Output: artifacts/oos_audit/audit87/run.json. Existing outputs are never overwritten.
Protocol disclosure: STEP 8-1 README described percentile confidence intervals; STEP 8-4 actually used basic intervals. YAML did not specify CI construction. Preserve and disclose the original results; do not retrospectively choose intervals. Subgroup results are descriptive. Audit does not establish absence of all leakage or independently reproduce training/bootstrap draws.
