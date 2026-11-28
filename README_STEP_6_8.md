# STEP 6-8 — Baseline integrity
Run from repository root in optimal-risk-exit:

```
python -m unittest discover -s tests -p test_baseline_integrity.py -v
python -m scripts.audit_baseline --freeze-run freeze66 --diagnostic-run diagnostics67 --run-id integrity68
```
Read-only audit of existing baseline, 90 checkpoint file hashes, 55 frozen models, validation metrics and seven diagnostic tables. No retraining, no test inference. Output artifacts/baseline_integrity/integrity68/audit.json. Existing output is never overwritten. This reuses earlier metric and diagnostic implementations; it is not independent inference or a complete accounting audit. Retain baseline unchanged for ablations.
