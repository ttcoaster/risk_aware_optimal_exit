# STEP 9-1 — Final report inventory
Run from the project root in optimal-risk-exit:

```powershell
python -m unittest discover -s tests -p test_report_inventory.py -v
python -m scripts.prepare_final_report --audit-run audit87 --run-id report91
```

Read-only input inspection. Checks the final audit's recorded source hashes and freeze summary hashes, and the four validation episode files. Uses the frozen model registry to locate 85 jobs and the 255-policy validation summary to enumerate checkpoints. CSV inventory checks headers only; it does not establish numerical log validity, training convergence, or independently repeat the audit. Missing optional logs/models are recorded, not silently imputed. Required audited inputs must match. No training or inference. No extra dependencies. TensorBoard events are counted, not parsed. Output is `artifacts/final_report/report91/`; an existing output or partial directory is never overwritten. Use a new run ID after resolving any error. All CSV paths are relative to project root. `schema_ready` is preliminary, not a full content validation. Monitor time is elapsed seconds; cumulative completed episode lengths may omit the last incomplete episode. Baseline rows repeated in ablation validation files must be deduplicated in subsequent analysis.

Outputs: artifact_inventory.csv, training_jobs.csv, checkpoint_inventory.csv, figure_registry.csv, metric_dictionary.csv, report_manifest.json. Keep outputs local and share a ZIP of this directory for the next stage. Do not include credentials or raw data. Add `/artifacts/final_report/` and `/report91_report.zip` to .gitignore if not already covered.
