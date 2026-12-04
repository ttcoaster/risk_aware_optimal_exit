# STEP 8-6 — Subgroup and policy behavior analysis
Run from project root in optimal-risk-exit.

```powershell
python -m unittest discover -s tests -p test_oos_subgroups.py -v
python -m unittest discover -s tests -p "test_*.py" -v
python -m scripts.evaluate_oos_subgroups --plan-id oos81 --oos-run oos82 --exposure-run exposure83 --statistics-run statistics84 --costs-run costs85 --run-id subgroups86
```
No training, inference, recalibration or new hypothesis tests. Reads baseline-cost OOS episodes and frozen exposure schedules; verifies cost artifacts as upstream provenance, not a cost-by-subgroup factorial experiment. Outputs six CSVs and run.json in artifacts/oos_subgroups/subgroups86. Existing output or partial directory is never overwritten.

Partitions: all, symbol, episode start year, B0 terminal return sign (ex post, not an observable regime), frozen offset. Offset windows do not overlap in return intervals within an offset, but offsets are not independent. Flat group is retained even if tiny. Report subgroup counts; do not infer statistical significance. CEQ recomputed per seed within each subgroup, then averaged across five seeds; std is seed dispersion, not a confidence interval. Conditional timing and no-op averages exclude episodes without the corresponding event/request. Undefined values remain blank; group count columns indicate available seeds. Pooled no-op includes cancellations; mean_noop_rate is an equal-episode average conditional on requests. Reward sums across different reward definitions are not directly comparable. Exposure gaps are recalculated, never matched again. Fixed is primary, selected secondary. All-sample CEQ and EM contrasts must match upstream summaries.

Expected on current data: 19 partitions including all, 2831 policy rows, 3230 role rows, 646 group rows, 9690 exposure matches, 1938 exposure summary rows. Five new unit tests; expected regression 239. Add /artifacts/oos_subgroups/ and /subgroups86_report.zip to .gitignore. No existing files replaced.
