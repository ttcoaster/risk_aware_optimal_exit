# STEP 8-1 — OOS protocol
Run from project root in optimal-risk-exit. No model inference or test return calculation.

```
python -m unittest discover -s tests -p test_oos_protocol.py -v
python -m scripts.prepare_oos --freeze-run ablationfreeze77 --run-id oos81
```

Requires original local freeze, all its source files, checkpoint files, original data/scaler and ablation plan. Pins the canonical freeze hash from ablationfreeze77. Output is exclusive; failed writes may leave a .partial directory. Do not overwrite existing successful runs. Future evaluation must call verify_oos_plan before inference; this helper does not prevent arbitrary external scripts from accessing test data.

Primary: 68 fixed contrasts (17 ablation pairs + 51 comparisons against B0/B1/EM1). Two-sided centered bootstrap p-values using synchronized non-circular moving blocks of 6 start dates, 5000 replicates, seed 42; sample blocks uniformly with replacement, concatenate and truncate to 45 dates, keep all eight stocks and all paired policies/seeds. Recompute CEQ per seed per draw then average seeds; percentile 95% intervals, Holm across 68 primary p-values. Blocks 3/9 sensitivity; other comparisons descriptive. EM1 uses frozen schedule even if test exposure differs; report gap and validation tolerance; no refit. Small number of time blocks limits inference. Cost scenarios 0.5/1/2 times base, frozen policies re-inferred, no selection. Subgroups descriptive, B0 sign ex post, offsets share boundary close but not return intervals. No claim of causal identification. Baseline benchmark defaults from existing BenchmarkConfig, selected aliases deduplicated. Model byte hashes and stored parameter fingerprints checked; actual parameter reconstruction deferred to 8-2. Source code hashes cover existing Python files in specified src directories; new files may be added later but existing pinned files must remain unchanged. Runtime recorded separately.
