# E1 STEP 3-3 — Execution Integrity

Adds tests and a real-data smoke test without modifying the existing `accounting.py` or `optimal_exit_env.py`.

Copy `tests/test_execution_integrity.py` and `scripts/smoke_test_execution.py` to matching project paths.

PowerShell (project root):

```powershell
conda activate optimal-risk-exit
python -m unittest discover -s tests -p test_execution_integrity.py -v
python -m unittest discover -s tests -p "test_*.py" -v
python -m scripts.smoke_test_execution
```

Expected new tests: 8. Expected full suite: 35 if prior suite was 27. The smoke test requires local files `data/processed/episodes/episode_manifest.csv` and `data/processed/s1/005930_s1.parquet`.

The cost rates (0.1% commission, 0.2% sell tax, 0.1% slippage) are **illustrative test parameters**, not claims about current Korean trading fees/taxes. They should be configured by historical period and brokerage before empirical comparisons.

Limitations: synthetic tests and one real-data smoke test do not validate historical tax schedules, actual corporate-action-adjusted share accounting, official trading calendars, or realistic execution liquidity. The env's suspended-day fallback and missing settlement rules need further work.
