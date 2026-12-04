# E1 STEP 2-8: episode manifest

Copy `src/data/build_episode_manifest.py` and `tests/test_episode_manifest.py` into the matching paths in the project.

```powershell
conda activate optimal-risk-exit
python -m unittest discover -s tests -p test_episode_manifest.py -v
python -m src.data.build_episode_manifest
```

Input: `data/processed/s1/<symbol>_s1.parquet` for eight symbols.
Output: `data/processed/episodes/episode_manifest.csv`, `episode_manifest.parquet`, `episode_summary.csv`.

An episode is **60 decision sessions plus the 61st next-open execution/valuation session**. The manifest stores dates and flags, not copied price paths or rewards. Entry must be `FeatureReady=True` and `Tradable=True`. A suspension *inside* an episode is retained. `FeatureReady=False` inside episodes is possible: the future Gym environment must use an explicitly designed stale-observation / no-trade handling policy, never feed NaN into SB3, and handle pending orders on nontradable next-open days. No episode crosses a train/validation/test boundary. Overlapping episodes (stride 20, horizon 60) are intentionally allowed **within** a split; evaluation should account for dependence. S1 indicators may use historical lookback data before split start; no forward data should be used.

Split periods: Train 2005–2018, validation 2019–2022, test 2023–2026-11-12. The last decision date cannot be the last split date because the next session is reserved for execution/valuation. This is a first-pass index/manifest builder, not a complete execution simulator. Dividend/corporate-action accounting and official KRX calendar remain separate checks.

Back up only code, not datasets:
```powershell
git add src/data/build_episode_manifest.py tests/test_episode_manifest.py
git diff --cached --check
git commit -m "feat: add time-split optimal exit episode manifest"
git push origin HEAD
```
