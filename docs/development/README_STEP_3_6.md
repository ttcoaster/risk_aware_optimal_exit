# E1 STEP 3-6 — Gymnasium / SB3 / R1-R2 integration

**Add only two files.** Do not replace existing `accounting.py`, `rewards.py`, or `optimal_exit_env.py`.

Copy `tests/test_env_integration.py` and `scripts/smoke_test_env_integration.py` into the matching project directories. Run from project root in PowerShell:

```powershell
conda activate optimal-risk-exit
python -m unittest discover -s tests -p test_env_integration.py -v
python -m unittest discover -s tests -p "test_*.py" -v
python -m scripts.smoke_test_env_integration
```

Expected: **8** new tests, **59** total if prior 51 tests remain. `test_sb3_check_env` skips when Stable-Baselines3 is not installed; a skip is not proof of compatibility. The real-data smoke test compares R1/R2 with identical actions, costs and episode. It verifies both have identical terminal account value while R2 reward does not exceed R1.

The tests do not train a policy or prove investment performance. A Gymnasium `Box(-inf, inf)` warning may still appear. This step does not resolve dividend/corporate-action accounting, historical tax schedules, or nontradable stale marks; treat these as pre-training data policy decisions.
