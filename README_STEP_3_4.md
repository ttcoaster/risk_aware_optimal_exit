# STEP 3-4: R1/R2 Reward

Copy `src/envs/rewards.py`, `src/envs/optimal_exit_env.py`, `tests/test_rewards.py` into project root, preserving directories. The environment file replaces the previous STEP 3-2 version; back up or `git diff` before replacing.

Run in PowerShell at project root:

```powershell
conda activate optimal-risk-exit
python -m unittest discover -s tests -p test_rewards.py -v
python -m unittest discover -s tests -p "test_*.py" -v
```

Expected: 8 new reward tests, 43 total tests (35 existing + 8 new), if no other tests were added.

Use `OptimalExitEnv(frame, reward_config=RewardConfig(mode="R2", drawdown_lambda=0.5))` after `from src.envs.rewards import RewardConfig`. Default remains R1, so previous callers should continue working.

`info` now includes `reward_mode`, `log_return`, `drawdown`, `drawdown_increase`, `risk_penalty`, `peak_value`. R2 does not change execution, accounting, or terminal valuation. Lambda 0.5 is an illustrative starting parameter, not a validated optimum. Select lambda using training/validation only, never test performance.

Caution: The environment implementation is based on the previous STEP 3-2 archive; if you edited that file after receiving it, inspect the diff and merge changes instead of overwriting them.
