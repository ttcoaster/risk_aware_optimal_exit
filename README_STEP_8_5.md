# STEP 8-5: Frozen transaction cost sensitivity
All three cost rates scaled together by 0.5, 1, 2. No training or test calibration. Re-infer under changed costs, preserving frozen checkpoints, deterministic actions, seeds, calendar and schedules. Full 1x scenario reuses verified OOS results and checks group CEQ and EM CEQ parity. Integration uses three validation episodes, 17 model variants, nine benchmarks and three schedules at all three costs; no test inference. Full results are descriptive, not a new primary hypothesis family. No change to frozen source files. Run from project root:

`python -m unittest discover -s tests -p test_oos_costs.py -v`

`python -m scripts.evaluate_oos_costs --run-id costsint85 --integration`

`python -m scripts.evaluate_oos_costs --run-id costs85`

Outputs under artifacts/oos_costs. Existing output or partial directory is rejected. No resume support. Keep original OOS artifacts. Full run writes compact episode metrics (not step traces), policy/role/group summaries, candidate summaries, exposure matches and group summaries. Cost scenario 1x is reused, not independently re-inferred. No historical fee reconstruction or liquidity-dependent slippage. All comparisons conditional on the frozen model and fixed sample.
