# STEP 7-4 State ablation
S0 zeros the first five normalized market features on every reset and step, retaining the four account/time/drawdown features and original 9D observation space. A1 actions, reward, costs, seeds and budget unchanged. S0 still indirectly observes price movements through account state. Existing baseline is reused; no test evaluation.

Run from repository root in optimal-risk-exit:
```
python -m unittest discover -s tests -p test_state_ablation.py -v
python -m unittest discover -s tests -p "test_*.py" -v
python -m scripts.run_state_ablation --plan-id ablation71 --run-id stateint74 --integration
python -m scripts.run_state_ablation --plan-id ablation71 --run-id state74
python -m scripts.evaluate_state_ablation --training-run state74 --run-id stateval74
```
Integration: 20 jobs, 40960 steps, 40 checkpoints. Full: 20 jobs, 2048000 steps, 60 checkpoints. Evaluation: 122 policies, 45872 episodes, 22560 new; paired_state.csv contains S0 minus S1 matched differences. steps.csv contains new traces only. Selection is maximum mean seed CEQ with earliest checkpoint tie-break; all five seeds retained. Requires existing baseline artifacts and locally corrected RNG-isolated checkpoint tracker from STEP 6-3. No automatic resume; use new run IDs for retries. Unit tests and syntax checked, actual Gymnasium/SB3 integration not run in build environment.
