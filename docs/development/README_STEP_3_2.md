# STEP 3-2

Copy `src/envs/optimal_exit_env.py` and `tests/test_optimal_exit_env.py` into the corresponding project directories. Keep the existing `src/envs/accounting.py` unchanged.

Run:

```powershell
conda activate optimal-risk-exit
python -m unittest discover -s tests -p test_optimal_exit_env.py -v
python -m unittest discover -s tests -p "test_*.py" -v
```

Real-data smoke test (from project root):

```powershell
@'
import pandas as pd
from src.envs.optimal_exit_env import OptimalExitEnv
m = pd.read_csv('data/processed/episodes/episode_manifest.csv', dtype={'symbol': str})
e = m[(m['symbol']=='005930') & (m['split']=='test')].iloc[0]
d = pd.read_parquet('data/processed/s1/005930_s1.parquet')
start = d.index.get_loc(pd.Timestamp(e['start_date']))
window = d.iloc[start:start+int(e['decision_steps'])+1]
env = OptimalExitEnv(window, horizon=int(e['decision_steps']), initial_shares=100)
obs, info = env.reset()
print('observation:', obs.shape, 'initial value:', info['initial_value'])
for _ in range(env.horizon):
    obs, reward, terminated, truncated, info = env.step(0)
    if terminated or truncated: break
print('done:', terminated, truncated, 'remaining:', info['shares_remaining'], 'terminal:', info['terminal_value'])
'@ | python -
```

Caveats: R1 only; R2 pending. No carry-forward of unfilled orders. No terminal liquidation. Price series are adjusted; corporate actions/dividends require further validation before interpreting economic returns. Market value on a non-trading day uses the source close as a provisional mark.
