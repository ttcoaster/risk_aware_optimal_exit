# E1 v0.5 — STEP 3-5: market edge-case verification

**Scope:** test and audit only; do not replace existing `src/envs/accounting.py`, `src/envs/rewards.py`, or `src/envs/optimal_exit_env.py`.

Copy `tests/test_market_edge_cases.py` and `scripts/audit_market_edge_cases.py` into the project root's respective folders. Run these commands in PowerShell from `C:\Users\jd091\risk_aware_optimal_exit`:

```powershell
conda activate optimal-risk-exit
python -m unittest discover -s tests -p test_market_edge_cases.py -v
python -m unittest discover -s tests -p "test_*.py" -v
python -m scripts.audit_market_edge_cases
```

Expected: 8 new tests, 51 total tests assuming prior 43 unchanged. The data audit reports counts, not guaranteed zero suspensions. It does **not** assert that all corporate actions, distributions, or adjusted-price conventions are correct.

## Important boundaries

- On a nontradable next row, sell orders are cancelled, not queued; the episode clock still advances.
- Nontradable observations reuse the most recent valid price features; portfolio valuation uses that row's positive `Close`, which may be stale. This is a **modeling assumption**, not a reliable market exit price.
- Terminal holdings remain unsold and are marked at the last row's `Close`, without liquidation costs.
- `Tradable` based on daily volume/price is a coarse proxy for executable next-open orders. It does not establish actual auction liquidity or price limits.
- Corporate actions: adjusted historical price data may require synthetic share units or an explicit share-count adjustment. Cash dividends and delisting proceeds require additional data. **No automatic repair or dividend treatment is included in STEP 3-5.**
- Do not train on episodes spanning unresolved corporate-action discontinuities until an accounting convention has been verified.

After all commands pass, inspect audit counts and decide whether to add an exclusion flag / explicit corporate-action adjustment before training.
