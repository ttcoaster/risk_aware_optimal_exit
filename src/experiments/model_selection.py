"""Exploratory validation selection; retain every seed, never access test outcomes."""
import pandas as pd
import numpy as np

SEEDS={42,7,17,29,53}
STEPS={20480,51200,102400}

def select(summary):
    rl=summary[summary.checkpoint.notna()].copy()
    expected={(a,r,s,t) for a in ('PPO','A2C','DQN') for r in ('R1','R2') for s in SEEDS for t in STEPS}
    keys=['algorithm','reward','training_seed','checkpoint']
    if len(rl)!=90 or set(map(tuple,rl[keys].to_numpy()))!=expected or not np.isfinite(rl.ceq).all(): raise ValueError('selection grid')
    g=rl.groupby(['algorithm','reward','checkpoint']).ceq.agg(['mean','std']).reset_index()
    chosen=g.sort_values(['algorithm','reward','mean','checkpoint'],ascending=[True,True,False,True]).groupby(['algorithm','reward']).head(1)
    return chosen.reset_index(drop=True)

def audit_episodes(e,s,ids):
    if set(e.split)!={'validation'} or e.duplicated(['policy','episode_id']).any() or len(e)!=98*376 or len(s)!=98 or s.policy.duplicated().any() or set(e.policy)!=set(s.policy): raise ValueError('evaluation grid')
    if any(set(g.episode_id)!=ids for _,g in e.groupby('policy')): raise ValueError('episode identity')
    if not np.isfinite(e[['terminal_return','mdd','mean_stock_weight']]).all().all(): raise ValueError('nonfinite metrics')
    g=e.groupby('policy'); mean=g.terminal_return.mean(); var=g.terminal_return.var(ddof=0); ref=s.set_index('policy').loc[mean.index]
    for name,v in [('mean_return',mean),('variance',var),('ceq',mean-1.5*var),('mean_mdd',g.mdd.mean()),('mean_exposure',g.mean_stock_weight.mean())]:
        if not np.allclose(ref[name],v,rtol=1e-9,atol=1e-10): raise ValueError('metric mismatch '+name)
