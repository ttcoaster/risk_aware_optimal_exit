"""Frozen test inference; no selection or fitting."""
from src.experiments.configuration import require

def validate_grid(rows, policies, ids, split):
    keys={(r['policy'],r['episode_id']) for r in rows}
    require(len(rows)==len(keys) and keys=={(p,e) for p in policies for e in ids},'episode grid')
    require(all(r['split']==split for r in rows),'split mismatch')

def build_env(loader, scaler, e, settings, split):
    from src.envs.training_env import TrainingEnv
    from src.envs.finite_horizon import FiniteHorizon
    from src.envs.accounting import CostConfig
    from src.envs.rewards import RewardConfig
    from src.envs.action_ablation import make_action_env
    from src.envs.state_ablation import make_state_env
    require(settings['state'] in ('S0','S1') and settings['action'] in ('A0','A1','A2'),'variant')
    env=TrainingEnv(loader,scaler,split=split,initial_shares=e['initial_shares'],costs=CostConfig(**e['costs']),reward_config=RewardConfig(mode=settings['reward'],drawdown_lambda=settings['drawdown_lambda']))
    if settings['state']=='S0': env=make_state_env(env)
    if settings['action']!='A1': env=make_action_env(env,settings['action'])
    return FiniteHorizon(env)

def group_rows(summary, roles):
    import pandas as pd
    s=pd.DataFrame(summary); r=pd.DataFrame(roles).merge(s,on='policy',validate='many_to_one')
    require(len(r)==len(roles),'role join')
    metrics=['ceq','mean_return','mean_mdd','mean_exposure','cvar_loss','mean_excess','mean_excess_b1']
    g=r.groupby(['role','group','checkpoint']); require(g.seed.nunique().eq(5).all(),'seed grid')
    a=g[metrics].agg(['mean','std']); a.columns=['_'.join(c) for c in a.columns]
    return r,a.reset_index()
