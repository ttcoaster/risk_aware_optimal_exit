"""Descriptive learning diagnostics; no training or test inference."""
import numpy as np
import pandas as pd
BUDGET=102400
GRID=np.arange(1024,BUDGET+1,1024)
METRICS={'PPO':['train/approx_kl','train/clip_fraction','train/value_loss','train/entropy_loss','train/explained_variance','train/policy_gradient_loss'], 'A2C':['train/value_loss','train/entropy_loss','train/explained_variance','train/policy_loss'], 'DQN':['rollout/exploration_rate','train/loss']}
def check(ok,msg):
    if not ok: raise ValueError(msg)
def monitor(df):
    a=df[['r','l','t']].to_numpy(float); check(len(a)>0 and np.isfinite(a).all(),'invalid monitor')
    r,l,t=a.T; check(((l>=1)&(l<=60)&(l==np.floor(l))).all() and (np.diff(t)>=0).all(),'invalid episode length/time')
    x=l.cumsum(); check(0<=BUDGET-x[-1]<60,'monitor budget')
    out=[]
    for end in GRID:
        mask=(x>end-1024)&(x<=end); out.append(dict(transition=end,episode_reward=r[mask].mean(),episode_length=l[mask].mean(),episodes=int(mask.sum()),one_step_rate=(l[mask]==1).mean()))
    return pd.DataFrame(out)
def progress(df,algorithm):
    x=df['time/total_timesteps'].to_numpy(float); check(len(x)>0 and np.isfinite(x).all() and (np.diff(x)>0).all() and x[0]>0 and x[-1]<=BUDGET and BUDGET-x[-1]<128,'progress budget/order')
    out=[]
    for metric in METRICS[algorithm]:
        y=pd.to_numeric(df[metric],errors='raise').to_numpy(float); check(not np.isinf(y).any() and np.isfinite(y).any(),metric)
        for end in GRID:
            mask=(x>end-1024)&(x<=end)&np.isfinite(y); out.append(dict(transition=end,metric=metric,value=y[mask].mean() if mask.any() else np.nan,observations=int(mask.sum())))
    return pd.DataFrame(out)
def validation(g):
    check(len(g)==376 and g.episode_id.nunique()==376 and (g.split=='validation').all(),'validation grid')
    cols=['terminal_return','mdd','mean_stock_weight','steps','remaining_fraction','sell_requests','fills']; a=g[cols].to_numpy(float); check(np.isfinite(a).all(),'validation nonfinite')
    r=g.terminal_return; req=g.sell_requests.sum(); return dict(ceq=r.mean()-1.5*r.var(ddof=0),mean_return=r.mean(),mean_mdd=g.mdd.mean(),mean_exposure=g.mean_stock_weight.mean(),mean_steps=g.steps.mean(),immediate_exit_rate=((g.steps==1)&(g.remaining_fraction==0)).mean(),full_exit_rate=(g.remaining_fraction==0).mean(),pooled_noop_rate=1-g.fills.sum()/req if req else np.nan)
def aggregate(df,keys,cols):
    return df.groupby(keys,sort=True)[cols].agg(['mean','std','count']).pipe(lambda d:d.set_axis(['_'.join(c) for c in d.columns],axis=1)).reset_index()
