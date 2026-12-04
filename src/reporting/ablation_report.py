"""Descriptive synthesis of frozen one-factor contrasts; no new inference."""
import pandas as pd
import numpy as np
from src.reporting.inventory import require

PAIRS=[('reward',a+'_R2',a+'_R1') for a in ['PPO','A2C','DQN']]+[('reward',a,b) for a,b in [('R2L010_PPO_R2','PPO_R1'),('R2L025_PPO_R2','PPO_R1'),('R2L010_PPO_R2','PPO_R2'),('R2L025_PPO_R2','PPO_R2'),('R2L025_PPO_R2','R2L010_PPO_R2')]]+[('action','A0_'+a,a) for a in ['PPO_R1','PPO_R2','DQN_R1','DQN_R2']]+[('action','A2_DQN_R1','DQN_R1')]+[('state',a,'S0_'+a) for a in ['PPO_R1','PPO_R2','DQN_R1','DQN_R2']]
METRICS=['ceq_mean','mean_return_mean','mean_mdd_mean','mean_exposure_mean','mean_steps_mean','immediate_exit_rate_mean','pooled_noop_rate_mean']
def synthesize(v,o,b,s):
    v=v[v.checkpoint==102400].set_index('group'); o=o[o.role=='fixed'].set_index('group'); b=b[b.role=='fixed'].set_index('group')
    groups={g for _,a,c in PAIRS for g in (a,c)}
    for d in (v,o,b): require(d.index.is_unique and set(d.index)==groups,'group grid')
    require((o.checkpoint==102400).all(),'checkpoint')
    o=o.join(b[['mean_steps_mean','immediate_exit_rate_mean','allowed_no_fill_rate_mean','blocked_rate_mean']]); o['pooled_noop_rate_mean']=o.allowed_no_fill_rate_mean+o.blocked_rate_mean
    require(len(s)==68 and not s.duplicated(['left','right']).any() and (s.block_length==6).all() and (s.role=='fixed').all(),'primary grid')
    s=s.set_index(['left','right']); rows=[]
    for family,a,c in PAIRS:
        r=dict(family=family,left=a,right=c)
        for m in METRICS:
            for name,d in [('validation',v),('test',o)]: r[name+'_'+m+'_delta']=d.loc[a,m]-d.loc[c,m]
        q=s.loc[(a,c)]; require(abs(q.delta_ceq-r['test_ceq_mean_delta'])<1e-10,'CEQ parity')
        for k in ['ci_low','ci_high','p_raw','p_holm','reject_05']: r[k]=q[k]
        rows.append(r)
    return pd.DataFrame(rows),v[METRICS].add_prefix('validation_').join(o[METRICS].add_prefix('test_')).reset_index()
