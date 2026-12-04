"""Descriptive analysis of already recorded OOS trajectories."""
import numpy as np
import pandas as pd

def classify(t):
    t=t.sort_values(['policy','episode_id','step']).copy()
    keys=['policy','episode_id']; g=t.groupby(keys,sort=False)
    assert not t.duplicated(keys+['step']).any(), 'duplicate step'
    assert (t.step==g.cumcount()+1).all(), 'step sequence'
    t['before']=g.shares.shift().fillna(100)
    assert (t.before-t.shares==t.shares_sold).all(), 'share accounting'
    req=t.requested_action>0; fill=t.shares_sold>0; allowed=t.execution_allowed
    assert not (fill & (~req | ~allowed)).any(), 'invalid fill'
    t['outcome']=np.select([~req,fill,~allowed],['hold','fill','blocked'],default='allowed_no_fill')
    t['remapped']=t.requested_action!=t.action
    return t

def summarize(t,e):
    keys=['policy','episode_id']; g=t.groupby(keys)
    a=g.size().rename('trace_steps').to_frame()
    for name in ['hold','fill','blocked','allowed_no_fill']:
        a[name]=t.outcome.eq(name).groupby([t.policy,t.episode_id]).sum()
    a['remapped']=g.remapped.sum(); a['last_shares']=g.shares.last()
    a=a.reset_index().merge(e,on=keys,validate='one_to_one')
    assert len(a)==len(e)==len(g), 'episode grid'
    assert (a.trace_steps==a.steps).all() and (a.fill==a.fills).all(), 'step/fill parity'
    assert (a.fill+a.blocked+a.allowed_no_fill==a.sell_requests).all(), 'request parity'
    assert (a.blocked==a.cancelled_orders).all(), 'cancel parity'
    assert np.allclose(a.last_shares/100,a.remaining_fraction), 'remaining parity'
    return a

def aggregate(a,roles):
    p=a.groupby('policy')[['trace_steps','hold','fill','blocked','allowed_no_fill','remapped','sell_requests']].sum().reset_index()
    for k in ['fill','blocked','allowed_no_fill']:
        p[k+'_rate']=p[k]/p.sell_requests.replace(0,np.nan)
    p['immediate_exit_rate']=a.exit_100_step.eq(1).groupby(a.policy).mean().reindex(p.policy).to_numpy()
    p['mean_steps']=a.groupby('policy').steps.mean().reindex(p.policy).to_numpy()
    r=roles[['role','group','seed','policy']].merge(p,on='policy',validate='many_to_one'); assert len(r)==170
    cols=['fill_rate','blocked_rate','allowed_no_fill_rate','immediate_exit_rate','mean_steps','remapped']
    g=r.groupby(['role','group'])[cols]; s=pd.concat([g.mean().add_suffix('_mean'),g.std().add_suffix('_std'),g.count().add_suffix('_count')],axis=1).reset_index()
    return p,r,s
