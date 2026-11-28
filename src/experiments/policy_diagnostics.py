"""Validation-only diagnostics; no model selection or inference."""
import numpy as np
import pandas as pd

def check(ok,msg):
    if not ok: raise ValueError(msg)

def diagnose(e,s,ids):
    names={f'{a}_{r}_seed{k}_{t}' for a in ('PPO','A2C','DQN') for r in ('R1','R2') for k in (42,7,17,29,53) for t in (20480,51200,102400)}|{f'B{i}' for i in range(8)}
    check(set(e.policy)==set(s.policy)==names and len(ids)==376,'policy grid')
    check(set(e.split)==set(s.split)=={'validation'},'split')
    for x,key in [(e,['policy','episode_id']),(s,['policy','episode_id','step'])]:
        check(not x.duplicated(key).any(),'duplicate')
    check(e.groupby('policy').episode_id.apply(lambda x:set(x)==ids).all(),'episode grid')
    keys=['policy','episode_id']; s=s.sort_values(keys+['step']).copy(); g=s.groupby(keys,sort=False)
    check(s.step.eq(g.cumcount()+1).all(),'step sequence')
    prev=g.shares.shift().fillna(100); qty=np.floor(prev*s.action.map({0:0,1:.25,2:.5,3:.75,4:1}))
    check(qty.notna().all() and s.shares_sold.eq(qty.where(s.execution_allowed,0)).all() and s.shares.eq(prev-s.shares_sold).all(),'execution')
    s['request']=s.action.ne(0); s['rounding']=s.request & qty.eq(0); s['blocked']=s.request & qty.gt(0) & ~s.execution_allowed; s['fill']=s.shares_sold.gt(0); s['one_share']=prev.eq(1)
    s['holding']=pd.cut(prev,[0,1,10,50,100],labels=['1','2-10','11-50','51-100'])
    check(s.holding.notna().all(),'holding')
    counts=s.groupby(keys).agg(n=('step','size'),last=('shares','last'),value=('value','last'),reward=('reward','sum'),penalty=('risk_penalty','sum'))
    j=e.set_index(keys).join(counts,how='outer'); check(j.n.eq(j.steps).all() and np.allclose(j['last']/100,j.remaining_fraction) and np.allclose(j.value,j.terminal_value) and np.allclose(j.reward,j.reward_sum) and np.allclose(j.penalty,j.risk_penalty),'trace mismatch')
    check((s.request.astype(int)==s.rounding.astype(int)+s.blocked.astype(int)+s.fill.astype(int)).all(),'request decomposition')
    actions=s.groupby(['policy','holding','action'],observed=True).size().rename('count').reset_index()
    execution=s.groupby('policy')[['request','rounding','blocked','fill','one_share']].sum(); execution['steps']=s.groupby('policy').size(); execution['noop_per_request']=(execution.rounding+execution.blocked)/execution.request.replace(0,np.nan)
    b=e[e.policy=='B1'].set_index('episode_id').terminal_return; e=e.copy(); e['excess_b1']=e.terminal_return-e.episode_id.map(b); e['b1_equal']=np.isclose(e.excess_b1,0,atol=1e-10,rtol=0); e['immediate']=e.exit_100_step.eq(1); e['one_share']=e.remaining_fraction.eq(.01)
    e['year']=e.episode_id.str.extract(r'(\d{4})\d{4}$')[0]; check(e.year.notna().all(),'year')
    metrics={'mean_return':('terminal_return','mean'),'excess_b1':('excess_b1','mean'),'mdd':('mdd','mean'),'exposure':('mean_stock_weight','mean'),'b1_equal':('b1_equal','mean'),'immediate':('immediate','mean'),'one_share':('one_share','mean'),'full_exit':('full_exit','mean'),'penalty':('risk_penalty','mean')}
    tables={'execution':execution.reset_index(),'holding_actions':actions,'policy':e.groupby('policy').agg(**metrics).reset_index(),'symbol':e.groupby(['policy','symbol']).agg(**metrics).reset_index(),'year':e.groupby(['policy','year']).agg(**metrics).reset_index()}
    p=tables['policy']; rl=p[p.policy.str.startswith(('PPO','A2C','DQN'))].copy(); rl[['algorithm','reward','seed','checkpoint']]=rl.policy.str.extract(r'^(PPO|A2C|DQN)_(R[12])_seed(\d+)_(\d+)$'); cols=list(metrics); a=rl.pivot(index=['algorithm','seed','checkpoint'],columns='reward',values=cols); d=a.xs('R2',axis=1,level=1)-a.xs('R1',axis=1,level=1); tables['reward_pairs']=d.reset_index(); return tables
