"""Frozen cost scenarios; no fitting or selection."""
from copy import deepcopy
import math
from src.experiments.configuration import require

def scenario(environment, multiplier):
    require(multiplier in (.5,1.,2.),'invalid multiplier')
    e=deepcopy(environment)
    require(set(e['costs'])=={'commission_rate','sell_tax_rate','slippage_rate'},'cost keys')
    e['costs']={k:float(v)*multiplier for k,v in e['costs'].items()}
    require(all(math.isfinite(v) and 0<=v<1 for v in e['costs'].values()),'invalid costs')
    return e

def summarize_cost(plan, rl, bm, multiplier):
    import pandas as pd
    from src.oos.exposure import compare
    from src.oos.evaluation import group_rows
    from src.evaluation.engine import summarize
    ids=set(rl.episode_id)
    s=pd.DataFrame(summarize(rl.to_dict('records'))[0])
    b1=rl[rl.policy=='B1'].set_index('episode_id').terminal_return
    s=s.merge(rl.assign(excess=rl.terminal_return-rl.episode_id.map(b1)).groupby('policy').excess.mean().rename('mean_excess_b1'),on='policy')
    r,g=group_rows(s.to_dict('records'),plan['roles'])
    m,_,eg,bs=compare(plan,rl,bm,ids)
    costs=rl.groupby('policy').cost_fraction.mean().rename('mean_cost_fraction')
    s=s.merge(costs,on='policy'); r=r.merge(costs,on='policy'); g=g.merge(r.groupby(['role','group','checkpoint']).mean_cost_fraction.mean().reset_index(),on=['role','group','checkpoint'])
    return {k:v.assign(cost_multiplier=multiplier) for k,v in dict(policy_summary=s,role_summary=r,group_summary=g,exposure_matches=m,exposure_summary=eg,candidate_summary=bs).items()}
