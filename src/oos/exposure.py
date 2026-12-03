"""Frozen schedules only: never calibrate on test outcomes."""
import numpy as np
import pandas as pd
from src.experiments.configuration import require
from src.evaluation.metrics import distribution_metrics
from src.evaluation.exposure_matching import schedule

COLS=['terminal_return','mdd','mean_stock_weight']
def inventory(plan):
    e=plan['exposure']; require(e['schedule_version']==1 and e['random_seed']==plan['evaluation_seed'],'schedule seed/version')
    roles={(r['role'],r['policy']):r for r in plan['roles']}; matches=e['matches']; keys={(m['role'],m['policy'],m['family']) for m in matches}
    require(len(matches)==len(keys)==3*len(roles) and keys=={(*r,f) for r in roles for f in ('EM1','EM2','EM3')},'match grid')
    require(all(type(m['day']) is int and 1<=m['day']<=61 and type(m['within_1pp']) is bool for m in matches),'match values')
    return sorted({(m['family'],m['day']) for m in matches})

def actual_day(family,day,eid,seed):
    events=schedule(family,day,eid,seed)
    return events[0][0] if events else 61

def stats(g):
    require(np.isfinite(g[COLS]).all().all(),'nonfinite metrics')
    return dict(**distribution_metrics(g.terminal_return),mean_mdd=float(g.mdd.mean()),mean_exposure=float(g.mean_stock_weight.mean()))

def compare(plan,rl,bm,ids):
    inv=inventory(plan); roles={(r['role'],r['policy']):r for r in plan['roles']}
    require(not bm.duplicated(['family','day','episode_id']).any() and set(zip(bm.family,bm.day))==set(inv),'benchmark grid')
    require(not rl.duplicated(['policy','episode_id']).any(),'RL duplicates')
    x={p:g.set_index('episode_id').sort_index() for p,g in rl.groupby('policy')}; y={(f,int(d)):g.set_index('episode_id').sort_index() for (f,d),g in bm.groupby(['family','day'])}
    require(all(set(g.index)==ids for g in [*x.values(),*y.values()]),'episode alignment')
    xs={p:stats(g) for p,g in x.items()}; ys={k:stats(g) for k,g in y.items()}; matches=[]; pairs=[]
    for m in plan['exposure']['matches']:
        r=roles[m['role'],m['policy']]; k=(m['family'],m['day']); a,b=xs[m['policy']],ys[k]; gap=a['mean_exposure']-b['mean_exposure']; z=x[m['policy']][COLS]-y[k][COLS]
        matches.append(dict(**r,family=k[0],day=k[1],random_seed=plan['exposure']['random_seed'],validation_within_1pp=m['within_1pp'],rl_exposure=a['mean_exposure'],benchmark_exposure=b['mean_exposure'],exposure_gap=gap,abs_exposure_gap=abs(gap),within_1pp=abs(gap)<=plan['protocol']['exposure_tolerance'],rl_ceq=a['ceq'],benchmark_ceq=b['ceq'],delta_ceq=a['ceq']-b['ceq'],delta_return=a['mean_return']-b['mean_return'],delta_mdd=a['mean_mdd']-b['mean_mdd'],delta_cvar_loss=a['cvar_loss']-b['cvar_loss']))
        z=z.rename(columns=dict(zip(COLS,['delta_return','delta_mdd','delta_exposure']))).reset_index(); z=z.assign(role=r['role'],policy=r['policy'],family=k[0],day=k[1]); pairs.append(z)
    m=pd.DataFrame(matches); p=pd.concat(pairs,ignore_index=True); require(len(p)==len(m)*len(ids),'pair count')
    cols=['rl_exposure','benchmark_exposure','exposure_gap','abs_exposure_gap','within_1pp','validation_within_1pp','rl_ceq','benchmark_ceq','delta_ceq','delta_return','delta_mdd','delta_cvar_loss']; g=m.groupby(['role','group','family'])[cols].mean().reset_index()
    return m,p,g,pd.DataFrame([dict(family=f,day=d,**v) for (f,d),v in ys.items()])
