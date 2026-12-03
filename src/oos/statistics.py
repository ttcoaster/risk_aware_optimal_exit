"""Synchronized calendar moving-block inference conditional on frozen seeds."""
import numpy as np
import pandas as pd
from src.experiments.configuration import require

def weights(n, length, repetitions, seed):
    require(1<=length<=n and repetitions>0,'bootstrap dimensions')
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,n-length+1,size=(repetitions,(n+length-1)//length))
    idx=(starts[:,:,None]+np.arange(length)).reshape(repetitions,-1)[:,:n]
    return np.stack([np.bincount(r,minlength=n) for r in idx])/n

def holm(p):
    p=np.asarray(p,float); require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'p values')
    order=np.argsort(p,kind='stable'); out=np.empty_like(p); out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p))))); return out

def ceq_samples(x,w,gamma=3.):
    # x: date x symbol x seed; w: replicate x date
    mu=w@x.mean(axis=1); second=w@(x*x).mean(axis=1)
    return (mu-gamma/2*np.maximum(0,second-mu*mu)).mean(axis=1)

def inference(left,right,w,confidence=.95):
    n=left.shape[0]; uniform=np.full((1,n),1/n)
    observed=float((ceq_samples(left,uniform)-ceq_samples(right,uniform))[0]); draws=ceq_samples(left,w)-ceq_samples(right,w)
    centered=draws-observed; alpha=1-confidence
    lo,hi=np.quantile(centered,[alpha/2,1-alpha/2]); p=(1+np.count_nonzero(np.abs(centered)>=abs(observed)-1e-15))/(len(draws)+1)
    return dict(delta_ceq=observed,ci_low=float(observed-hi),ci_high=float(observed-lo),p_raw=float(p),bootstrap_se=float(draws.std(ddof=1)))

def matrices(plan,rl,bm):
    cal=pd.DataFrame(plan['test_episodes']).sort_values(['start_index','symbol']); ids=cal.episode_id.tolist(); n=cal.start_index.nunique(); require(n==45 and len(ids)==360 and len(set(ids))==360,'calendar')
    def build(df,policies):
        require(not df.duplicated(['policy','episode_id']).any() and set(df.policy)==set(policies) and set(df.episode_id)==set(ids) and df.split.eq('test').all(),'input grid')
        out={}
        for p,g in df.groupby('policy'):
            g=g.set_index('episode_id').reindex(ids); require(len(g)==360 and np.isfinite(g.terminal_return).all() and g.symbol.tolist()==cal.symbol.tolist() and g.start_date.tolist()==cal.start_date.tolist() and g.last_execution_date.tolist()==cal.last_execution_date.tolist(),'calendar/return mismatch')
            out[p]=g.terminal_return.to_numpy().reshape(n,8)
        return out
    x=build(rl,[m['policy'] for m in plan['models']]+[b['id'] for b in plan['benchmarks']]); y=build(bm,{f"{m['family']}_{m['day']:02d}" for m in plan['exposure']['matches']}); roles=pd.DataFrame(plan['roles']); matches={(m['role'],m['policy'],m['family']):m['day'] for m in plan['exposure']['matches']}
    def get(role,group,left):
        if group in x: return x[group][:,:,None]
        if group in ('EM1','EM2','EM3'):
            return np.stack([y[f'{group}_{matches[role,p,group]:02d}'] for p in left],axis=2)
        rs=roles[(roles.role==role)&(roles.group==group)].sort_values('seed'); require(len(rs)==5 and set(rs.seed)=={7,17,29,42,53},'seed grid'); return np.stack([x[p] for p in rs.policy],axis=2)
    result=[]
    for c in plan['primary_contrasts']:
        role,a,b=c['role'],c['left'],c['right']; ps=roles[(roles.role==role)&(roles.group==a)].sort_values('seed').policy.tolist(); result.append((c,get(role,a,ps),get(role,b,ps)))
    require(len(result)==68 and len({(c['role'],c['left'],c['right']) for c,_,_ in result})==68,'contrast inventory'); return result

def evaluate(plan,rl,bm):
    cfg=plan['protocol']['bootstrap']; require(cfg['block_lengths']==[3,6,9] and cfg['repetitions']==5000 and cfg['seed']==42 and cfg['confidence']==.95 and plan['protocol']['risk_aversion']==3,'bootstrap config')
    ms=matrices(plan,rl,bm); rows=[]
    for length in cfg['block_lengths']:
        w=weights(45,length,cfg['repetitions'],cfg['seed']); batch=[dict(**c,block_length=length,**inference(a,b,w,cfg['confidence'])) for c,a,b in ms]; adj=holm([r['p_raw'] for r in batch]); rows.extend(dict(**r,p_holm=float(p),reject_05=bool(p<=.05),primary=length==cfg['primary_block_length']) for r,p in zip(batch,adj))
    return pd.DataFrame(rows)
