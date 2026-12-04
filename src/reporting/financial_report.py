"""Read-only synthesis of frozen financial results."""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

PLAN='3d693ce0a8c7b6bdd5fd35f544031cdec522a0f883d9a72b6c8b1ab51a96a12b'
BENCH=['B0','B1','B2','B3','B4','B5','B6','B7','TR03']
METRICS=['ceq','mean_return','mean_mdd','mean_exposure','cvar_loss']
def require(ok,msg):
    if not ok: raise ValueError(msg)
def digest(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read_run(folder, names, frozen=False):
    j=json.loads((folder/'run.json').read_text(encoding='utf-8-sig'))
    require(j['status']=='PASS','upstream status')
    if frozen: require(j['plan_hash']==PLAN and j['split']=='test' and j['test_evaluated'] is True and not j.get('integration',False),'frozen protocol')
    else: require(j['training_performed'] is False and j['new_test_evaluation'] is False,'report scope')
    for n in names: require(digest(folder/n)==j['output_hashes'][n],f'hash mismatch: {folder/n}')
    return j,{n:pd.read_csv(folder/n,dtype={'subgroup':str}) for n in names}
def grid(d,keys,n):
    require(len(d)==n and not d.duplicated(keys).any(),f'grid {keys}: {len(d)}')
def parity(a,b,keys,cols):
    x=a.set_index(keys)[cols].sort_index(); y=b.set_index(keys)[cols].sort_index()
    require(x.index.equals(y.index) and np.allclose(x,y,rtol=0,atol=1e-10),'parity mismatch')
def build(g,s,v,p,c,e,u,counts,ab):
    grid(g,['role','group'],34); grid(s,['policy'],149); grid(v,['group','checkpoint'],51)
    fixed=g[g.role=='fixed'].copy(); require(len(fixed)==17 and (fixed.checkpoint==102400).all(),'fixed checkpoint')
    b=s[s.policy.isin(BENCH)].copy(); require(set(b.policy)==set(BENCH) and (b.n==360).all(),'benchmarks')
    val=v[v.checkpoint==102400][['group','ceq_mean']].rename(columns={'ceq_mean':'validation_ceq'})
    performance=g.merge(val,on='group',how='left',validate='many_to_one'); performance.loc[performance.role!='fixed','validation_ceq']=np.nan
    for k in ['B0','B1','B3','B6']: performance['delta_ceq_'+k]=performance.ceq_mean-float(b.loc[b.policy==k,'ceq'].iloc[0])
    grid(p,['left','right'],68); require((p.block_length==6).all() and (p.role=='fixed').all(),'primary protocol')
    require(p.p_holm.between(0,1).all() and p.p_raw.between(0,1).all(),'p values')
    grid(c,['role','group','cost_multiplier'],102); require(set(c.cost_multiplier)=={.5,1.,2.},'cost grid')
    parity(g,c[c.cost_multiplier==1],['role','group'],['ceq_mean'])
    grid(e,['role','group','family','cost_multiplier'],306)
    require(set(e.family)=={'EM1','EM2','EM3'},'exposure families')
    grid(u,['axis','subgroup','role','group'],646); grid(counts,['axis','subgroup'],19)
    parity(g,u[u.axis=='all'],['role','group'],['ceq_mean'])
    grid(ab,['left','right'],17)
    parity(ab.rename(columns={'test_ceq_mean_delta':'delta_ceq'}),p.merge(ab[['left','right']],on=['left','right']),['left','right'],['delta_ceq','p_holm'])
    reversals=int((ab.validation_ceq_mean_delta*ab.test_ceq_mean_delta<0).sum())
    em=e[(e.role=='fixed')&(e.family=='EM1')&(e.cost_multiplier==1)]
    require(len(em)==17,'EM1 grid')
    facts={'primary_contrasts':68,'raw_rejections':int((p.p_raw<.05).sum()),'holm_rejections':int((p.p_holm<.05).sum()),'ablation_reversals':reversals,'ablation_contrasts':17,'em1_positive_groups':int((em.delta_ceq>0).sum()),'em1_mean_delta_ceq':float(em.delta_ceq.mean()),'em1_mean_match_rate':float(em.within_1pp.mean())}
    return {'rl_performance':performance,'benchmark_performance':b,'primary_statistics':p,'cost_sensitivity':c,'exposure_comparison':e,'subgroup_performance':u.merge(counts,on=['axis','subgroup'],validate='many_to_one')},facts
