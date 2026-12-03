"""Final read-only audit of frozen OOS artifacts; no model inference."""
import pandas as pd
import numpy as np
from src.experiments.configuration import require,digest
from src.experiments.oos_protocol import read,check_hash,verify_oos_plan

EXPECTED='3d693ce0a8c7b6bdd5fd35f544031cdec522a0f883d9a72b6c8b1ab51a96a12b'
SPECS={
'oos_evaluation':{'episodes':53640,'steps':1368528,'summary':149,'paired_b0':53640,'role_summary':170,'group_summary':34},
'oos_exposure':{'candidate_episodes':34920,'candidate_summary':97,'matches':510,'paired_exposure':183600,'group_summary':102},
'oos_statistics':{'bootstrap':204,'primary':68},
'oos_costs':{'episodes':160920,'candidate_episodes':104760,'candidate_summary':291,'exposure_matches':1530,'exposure_summary':306,'group_summary':102,'policy_summary':447,'role_summary':510},
'oos_subgroups':{'subgroup_counts':19,'policy_summary':2831,'role_summary':3230,'group_summary':646,'exposure_matches':9690,'exposure_summary':1938}}

def grid(df,policies,ids,extra=()):
    keys=list(extra)+['policy','episode_id']; require(not df.duplicated(keys).any(),'duplicate episode grid')
    require(set(df.policy)==set(policies) and set(df.episode_id)==set(ids) and df.split.eq('test').all(),'episode grid identity')
    require(df.groupby(list(extra)+['policy']).size().eq(len(ids)).all(),'episode grid size')
    require(np.isfinite(df.terminal_return).all(),'nonfinite return')

def parity(a,b,keys,col):
    x=a.set_index(keys)[col]; y=b.set_index(keys)[col]
    require(x.index.is_unique and y.index.is_unique and set(x.index)==set(y.index),'parity keys')
    err=float((x-y).abs().max()); require(np.isfinite(err) and err<1e-10,'parity '+col); return err

def audit(root,plan_id,ids):
    folder=root/'artifacts/oos_plans'/plan_id; plan=verify_oos_plan(root,folder); require(plan['plan_hash']==EXPECTED,'plan identity')
    hashes={}; rows={}; tables={}; runs={}
    links=['oos_run','exposure_run','statistics_run','costs_run']
    for i,((stage,spec),rid) in enumerate(zip(SPECS.items(),ids)):
        path=root/'artifacts'/stage/rid; r=read(path/'run.json'); runs[stage]=r
        require(r['status']=='PASS' and r['split']=='test' and r['test_evaluated'] is True and not r.get('integration',False) and r['plan_hash']==EXPECTED,'run status '+stage)
        for j in range(i): require(r[links[j]]==ids[j],'run linkage '+stage)
        require(set(r['output_hashes'])=={k+'.csv' for k in spec},'output inventory '+stage)
        for k,h in {**r['source_hashes'],**{(path/k).relative_to(root).as_posix():v for k,v in r['output_hashes'].items()},(path/'run.json').relative_to(root).as_posix():digest(path/'run.json')}.items():
            check_hash(root,k,h); require(k not in hashes or hashes[k]==h,'conflicting hash'); hashes[k]=h
        for k,n in spec.items():
            f=path/(k+'.csv'); count=sum(len(c) for c in pd.read_csv(f,chunksize=100000)); require(count==n,'row count '+stage+'/'+k); rows[stage+'/'+k]=count
            if k!='steps' and k!='paired_exposure' and k!='paired_b0': tables[stage,k]=pd.read_csv(f,dtype={'symbol':str})
    base,exp,st,cost,sub=SPECS
    require(runs[exp]['calibration']=='validation_frozen' and runs[exp]['matches']==510,'exposure calibration')
    require(runs[sub]['descriptive_only'] is True,'subgroup protocol')
    require([s['multiplier'] for s in runs[cost]['scenarios']]==[.5,1.,2.],'cost scenarios')
    cal=plan['test_episodes']; eids={x['episode_id'] for x in cal}; ps={m['policy'] for m in plan['models']}|{b['id'] for b in plan['benchmarks']}; bs={f"{m['family']}_{m['day']:02d}" for m in plan['exposure']['matches']}
    require(len(eids)==360 and len(ps)==149 and len(bs)==97,'plan grid')
    for m in plan['models']: check_hash(root,m['path'],m['model_sha256'])
    for stage,k,p in [(base,'episodes',ps),(exp,'candidate_episodes',bs),(cost,'episodes',ps),(cost,'candidate_episodes',bs)]:
        df=tables[stage,k]; extra=['cost_multiplier'] if stage==cost else []; grid(df,p,eids,extra)
        if extra: require(set(df.cost_multiplier)=={.5,1.,2.} and df.groupby('cost_multiplier').policy.nunique().eq(len(p)).all(),'cost grid')
    boot=tables[st,'bootstrap']; primary=tables[st,'primary']; keys=['role','left','right','block_length']; require(not boot.duplicated(keys).any() and set(boot.block_length)=={3,6,9},'bootstrap grid')
    contrasts={(c['role'],c['left'],c['right'],l) for c in plan['primary_contrasts'] for l in (3,6,9)}; require(set(boot[keys].itertuples(index=False,name=None))==contrasts,'contrast identity')
    from src.oos.statistics import holm
    for _,b in boot.groupby('block_length'): require(np.allclose(holm(b.p_raw),b.p_holm,rtol=0,atol=1e-12),'Holm parity')
    for col in ['delta_ceq','p_raw','p_holm','ci_low','ci_high']: parity(primary,boot.query('block_length==6'),keys,col)
    errors={}
    for stage,k,ref,refk,filter_,key,col in [(sub,'group_summary',base,'group_summary',"axis=='all'",['role','group'],'ceq_mean'),(sub,'exposure_summary',exp,'group_summary',"axis=='all'",['role','group','family'],'delta_ceq'),(cost,'group_summary',base,'group_summary','cost_multiplier==1',['role','group'],'ceq_mean'),(cost,'exposure_summary',exp,'group_summary','cost_multiplier==1',['role','group','family'],'delta_ceq')]:
        errors[stage+'/'+k]=parity(tables[stage,k].query(filter_),tables[ref,refk],key,col)
    verify_oos_plan(root,folder)
    for k,h in hashes.items(): check_hash(root,k,h)
    return dict(status='PASS',plan_hash=EXPECTED,split='test',test_evaluated=True,models_byte_verified=140,rows=rows,parity_max_errors=errors,primary_rejections=int((primary.p_holm<=.05).sum()),source_hashes=hashes,limitations=['STEP 8-1 README described percentile CI; STEP 8-4 implemented basic CI. YAML did not specify CI construction. No retrospective replacement.','Subgroups are descriptive; overlapping episodes and fixed stocks/seeds limit inference.','Audit verifies bytes and selected numerical consistency, not independent model inference or full bootstrap recomputation.'])
