"""Validation-only selection and immutable evaluation manifest."""
import pandas as pd
import numpy as np
from .configuration import require, digest, canonical_hash
from .state_ablation import read, verify_plan, write_json
from src.evaluation.metrics import distribution_metrics

COLS=['terminal_return','mdd','mean_stock_weight']
def aggregate(tables, expected, ids):
    d=pd.concat([t[t.policy.isin(expected)][['policy','episode_id',*COLS]] for t in tables],ignore_index=True)
    require(np.isfinite(d[COLS]).all().all(),'nonfinite metrics')
    g=d.groupby(['policy','episode_id'])[COLS]; require((g.max()-g.min()).max().max()<1e-12,'reused metrics differ')
    d=d.drop_duplicates(['policy','episode_id']); require(set(d.policy)==expected and all(set(x.episode_id)==ids and len(x)==len(ids) for _,x in d.groupby('policy')),'policy grid')
    rows=[]
    for name,x in d.groupby('policy'):
        group,tail=name.rsplit('_seed',1); seed,step=map(int,tail.split('_'))
        rows.append(dict(policy=name,group=group,seed=seed,checkpoint=step,**distribution_metrics(x.terminal_return),mean_mdd=x.mdd.mean(),mean_exposure=x.mean_stock_weight.mean()))
    s=pd.DataFrame(rows); g=s.groupby(['group','checkpoint']); require(g.seed.nunique().eq(5).all(),'seed grid')
    metrics=['ceq','mean_return','mean_mdd','mean_exposure','cvar_loss']; a=g[metrics].agg(['mean','std']); a.columns=['_'.join(c) for c in a.columns]; a=a.reset_index()
    chosen=a.sort_values(['group','ceq_mean','checkpoint'],ascending=[True,False,True]).groupby('group').head(1)
    roles=pd.concat([s[s.checkpoint==102400].assign(role='fixed'),s.merge(chosen[['group','checkpoint']],on=['group','checkpoint']).assign(role='selected')],ignore_index=True)
    return s,a,roles

def freeze(root,plan_id,sensitivity_run,out):
    from . import reward_ablation, action_ablation, state_ablation, full_training
    from src.evaluation.benchmark_sensitivity import select
    pp=root/'artifacts/ablation_plans'/plan_id/'plan.json'; plan=read(pp); verify_plan(root,plan)
    hashes={}; ph=plan['plan_hash']
    def check(p,h=None):
        actual=digest(p); require(h is None or h==actual,'hash mismatch '+str(p)); hashes[p.relative_to(root).as_posix()]=actual
    def run(folder,baseline=False):
        p=folder/'run.json'; r=read(p); check(p); require(r['status']=='PASS' and r['split']=='validation' and r.get('test_evaluated',False) is False and not r.get('integration',False) and r['plan_hash']==(plan['baseline_plan_hash'] if baseline else ph),'run linkage')
        for k,v in r.get('output_hashes',{}).items(): check(folder/k,v)
        for k,v in r.get('source_hashes',{}).items(): check(root/k,v)
        return r
    check(pp); sf=root/'artifacts/benchmark_sensitivity'/sensitivity_run; sr=run(sf); require(sr['episodes']==6768 and sr['selected']==4,'sensitivity counts')
    paths=[root/k for k in sr['source_hashes'] if k.endswith('/run.json')]; ef=next(p.parent for p in paths if 'exposure_evaluation' in p.parts); er=run(ef); require(er['matches']==510,'exposure count')
    audit=read(root/next(k for k in plan['source_hashes'] if k.startswith('artifacts/baseline_integrity/'))); bf=root/'artifacts/evaluation'/audit['validation_run']; run(bf,True)
    bfz=read(root/next(k for k in plan['source_hashes'] if k.endswith('/freeze.json')))
    for k,v in bfz['validation_hashes'].items(): check(bf/k,v)
    train=root/'artifacts/tracked_training'/audit['training_run']; registry=[]
    for j,x,p in full_training.checkpoints(read(train/'plan.json'),train):
        r=j['reward']; registry.append((j,x,p,dict(state='S1',action='A1',reward=r,drawdown_lambda=.5 if r=='R2' else 0.)))
    tables=[pd.read_csv(bf/'episodes.csv',low_memory=False)]
    for family,mod in [('reward',reward_ablation),('action',action_ablation),('state',state_ablation)]:
        f=next(p.parent for p in paths if family+'_evaluation' in p.parts); r=run(f); t=root/('artifacts/'+family+'_training')/r['training_run']; tables.append(pd.read_csv(f/'episodes.csv',low_memory=False))
        for j,x,p in mod.registry(plan,t): registry.append((j,x,p,j['settings']))
    models={}
    for j,x,p,settings in registry:
        name=f"{j['job_id']}_{x['step']}"; require(name not in models,'duplicate model'); check(p,x['model_sha256']); check(p.parent/'checkpoint.json'); models[name]=dict(policy=name,algorithm=j['algorithm'],seed=j['seed'],checkpoint=x['step'],settings=settings,path=p.relative_to(root).as_posix(),model_sha256=x['model_sha256'],parameter_sha256=x['parameter_sha256'])
    require(len(models)==255,'model count'); require(all(set(t.split)=={'validation'} and not t.duplicated(['policy','episode_id']).any() for t in tables),'validation only')
    ids=set(tables[0].episode_id); require(len(ids)==376,'episode count'); s,a,roles=aggregate(tables,set(models),ids); require(len(a)==51 and len(roles)==170,'role count')
    m=pd.read_csv(ef/'matches.csv'); require(len(m)==510 and not m.duplicated(['role','policy','family']).any() and set(m.family)=={'EM1','EM2','EM3'},'match grid'); require(set(zip(m.role,m.policy))==set(zip(roles.role,roles.policy)),'match roles')
    cal=read(ef/'calibration.json'); require(cal['status']=='CALIBRATED_NOT_FROZEN' and cal['plan_hash']==ph and cal['split']=='validation','calibration'); require(set(tuple(x[k] for k in ('role','policy','family','day')) for x in cal['matches'])==set(zip(m.role,m.policy,m.family,m.day)),'calibration mismatch')
    require((m.within_1pp==(m.abs_exposure_gap<=.01)).all(),'match flags'); require(m.day.between(1,61).all(),'schedule day')
    ss=pd.read_csv(sf/'summary.csv'); se=pd.read_csv(sf/'episodes.csv'); require(len(ss)==18 and len(se)==6768 and set(se.split)=={'validation'} and not se.duplicated(['candidate','episode_id']).any(),'sensitivity grid')
    for n,g in se.groupby('candidate'):
        require(set(g.episode_id)==ids,'sensitivity IDs'); row=ss[ss.candidate==n]; require(len(row)==1 and abs(row.iloc[0].ceq-distribution_metrics(g.terminal_return)['ceq'])<1e-12,'sensitivity CEQ')
    chosen=select(ss.to_dict('records')); selection=read(sf/'selection.json'); require(selection['status']=='SELECTED_NOT_FROZEN' and selection['plan_hash']==ph and [x['candidate'] for x in chosen]==[x['candidate'] for x in selection['selected']],'benchmark selection')
    for x,y in zip(chosen,selection['selected']):
        for k in ('strategy','stop_loss','take_profit','trailing_stop','interval','seed'): require(x[k]==y[k],'benchmark config mismatch')
    tmp=out.with_name(out.name+'.partial'); require(not out.exists(),'output exists'); tmp.mkdir(parents=True,exist_ok=False)
    s.to_csv(tmp/'policy_summary.csv',index=False); a.to_csv(tmp/'group_checkpoints.csv',index=False); roles.to_csv(tmp/'roles.csv',index=False); m.to_csv(tmp/'exposure_matches.csv',index=False)
    used=sorted(set(roles.policy)); payload=dict(schema_version=1,status='FROZEN',plan_hash=ph,split='validation',test_evaluated=False,protocol=plan['protocol'],environment=plan['baseline_config']['environment'],models=[models[n] for n in used],roles=roles[['role','group','seed','checkpoint','policy']].to_dict('records'),benchmarks=selection['selected'],baseline_benchmarks=['B0','B1','B2','B3','B4','B5','B6','B7'],exposure=dict(schedule_version=cal['schedule_version'],random_seed=cal['random_seed'],matches=m[['role','policy','family','day','within_1pp']].to_dict('records')),source_hashes=hashes,output_hashes={p.name:digest(p) for p in tmp.iterdir()})
    require(all(digest(root/k)==v for k,v in hashes.items()),'source changed'); write_json(tmp/'freeze.json',dict(payload,freeze_hash=canonical_hash(payload))); write_json(tmp/'run.json',dict(status='PASS',test_evaluated=False,checkpoints_verified=255,groups=17,roles=170,unique_models=len(used),selected_benchmarks=4,exposure_matches=510,freeze_sha256=digest(tmp/'freeze.json'))); tmp.rename(out)
    return read(out/'run.json')
