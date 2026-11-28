"""Read-only baseline audit; no training or test inference."""
from pathlib import Path
import pandas as pd
from pandas.testing import assert_frame_equal
from .configuration import require, digest
from .full_training import read, checkpoints
from .training_engine import verify_plan
from .model_selection import select, audit_episodes
from .policy_diagnostics import diagnose


def verify_hashes(folder, hashes):
    for name, expected in hashes.items():
        path = Path(folder) / name
        require(path.is_file() and digest(path) == expected, f'hash mismatch: {path}')


def compare(actual, expected):
    assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True), check_dtype=False, rtol=1e-9, atol=1e-10)


def audit(root, freeze_run, diagnostic_run):
    root = Path(root)
    fp = root/'artifacts/model_selection'/freeze_run/'freeze.json'
    dp = root/'artifacts/policy_diagnostics'/diagnostic_run
    f, d = read(fp), read(dp/'audit.json')
    require(f['status']==d['status']=='PASS' and f['test_evaluated'] is False and d['test_evaluated'] is False, 'status')
    require(d['freeze_sha256']==digest(fp), 'freeze hash')
    train=root/'artifacts/tracked_training'/f['training_run']; val=root/'artifacts/evaluation'/f['validation_run']
    plan=read(train/'plan.json'); inputs=verify_plan(root,plan); registry=checkpoints(plan,train)
    require(f['data']==inputs and f['plan_hash']==plan['plan_hash'], 'plan/data mismatch')
    require(set(f['validation_hashes'])=={'episodes.csv','steps.csv','summary.csv','seed_summary.csv','learning_curves.csv','paired_b0.csv','inputs.json','run.json'}, 'validation files')
    verify_hashes(val,f['validation_hashes']); verify_hashes(dp,d['output_hashes'])
    recorded=read(val/'inputs.json'); require(recorded['data']==inputs, 'validation data')
    require({k.replace('\\','/'):v for k,v in recorded['models'].items()}=={p.relative_to(root).as_posix():x['model_sha256'] for j,x,p in registry}, 'validation model registry')
    e=pd.read_csv(val/'episodes.csv',dtype={'symbol':str}); s=pd.read_csv(val/'steps.csv',dtype={'symbol':str}); summary=pd.read_csv(val/'summary.csv')
    manifest=pd.read_csv(root/plan['config']['environment']['manifest']); ids=set(manifest.loc[manifest.split=='validation','episode_id'])
    audit_episodes(e,summary,ids); chosen=select(summary); compare(pd.read_csv(fp.parent/'selected_groups.csv'),chosen)
    lookup={(r.algorithm,r.reward):int(r.checkpoint) for r in chosen.itertuples()}; expected=[]
    for j,x,p in registry:
        roles=[]
        if x['step']==lookup[j['algorithm'],j['reward']]: roles.append('validation_selected')
        if x['step']==102400: roles.append('fixed_budget_control')
        if roles: expected.append(dict(job_id=j['job_id'],algorithm=j['algorithm'],reward=j['reward'],seed=j['seed'],step=x['step'],roles=roles,path=p.relative_to(root).as_posix(),model_sha256=x['model_sha256'],parameter_sha256=x['parameter_sha256']))
    require(f['models']==expected and len(expected)==55,'freeze selection mismatch')
    tables=diagnose(e,s,ids); roles=pd.DataFrame([dict(policy=f"{m['job_id']}_{m['step']}",role=r) for m in expected for r in m['roles']]); tables['frozen_policy']=roles.merge(tables['policy'],on='policy',validate='many_to_one')
    require(set(d['output_hashes'])=={k+'.csv' for k in tables},'diagnostic files')
    for k,t in tables.items():
        actual=pd.read_csv(dp/(k+'.csv'),dtype={'symbol':str} if k=='symbol' else None)
        for col in ('holding','year','seed','checkpoint'):
            if col in t: t[col]=t[col].astype(str); actual[col]=actual[col].astype(str)
        compare(actual,t)
    require((d['policies'],d['episodes'],d['steps'],d['tables'])==(98,len(e),len(s),7),'diagnostic counts')
    verify_hashes(val,f['validation_hashes']); verify_hashes(dp,d['output_hashes']); require(digest(fp)==d['freeze_sha256'],'freeze changed')
    require(verify_plan(root,plan)==inputs,'data changed')
    return dict(status='PASS',plan_hash=plan['plan_hash'],freeze_sha256=digest(fp),diagnostic_audit_sha256=digest(dp/'audit.json'),checkpoints_verified=len(registry),frozen_models=len(expected),roles=len(roles),validation_episodes=len(e),validation_steps=len(s),diagnostic_tables=len(tables),test_evaluated=False,training_run=f['training_run'],validation_run=f['validation_run'],freeze_run=freeze_run,diagnostic_run=diagnostic_run)
