"""Verify frozen design and evaluate reward-only variants."""
from pathlib import Path
from .ablation_design import prepare, read
from .configuration import require, canonical_hash, digest
from .training_engine import write_json

def reward_jobs(plan):
    jobs=[j for j in plan['jobs'] if j['family']=='reward']
    require(len(jobs)==10 and {(j['variant'],j['seed']) for j in jobs}=={(v,s) for v in ('R2L010','R2L025') for s in (42,7,17,29,53)},'reward grid')
    for j in jobs:
        require(j['algorithm']=='PPO' and j['settings']==dict(state='S1',action='A1',reward='R2',drawdown_lambda={'R2L010':.1,'R2L025':.25}[j['variant']]) and j['total_timesteps']==102400 and j['checkpoints']==[20480,51200,102400],'reward settings')
    return jobs

def verify_plan(root,plan):
    payload={k:v for k,v in plan.items() if k not in ('status','plan_hash','runtime')}
    require(plan['status']=='PLAN_READY' and canonical_hash(payload)==plan['plan_hash'],'plan hash')
    paths=[Path(k) for k in plan['source_hashes'] if k.startswith('artifacts/baseline_integrity/')]
    require(len(paths)==1,'integrity source')
    fresh=prepare(root,paths[0].parent.name)
    require({k:v for k,v in fresh.items() if k!='runtime'}=={k:v for k,v in plan.items() if k!='runtime'},'design or baseline changed')
    reward_jobs(plan)
    return plan['inputs']

def registry(plan,folder,integration=False):
    folder=Path(folder); result=[]
    require(read(folder/'plan.json')==plan,'saved plan')
    for j in reward_jobs(plan):
        base=folder/j['job_id']; r=read(base/'summary.json'); rows=read(base/'checkpoints.json'); targets=[1024,2048] if integration else j['checkpoints']
        require(r['status']=='PASS' and r['integration'] is integration and r['plan_hash']==plan['plan_hash'] and r['job_id']==j['job_id'] and r['actual_steps']==r['train_transitions']==r['requested_steps']==targets[-1] and r['input_hashes_verified'] is True,'job summary')
        require([x['step'] for x in rows]==targets==r['checkpoint_steps'],'checkpoint grid')
        for x in rows:
            p=base/'checkpoints'/f"step_{x['step']:08d}"/'model.zip'
            require(x['job_id']==j['job_id'] and x['plan_hash']==plan['plan_hash'] and x['path']==p.relative_to(base).as_posix() and read(p.parent/'checkpoint.json')==x and digest(p)==x['model_sha256'],'checkpoint integrity')
            result.append((j,x,p))
        require(rows[-1]['parameter_sha256']==r['parameter_sha256'],'final fingerprint')
    return result
