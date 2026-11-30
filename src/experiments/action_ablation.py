"""Verify frozen design and evaluate reward-only variants."""
from pathlib import Path
from .ablation_design import prepare, read
from .configuration import require, canonical_hash, digest
from .training_engine import write_json

def action_jobs(plan):
    jobs=[j for j in plan['jobs'] if j['family']=='action']
    expected={(v,a,r,s) for v,a,r in [('A0','PPO','R1'),('A0','PPO','R2'),('A0','DQN','R1'),('A0','DQN','R2'),('A2','DQN','R1')] for s in (42,7,17,29,53)}
    require(len(jobs)==25 and {(j['variant'],j['algorithm'],j['baseline_reward'],j['seed']) for j in jobs}==expected,'action grid')
    for j in jobs:
        r=j['baseline_reward']
        require(j['settings']==dict(state='S1',action=j['variant'],reward=r,drawdown_lambda=.5 if r=='R2' else 0.) and j['total_timesteps']==102400 and j['checkpoints']==[20480,51200,102400],'action settings')
    return jobs

def verify_plan(root,plan):
    payload={k:v for k,v in plan.items() if k not in ('status','plan_hash','runtime')}
    require(plan['status']=='PLAN_READY' and canonical_hash(payload)==plan['plan_hash'],'plan hash')
    paths=[Path(k) for k in plan['source_hashes'] if k.startswith('artifacts/baseline_integrity/')]
    require(len(paths)==1,'integrity source')
    fresh=prepare(root,paths[0].parent.name)
    require({k:v for k,v in fresh.items() if k!='runtime'}=={k:v for k,v in plan.items() if k!='runtime'},'design or baseline changed')
    action_jobs(plan)
    return plan['inputs']

def registry(plan,folder,integration=False):
    folder=Path(folder); result=[]
    require(read(folder/'plan.json')==plan,'saved plan')
    for j in action_jobs(plan):
        base=folder/j['job_id']; r=read(base/'summary.json'); rows=read(base/'checkpoints.json'); targets=[1024,2048] if integration else j['checkpoints']
        require(r['status']=='PASS' and r['integration'] is integration and r['plan_hash']==plan['plan_hash'] and r['job_id']==j['job_id'] and r['actual_steps']==r['train_transitions']==r['requested_steps']==targets[-1] and r['input_hashes_verified'] is True,'job summary')
        require([x['step'] for x in rows]==targets==r['checkpoint_steps'],'checkpoint grid')
        for x in rows:
            p=base/'checkpoints'/f"step_{x['step']:08d}"/'model.zip'
            require(x['job_id']==j['job_id'] and x['plan_hash']==plan['plan_hash'] and x['path']==p.relative_to(base).as_posix() and read(p.parent/'checkpoint.json')==x and digest(p)==x['model_sha256'],'checkpoint integrity')
            result.append((j,x,p))
        require(rows[-1]['parameter_sha256']==r['parameter_sha256'],'final fingerprint')
    return result
