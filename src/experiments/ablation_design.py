"""Read-only baseline-linked ablation plan; no learning or inference."""
from copy import deepcopy
from pathlib import Path
import json
from .configuration import canonical_hash, digest, read_yaml, require, load_plan, snapshot_inputs, runtime

SEEDS = (42, 7, 17, 29, 53)
EXPECTED = dict(schema_version=1, reward=dict(algorithms=['PPO'], lambdas=[.1,.25]), action=dict(binary_algorithms=['PPO','DQN'], minimum_one_algorithm='DQN', minimum_one_reward='R1'), state=dict(algorithms=['PPO','DQN']))

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def build_jobs(plan, design):
    require(design == EXPECTED, 'unsupported ablation design')
    exp=plan['config']['experiment']
    require(plan['profile']=='full_training' and exp['seeds']==list(SEEDS) and exp['total_timesteps']==102400 and exp['checkpoints']==[20480,51200,102400], 'baseline schedule')
    base={(j['algorithm'],j['reward'],j['seed']):j for j in plan['jobs']}
    require(len(plan['jobs'])==len(base)==30 and set(base)=={(a,r,s) for a in ('PPO','A2C','DQN') for r in ('R1','R2') for s in SEEDS}, 'baseline grid')
    jobs=[]
    def add(family,variant,algorithm,reward,changes):
        for seed in SEEDS:
            b=base[algorithm,reward,seed]
            settings=dict(state='S1',action='A1',reward=reward,drawdown_lambda=.5 if reward=='R2' else 0.)
            settings.update(changes)
            jobs.append(dict(job_id=f'{variant}_{algorithm}_{reward}_seed{seed}',family=family,variant=variant,algorithm=algorithm,seed=seed,baseline_job_id=b['job_id'],baseline_reward=reward,settings=settings,total_timesteps=b['total_timesteps'],checkpoints=deepcopy(b['checkpoints']),algorithm_kwargs=deepcopy(plan['config']['algorithms'][algorithm])))
    for a in design['reward']['algorithms']:
        for lam in design['reward']['lambdas']:
            add('reward',f'R2L{int(lam*100):03d}',a,'R2',dict(drawdown_lambda=lam))
    for a in design['action']['binary_algorithms']:
        for r in ('R1','R2'): add('action','A0',a,r,dict(action='A0'))
    add('action','A2','DQN','R1',dict(action='A2'))
    for a in design['state']['algorithms']:
        for r in ('R1','R2'): add('state','S0',a,r,dict(state='S0'))
    require(len(jobs)==len({j['job_id'] for j in jobs})==55,'job grid')
    return jobs

def prepare(root, integrity_run):
    root=Path(root)
    require(integrity_run and Path(integrity_run).name==integrity_run and integrity_run not in ('.','..'),'invalid run id')
    ap=root/'artifacts/baseline_integrity'/integrity_run/'audit.json'; audit=read(ap)
    require(audit['status']=='PASS' and audit['test_evaluated'] is False and (audit['checkpoints_verified'],audit['frozen_models'],audit['roles'],audit['validation_episodes'],audit['diagnostic_tables'])==(90,55,60,36848,7),'baseline audit')
    train=root/'artifacts/tracked_training'/audit['training_run']; fp=root/'artifacts/model_selection'/audit['freeze_run']/'freeze.json'; dp=root/'artifacts/policy_diagnostics'/audit['diagnostic_run']/'audit.json'
    require(digest(fp)==audit['freeze_sha256'] and digest(dp)==audit['diagnostic_audit_sha256'],'baseline linkage')
    plan=read(train/'plan.json'); expected=load_plan(root,'full_training')
    require(all(plan[k]==v for k,v in expected.items()) and plan['status']=='PLAN_READY','baseline config')
    inputs=snapshot_inputs(root,expected['config']['environment'])
    require(inputs==plan['inputs'] and canonical_hash(dict(config_hash=expected['config_hash'],inputs=inputs))==plan['plan_hash']==audit['plan_hash'],'baseline inputs')
    f=read(fp); require(f['status']=='PASS' and f['test_evaluated'] is False and f['plan_hash']==plan['plan_hash'] and f['data']==inputs and len(f['models'])==55,'freeze metadata')
    require(f['training_run']==audit['training_run'] and f['validation_run']==audit['validation_run'],'freeze runs')
    val=root/'artifacts/evaluation'/audit['validation_run']
    for name,h in f['validation_hashes'].items(): require(digest(val/name)==h,'validation hash: '+name)
    # All baseline checkpoints, not just selected ones, are needed for matched comparisons.
    from .full_training import checkpoints
    registry=checkpoints(plan,train)
    design_path=root/'configs/experiments/ablation.yaml'; design=read_yaml(design_path); jobs=build_jobs(plan,design)
    payload=dict(schema_version=1,baseline_plan_hash=plan['plan_hash'],baseline_config=plan['config'],inputs=inputs,source_hashes={p.relative_to(root).as_posix():digest(p) for p in (ap,fp,dp,train/'plan.json',design_path)},baseline_checkpoints=[dict(job_id=j['job_id'],step=x['step'],path=p.relative_to(root).as_posix(),model_sha256=x['model_sha256']) for j,x,p in registry],design=design,jobs=jobs,protocol=dict(primary='mean_seed_CEQ',ceq_risk_aversion=3.0,cvar_alpha=.05,primary_checkpoint=102400,secondary_checkpoints=[20480,51200],selection='max mean seed CEQ on validation; ties choose earliest checkpoint; retain all five seeds',evaluation_split='validation',test_evaluated=False,paired_by=['seed','episode_id'],state_S0='zero first five normalized features; retain nine dimensions',action_A0='map 0 to hold and 1 to full sale',action_A2='positive sell requests execute at least one share when tradable',exposure='fit time-only schedules on validation; freeze before test; report actual exposure gap',benchmark='SL and trailing 3/5/10 percent; TP 5/10/15 percent; TP-SL Cartesian grid; select per family by validation CEQ; ties lexicographic candidate ID',secondary_metrics=['terminal_return','mdd','cvar_loss','mean_stock_weight','immediate_exit','full_exit','partial_sale','one_share','noop_rate']))
    return dict(status='PLAN_READY',plan_hash=canonical_hash(payload),**payload,runtime=runtime(root))
