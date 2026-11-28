"""Freeze validation-selected groups and fixed-budget controls, without test inference."""
import argparse
from pathlib import Path
import pandas as pd
from src.experiments.model_selection import select,audit_episodes
from src.experiments.full_training import read,checkpoints
from src.experiments.training_engine import verify_plan,write_json
from src.experiments.configuration import digest,require

def main():
    p=argparse.ArgumentParser()
    for k in ('training-run','validation-run','run-id'): p.add_argument('--'+k,required=True)
    a=p.parse_args(); require(all(x.isascii() and x.isalnum() for x in vars(a).values()),'run ids')
    root=Path(__file__).resolve().parents[1]; folder=root/'artifacts/tracked_training'/a.training_run; val=root/'artifacts/evaluation'/a.validation_run
    plan=read(folder/'plan.json'); inputs=verify_plan(root,plan); registry=checkpoints(plan,folder)
    run=read(val/'run.json'); require(run==dict(status='PASS',split='validation',training_run=a.training_run,plan_hash=plan['plan_hash'],policies=98,episodes=36848,checkpoints=90,deterministic=True),'validation metadata')
    recorded=read(val/'inputs.json'); require(recorded['data']==inputs,'data mismatch')
    hashes={path.relative_to(root).as_posix():x['model_sha256'] for j,x,path in registry}; require({k.replace('\\','/'):v for k,v in recorded['models'].items()}==hashes,'model registry mismatch')
    files=['episodes.csv','summary.csv','steps.csv','seed_summary.csv','learning_curves.csv','paired_b0.csv','inputs.json','run.json']; before={k:digest(val/k) for k in files}
    e=pd.read_csv(val/'episodes.csv'); s=pd.read_csv(val/'summary.csv'); manifest=pd.read_csv(root/plan['config']['environment']['manifest']); ids=set(manifest.loc[manifest.split=='validation','episode_id']); require(len(ids)==376,'manifest validation count'); audit_episodes(e,s,ids)
    expected={f"{j['algorithm']}_{j['reward']}_seed{j['seed']}_{x['step']}" for j,x,path in registry}; require(set(s.policy)==expected|{f'B{i}' for i in range(8)},'policy names')
    for j,x,path in registry:
        name=f"{j['algorithm']}_{j['reward']}_seed{j['seed']}_{x['step']}"; row=s.loc[s.policy==name].iloc[0]; require((row.algorithm,row.reward,row.training_seed,row.checkpoint)==(j['algorithm'],j['reward'],j['seed'],x['step']),'policy metadata')
    chosen=select(s); lookup={(r.algorithm,r.reward):int(r.checkpoint) for r in chosen.itertuples()}; entries=[]
    for j,x,path in registry:
        roles=[]
        if x['step']==lookup[j['algorithm'],j['reward']]: roles.append('validation_selected')
        if x['step']==102400: roles.append('fixed_budget_control')
        if roles: entries.append(dict(job_id=j['job_id'],algorithm=j['algorithm'],reward=j['reward'],seed=j['seed'],step=x['step'],roles=roles,path=path.relative_to(root).as_posix(),model_sha256=x['model_sha256'],parameter_sha256=x['parameter_sha256']))
    require(len(entries)>=30 and sum('validation_selected' in x['roles'] for x in entries)==30,'selection count')
    require(before=={k:digest(val/k) for k in files} and verify_plan(root,plan)==inputs,'inputs changed')
    out=root/'artifacts/model_selection'/a.run_id; out.mkdir(parents=True,exist_ok=False); chosen.to_csv(out/'selected_groups.csv',index=False)
    write_json(out/'freeze.json',dict(status='PASS',training_run=a.training_run,validation_run=a.validation_run,plan_hash=plan['plan_hash'],rule='exploratory maximum mean validation CEQ across five seeds per algorithm/reward; ties smaller checkpoint',validation_hashes=before,data=inputs,benchmarks=[f'B{i}' for i in range(8)],models=entries,test_evaluated=False)); print('PASS',len(entries),'unique checkpoints',out)
if __name__=='__main__': main()
