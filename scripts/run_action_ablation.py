import argparse,json
from pathlib import Path
from src.experiments.action_ablation import read,verify_plan,action_jobs,registry,write_json
from src.experiments.action_training import train_action_job

def main():
    p=argparse.ArgumentParser(); p.add_argument('--plan-id',required=True); p.add_argument('--run-id',required=True); p.add_argument('--integration',action='store_true'); a=p.parse_args()
    if not all(x.isascii() and x.isalnum() for x in (a.plan_id,a.run_id)): p.error('ASCII alphanumeric IDs required')
    root=Path(__file__).resolve().parents[1]; plan=read(root/'artifacts/ablation_plans'/a.plan_id/'plan.json'); verify_plan(root,plan)
    out=root/'artifacts/action_training'/a.run_id; out.mkdir(parents=True,exist_ok=False); write_json(out/'plan.json',plan)
    results=[]
    for j in action_jobs(plan):
        r=train_action_job(root,plan,j,out/j['job_id'],a.integration); results.append(r); print(json.dumps(r),flush=True)
    registry(plan,out,a.integration); verify_plan(root,plan)
    summary=dict(status='PASS',integration=a.integration,jobs=len(results),checkpoints=sum(len(r['checkpoint_steps']) for r in results),total_steps=sum(r['actual_steps'] for r in results),plan_hash=plan['plan_hash'],results=results,test_evaluated=False)
    write_json(out/'summary.json',summary); print(json.dumps({k:v for k,v in summary.items() if k!='results'}))
if __name__=='__main__': main()
