import argparse,json
from pathlib import Path
from src.experiments.ablation_design import prepare

def main():
    p=argparse.ArgumentParser(); p.add_argument('--integrity-run',required=True); p.add_argument('--run-id',required=True); a=p.parse_args()
    if Path(a.run_id).name!=a.run_id or a.run_id in ('','.','..'): p.error('invalid run id')
    root=Path.cwd(); plan=prepare(root,a.integrity_run); out=root/'artifacts/ablation_plans'/a.run_id; out.mkdir(parents=True,exist_ok=False)
    (out/'plan.json').write_text(json.dumps(plan,indent=2,allow_nan=False),encoding='utf-8')
    counts={k:sum(j['family']==k for j in plan['jobs']) for k in ('reward','action','state')}
    print(json.dumps(dict(status=plan['status'],jobs=len(plan['jobs']),counts=counts,total_steps=sum(j['total_timesteps'] for j in plan['jobs']),plan_hash=plan['plan_hash'],test_evaluated=False)))
if __name__=='__main__': main()
