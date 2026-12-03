"""Read-only inference from frozen OOS results; no model evaluation."""
import argparse
from pathlib import Path
import pandas as pd
from src.experiments.configuration import require,digest
from src.experiments.oos_protocol import verify_oos_plan,check_hash,read,write
from src.oos.statistics import evaluate

def main():
    p=argparse.ArgumentParser(); p.add_argument('--plan-id',default='oos81'); p.add_argument('--oos-run',default='oos82'); p.add_argument('--exposure-run',default='exposure83'); p.add_argument('--run-id',required=True); a=p.parse_args(); require(all(v.isascii() and v.isalnum() for v in vars(a).values()),'invalid ID')
    root=Path.cwd().resolve(); folder=root/'artifacts/oos_plans'/a.plan_id; plan=verify_oos_plan(root,folder); require(plan['plan_hash']=='3d693ce0a8c7b6bdd5fd35f544031cdec522a0f883d9a72b6c8b1ab51a96a12b','unexpected plan')
    base=root/'artifacts/oos_evaluation'/a.oos_run; exp=root/'artifacts/oos_exposure'/a.exposure_run; hashes={k:digest(root/k) for k in ('src/oos/statistics.py','scripts/evaluate_oos_statistics.py')}
    for path,expected in [(base,{'episodes.csv','steps.csv','summary.csv','paired_b0.csv','role_summary.csv','group_summary.csv'}),(exp,{'candidate_episodes.csv','candidate_summary.csv','matches.csv','paired_exposure.csv','group_summary.csv'})]:
        run=read(path/'run.json'); require(run['status']=='PASS' and run['integration'] is False and run['test_evaluated'] is True and run['split']=='test' and run['plan_hash']==plan['plan_hash'],'source status'); require(set(run['output_hashes'])==expected,'source inventory')
        if path==exp: require(run['oos_run']==a.oos_run and run['calibration']=='validation_frozen' and run['matches']==510,'exposure linkage')
        for k,h in {**run['source_hashes'],**{(path/k).relative_to(root).as_posix():v for k,v in run['output_hashes'].items()}}.items():
            check_hash(root,k,h); require(k not in hashes or hashes[k]==h,'conflicting source hashes'); hashes[k]=h
        hashes[(path/'run.json').relative_to(root).as_posix()]=digest(path/'run.json')
    rl=pd.read_csv(base/'episodes.csv',dtype={'symbol':str}); bm=pd.read_csv(exp/'candidate_episodes.csv',dtype={'symbol':str}); require(len(rl)==53640 and len(bm)==34920,'row count'); result=evaluate(plan,rl,bm)
    # Cross-check all observed contrasts against previous summaries.
    g=pd.read_csv(base/'group_summary.csv').set_index(['role','group']); s=pd.read_csv(base/'summary.csv').set_index('policy'); e=pd.read_csv(exp/'group_summary.csv').set_index(['role','group','family'])
    for r in result.itertuples():
        expected=e.loc[(r.role,r.left,'EM1'),'delta_ceq'] if r.right=='EM1' else g.loc[(r.role,r.left),'ceq_mean']-(s.loc[r.right,'ceq'] if r.right in ('B0','B1') else g.loc[(r.role,r.right),'ceq_mean']); require(abs(expected-r.delta_ceq)<1e-10,'observed contrast mismatch')
    out=root/'artifacts/oos_statistics'/a.run_id; tmp=out.with_name(out.name+'.partial'); require(not out.exists(),'output exists'); tmp.mkdir(parents=True,exist_ok=False); result.to_csv(tmp/'bootstrap.csv',index=False); result[result.primary].to_csv(tmp/'primary.csv',index=False)
    verify_oos_plan(root,folder)
    for k,h in hashes.items(): check_hash(root,k,h)
    write(tmp/'run.json',dict(status='PASS',split='test',test_evaluated=True,plan_hash=plan['plan_hash'],oos_run=a.oos_run,exposure_run=a.exposure_run,contrasts=68,rows=len(result),repetitions=5000,primary_block_length=6,source_hashes=hashes,output_hashes={f.name:digest(f) for f in tmp.iterdir()})); tmp.rename(out); print('PASS',out)
if __name__=='__main__': main()
