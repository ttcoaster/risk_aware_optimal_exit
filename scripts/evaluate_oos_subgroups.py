"""Read-only STEP 8-6; verify all upstream artifacts before and after analysis."""
import argparse
from pathlib import Path
import pandas as pd
from src.experiments.configuration import require,digest
from src.experiments.oos_protocol import verify_oos_plan,check_hash,read,write
from src.oos.subgroups import analyze

def main():
    p=argparse.ArgumentParser()
    for k,d in [('plan-id','oos81'),('oos-run','oos82'),('exposure-run','exposure83'),('statistics-run','statistics84'),('costs-run','costs85'),('run-id',None)]: p.add_argument('--'+k,default=d,required=d is None)
    a=p.parse_args(); require(all(v.isascii() and v.isalnum() for v in vars(a).values()),'invalid ID')
    root=Path.cwd().resolve(); folder=root/'artifacts/oos_plans'/a.plan_id; plan=verify_oos_plan(root,folder); require(plan['plan_hash']=='3d693ce0a8c7b6bdd5fd35f544031cdec522a0f883d9a72b6c8b1ab51a96a12b','plan')
    hashes={k:digest(root/k) for k in ('src/oos/subgroups.py','scripts/evaluate_oos_subgroups.py')}
    base=root/'artifacts/oos_evaluation'/a.oos_run; exp=root/'artifacts/oos_exposure'/a.exposure_run; st=root/'artifacts/oos_statistics'/a.statistics_run; cost=root/'artifacts/oos_costs'/a.costs_run
    for path,files in [(base,{'episodes.csv','steps.csv','summary.csv','paired_b0.csv','role_summary.csv','group_summary.csv'}),(exp,{'candidate_episodes.csv','candidate_summary.csv','matches.csv','paired_exposure.csv','group_summary.csv'}),(st,{'bootstrap.csv','primary.csv'}),(cost,{'episodes.csv','candidate_episodes.csv','candidate_summary.csv','exposure_matches.csv','exposure_summary.csv','group_summary.csv','policy_summary.csv','role_summary.csv'})]:
        run=read(path/'run.json'); require(run['status']=='PASS' and not run.get('integration',False) and run['split']=='test' and run['test_evaluated'] is True and run['plan_hash']==plan['plan_hash'] and set(run['output_hashes'])==files,'source status')
        if path!=base: require(run['oos_run']==a.oos_run,'OOS link')
        if path==exp: require(run['calibration']=='validation_frozen' and run['matches']==510,'exposure link')
        if path in (st,cost): require(run['exposure_run']==a.exposure_run,'exposure link')
        if path==cost: require(run['statistics_run']==a.statistics_run and [s['multiplier'] for s in run['scenarios']]==[.5,1.,2.],'cost link')
        for k,h in {**run['source_hashes'],**{(path/k).relative_to(root).as_posix():v for k,v in run['output_hashes'].items()}}.items():
            check_hash(root,k,h); require(k not in hashes or hashes[k]==h,'conflicting hashes'); hashes[k]=h
        hashes[(path/'run.json').relative_to(root).as_posix()]=digest(path/'run.json')
    rl=pd.read_csv(base/'episodes.csv',dtype={'symbol':str}); bm=pd.read_csv(exp/'candidate_episodes.csv',dtype={'symbol':str}); require(len(rl)==53640 and len(bm)==34920,'counts'); tables=analyze(plan,rl,bm)
    for name,path,keys,col in [('group_summary',base/'group_summary.csv',['role','group'],'ceq_mean'),('exposure_summary',exp/'group_summary.csv',['role','group','family'],'delta_ceq')]:
        x=tables[name].query("axis=='all'").set_index(keys)[col]; y=pd.read_csv(path).set_index(keys)[col]; require(set(x.index)==set(y.index) and (x-y).abs().max()<1e-10,'overall parity')
    out=root/'artifacts/oos_subgroups'/a.run_id; tmp=out.with_name(out.name+'.partial'); require(not out.exists(),'output exists'); tmp.mkdir(parents=True,exist_ok=False)
    for k,v in tables.items(): v.to_csv(tmp/(k+'.csv'),index=False)
    verify_oos_plan(root,folder)
    for k,h in hashes.items(): check_hash(root,k,h)
    write(tmp/'run.json',dict(status='PASS',split='test',test_evaluated=True,plan_hash=plan['plan_hash'],oos_run=a.oos_run,exposure_run=a.exposure_run,statistics_run=a.statistics_run,costs_run=a.costs_run,descriptive_only=True,rows={k:len(v) for k,v in tables.items()},source_hashes=hashes,output_hashes={f.name:digest(f) for f in tmp.iterdir()})); tmp.rename(out); print('PASS',out)
if __name__=='__main__': main()
