"""Apply validation-frozen exposure schedules, without test calibration."""
import argparse
from pathlib import Path
import pandas as pd
from src.experiments.configuration import require,digest
from src.experiments.oos_protocol import verify_oos_plan,check_hash,read,write
from src.oos.evaluation import build_env,validate_grid
from src.oos.exposure import inventory,actual_day,compare
from src.evaluation.exposure_matching import schedule,action_at
from src.evaluation.engine import evaluate_episode,episode_seed

def main():
    p=argparse.ArgumentParser(); p.add_argument('--plan-id',default='oos81'); p.add_argument('--oos-run',default='oos82'); p.add_argument('--run-id',required=True); p.add_argument('--integration',action='store_true'); a=p.parse_args()
    require(all(v.isascii() and v.isalnum() for v in (a.plan_id,a.oos_run,a.run_id)),'invalid ID')
    from src.data.episode_loader import EpisodeLoader
    from src.data.observation_scaler import FeatureScaler
    root=Path.cwd().resolve(); folder=root/'artifacts/oos_plans'/a.plan_id; plan=verify_oos_plan(root,folder); require(plan['plan_hash']=='3d693ce0a8c7b6bdd5fd35f544031cdec522a0f883d9a72b6c8b1ab51a96a12b','unexpected plan')
    inv=inventory(plan); require(len(inv)==97,'frozen inventory'); e=plan['environment']; seed=plan['exposure']['random_seed']; split='validation' if a.integration else 'test'; loader=EpisodeLoader(root/e['manifest'],root/e['feature_dir']); scaler=FeatureScaler.load(root/e['scaler']); recs=list(loader.records(split)); hashes={k:digest(root/k) for k in ('src/oos/exposure.py','scripts/evaluate_oos_exposure.py')}
    if a.integration: recs=recs[:3]; inv=[next(k for k in inv if k[0]==f) for f in ('EM1','EM2','EM3')]
    else:
        cal={r['episode_id']:r for r in plan['test_episodes']}; require(len(recs)==len(cal)==360,'calendar count')
        for r in recs:
            c=cal[r.episode_id]; require(r.symbol==c['symbol'] and str(r.start_date.date())==c['start_date'] and str(r.last_execution_date.date())==c['last_execution_date'] and r.decision_steps==int(c['decision_steps']),'calendar mismatch')
        base=root/'artifacts/oos_evaluation'/a.oos_run; run=read(base/'run.json'); require(run['status']=='PASS' and run['integration'] is False and run['test_evaluated'] is True and run['split']=='test' and run['plan_hash']==plan['plan_hash'] and run['episodes']==53640,'OOS source')
        require(set(run['output_hashes'])=={'episodes.csv','steps.csv','summary.csv','paired_b0.csv','role_summary.csv','group_summary.csv'},'source inventory')
        hashes.update(run['source_hashes']); hashes.update({(base/k).relative_to(root).as_posix():v for k,v in run['output_hashes'].items()}); hashes[(base/'run.json').relative_to(root).as_posix()]=digest(base/'run.json')
        for k,h in hashes.items(): check_hash(root,k,h)
        rl=pd.read_csv(base/'episodes.csv',dtype={'symbol':str},float_precision='round_trip'); validate_grid(rl.to_dict('records'),[m['policy'] for m in plan['models']]+[b['id'] for b in plan['benchmarks']],set(cal),split)
        require(all((r.symbol,r.start_date,r.last_execution_date)==(cal[r.episode_id]['symbol'],cal[r.episode_id]['start_date'],cal[r.episode_id]['last_execution_date']) for r in rl.itertuples()),'source calendar')
    ids={r.episode_id for r in recs}; out=root/'artifacts/oos_exposure'/a.run_id; tmp=out.with_name(out.name+'.partial'); require(not out.exists(),'output exists'); tmp.mkdir(parents=True,exist_ok=False)
    env=build_env(loader,scaler,e,dict(state='S1',action='A1',reward='R1',drawdown_lambda=0.),split); rows=[]; cache={}
    try:
        for family,day in inv:
            for r in recs:
                eid=r.episode_id; actual=actual_day(family,day,eid,seed) if family=='EM3' else day; key=('EM1' if family=='EM3' else family,actual,eid)
                if key not in cache:
                    events=schedule(key[0],actual,eid,seed); m,_=evaluate_episode(env,r,loader.load(eid,expected_split=split),f'{key[0]}_{actual:02d}',lambda obs,c,t,h:action_at(events,t+1),episode_seed(eid,seed)); cache[key]=m
                rows.append(dict(cache[key],policy=f'{family}_{day:02d}',family=family,day=day,actual_day=actual,start_date=str(r.start_date.date()),last_execution_date=str(r.last_execution_date.date())))
            print(family,day,len(rows),flush=True)
    finally: env.close()
    bm=pd.DataFrame(rows); validate_grid(rows,[f'{f}_{d:02d}' for f,d in inv],ids,split); bm.to_csv(tmp/'candidate_episodes.csv',index=False)
    if not a.integration:
        m,pairs,g,s=compare(plan,rl,bm,ids); require(len(m)==510 and len(pairs)==183600 and len(g)==102,'output grid'); m.to_csv(tmp/'matches.csv',index=False); pairs.to_csv(tmp/'paired_exposure.csv',index=False); g.to_csv(tmp/'group_summary.csv',index=False); s.to_csv(tmp/'candidate_summary.csv',index=False)
    verify_oos_plan(root,folder)
    for k,h in hashes.items(): check_hash(root,k,h)
    write(tmp/'run.json',dict(status='PASS',integration=a.integration,split=split,test_evaluated=not a.integration,plan_hash=plan['plan_hash'],oos_run=None if a.integration else a.oos_run,calibration='validation_frozen',candidates=len(inv),candidate_episodes=len(rows),actual_evaluations=len(cache),matches=0 if a.integration else 510,source_hashes=hashes,output_hashes={f.name:digest(f) for f in tmp.iterdir()})); tmp.rename(out); print('PASS',out)
if __name__=='__main__': main()
