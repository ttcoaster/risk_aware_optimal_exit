"""Re-infer frozen policies under predeclared transaction cost scenarios."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from src.experiments.configuration import require,digest
from src.experiments.oos_protocol import verify_oos_plan,check_hash,read,write,safe
from src.oos.evaluation import build_env,validate_grid
from src.oos.exposure import inventory,actual_day
from src.oos.costs import scenario,summarize_cost
from src.evaluation.exposure_matching import schedule,action_at
from src.evaluation.engine import evaluate_episode,episode_seed
from src.evaluation.action_engine import evaluate_action_episode

def main():
    p=argparse.ArgumentParser()
    for k,d in [('plan-id','oos81'),('oos-run','oos82'),('exposure-run','exposure83'),('statistics-run','statistics84'),('run-id',None)]: p.add_argument('--'+k,default=d,required=d is None)
    p.add_argument('--integration',action='store_true'); a=p.parse_args()
    require(all(v.isascii() and v.isalnum() for v in vars(a).values() if isinstance(v,str)),'invalid ID')
    import torch
    from stable_baselines3 import PPO,A2C,DQN
    from src.experiments.checkpoint_tracking import parameter_hash
    from src.data.episode_loader import EpisodeLoader
    from src.data.observation_scaler import FeatureScaler
    from src.policies.benchmarks import BenchmarkPolicy,BenchmarkConfig
    root=Path.cwd().resolve(); folder=root/'artifacts/oos_plans'/a.plan_id; plan=verify_oos_plan(root,folder)
    require(plan['plan_hash']=='3d693ce0a8c7b6bdd5fd35f544031cdec522a0f883d9a72b6c8b1ab51a96a12b' and plan['protocol']['cost_multipliers']==[.5,1.,2.],'plan')
    hashes={k:digest(root/k) for k in ('src/oos/costs.py','scripts/evaluate_oos_costs.py')}
    base=root/'artifacts/oos_evaluation'/a.oos_run; exp=root/'artifacts/oos_exposure'/a.exposure_run; st=root/'artifacts/oos_statistics'/a.statistics_run
    for path,files in [(base,{'episodes.csv','steps.csv','summary.csv','paired_b0.csv','role_summary.csv','group_summary.csv'}),(exp,{'candidate_episodes.csv','candidate_summary.csv','matches.csv','paired_exposure.csv','group_summary.csv'}),(st,{'bootstrap.csv','primary.csv'})]:
        run=read(path/'run.json'); require(run['status']=='PASS' and run['split']=='test' and run['test_evaluated'] is True and run['plan_hash']==plan['plan_hash'] and set(run['output_hashes'])==files,'source status')
        if path!=base: require(run['oos_run']==a.oos_run,'OOS link')
        if path==exp: require(run['calibration']=='validation_frozen' and run['matches']==510,'exposure link')
        if path==st: require(run['exposure_run']==a.exposure_run and run['contrasts']==68,'statistics link')
        for k,h in {**run['source_hashes'],**{(path/k).relative_to(root).as_posix():v for k,v in run['output_hashes'].items()}}.items():
            check_hash(root,k,h); require(k not in hashes or hashes[k]==h,'conflicting hashes'); hashes[k]=h
        hashes[(path/'run.json').relative_to(root).as_posix()]=digest(path/'run.json')
    e=plan['environment']; require(e['initial_shares']==100,'shares'); torch.set_num_threads(1)
    loader=EpisodeLoader(root/e['manifest'],root/e['feature_dir']); scaler=FeatureScaler.load(root/e['scaler']); split='validation' if a.integration else 'test'; recs=list(loader.records(split)); models=plan['models']; bs=plan['benchmarks']; inv=inventory(plan)
    require(len(models)==140 and len(bs)==9 and len(inv)==97,'inventory')
    if a.integration:
        recs=recs[:3]; chosen={}
        for m in models: chosen.setdefault((m['algorithm'],*sorted(m['settings'].items())),m)
        models=list(chosen.values()); require(len(models)==17,'variants'); inv=[next(k for k in inv if k[0]==f) for f in ('EM1','EM2','EM3')]
    else:
        cal={r['episode_id']:r for r in plan['test_episodes']}; require(len(recs)==len(cal)==360,'calendar')
        for r in recs:
            c=cal[r.episode_id]; require((r.symbol,str(r.start_date.date()),str(r.last_execution_date.date()),r.decision_steps)==(c['symbol'],c['start_date'],c['last_execution_date'],int(c['decision_steps'])),'calendar mismatch')
    ids={r.episode_id for r in recs}; names=[m['policy'] for m in models]+[b['id'] for b in bs]; cn=[f'{f}_{d:02d}' for f,d in inv]; seed=plan['evaluation_seed']; default=dict(state='S1',action='A1',reward='R1',drawdown_lambda=0.)
    out=root/'artifacts/oos_costs'/a.run_id; tmp=out.with_name(out.name+'.partial'); require(not out.exists(),'output exists'); tmp.mkdir(parents=True,exist_ok=False); summaries={}; counts=[]
    for mult in plan['protocol']['cost_multipliers']:
        envcfg=scenario(e,mult); rows=[]; candidates=[]; cache={}; reused=mult==1 and not a.integration
        if reused:
            rl=pd.read_csv(base/'episodes.csv',dtype={'symbol':str}); bm=pd.read_csv(exp/'candidate_episodes.csv',dtype={'symbol':str})
        else:
            def run_policy(name,settings,factory):
                env=build_env(loader,scaler,envcfg,settings,split)
                try:
                    for r in recs:
                        frame=loader.load(r.episode_id,expected_split=split); es=episode_seed(r.episode_id,seed); policy=factory(env,frame,es)
                        if settings['action']=='A1': m,_=evaluate_episode(env,r,frame,name,policy,es)
                        else: m,_=evaluate_action_episode(env,r,frame,name,policy,es,variant=settings['action'])
                        rows.append(dict(m,start_date=str(r.start_date.date()),last_execution_date=str(r.last_execution_date.date())))
                finally: env.close()
                print(mult,name,len(rows),flush=True)
            for m in models:
                check_hash(root,m['path'],m['model_sha256']); model={'PPO':PPO,'A2C':A2C,'DQN':DQN}[m['algorithm']].load(safe(root,m['path']),device='cpu'); require(model.num_timesteps==m['checkpoint'] and parameter_hash(model.policy)==m['parameter_sha256'],'model hash')
                def factory(env,frame,es):
                    require(model.observation_space==env.observation_space and model.action_space==env.action_space,'space mismatch'); return lambda obs,c,t,h:int(model.predict(obs,deterministic=True)[0].item())
                run_policy(m['policy'],m['settings'],factory); require(parameter_hash(model.policy)==m['parameter_sha256'],'model mutated')
            for b in bs:
                def factory(env,frame,es):
                    pol=BenchmarkPolicy(b['strategy'],BenchmarkConfig(**{k:v for k,v in b.items() if k not in ('id','strategy')})); pol.reset(float(frame.iloc[0]['Close']),seed=es); return lambda obs,c,t,h:pol.act(close=c,step=t,horizon=h)
                run_policy(b['id'],default,factory)
            env=build_env(loader,scaler,envcfg,default,split)
            try:
                for f,d in inv:
                    for r in recs:
                        eid=r.episode_id; actual=actual_day(f,d,eid,seed) if f=='EM3' else d; key=('EM1' if f=='EM3' else f,actual,eid)
                        if key not in cache:
                            events=schedule(key[0],actual,eid,seed); m,_=evaluate_episode(env,r,loader.load(eid,expected_split=split),f'{key[0]}_{actual:02d}',lambda obs,c,t,h:action_at(events,t+1),episode_seed(eid,seed)); cache[key]=m
                        candidates.append(dict(cache[key],policy=f'{f}_{d:02d}',family=f,day=d,actual_day=actual,start_date=str(r.start_date.date()),last_execution_date=str(r.last_execution_date.date())))
                    print(mult,f,d,len(candidates),flush=True)
            finally: env.close()
            rl=pd.DataFrame(rows); bm=pd.DataFrame(candidates)
        for df,ps in [(rl,names),(bm,cn)]:
            validate_grid(df.to_dict('records'),ps,ids,split); require(np.isfinite(df[['terminal_return','mdd','mean_stock_weight','cost_fraction']]).all().all(),'nonfinite'); require((df.cost_fraction>=0).all(),'negative costs')
            if not a.integration: require(all((r.symbol,r.start_date,r.last_execution_date)==(cal[r.episode_id]['symbol'],cal[r.episode_id]['start_date'],cal[r.episode_id]['last_execution_date']) for r in df.itertuples()),'calendar mismatch')
        for name,df in [('episodes',rl),('candidate_episodes',bm)]:
            path=tmp/(name+'.csv'); cols=['policy','episode_id','symbol','split','start_date','last_execution_date','terminal_return','mdd','mean_stock_weight','cost_fraction','total_cost','fills','remaining_fraction','steps','first_sale_step','exit_100_step']; cols+=['family','day','actual_day'] if name=='candidate_episodes' else []; df[cols].assign(cost_multiplier=mult).to_csv(path,mode='a',header=not path.exists(),index=False)
        if not a.integration:
            tables=summarize_cost(plan,rl,bm,mult)
            if reused:
                for name,path,keys,col in [('group_summary',base/'group_summary.csv',['role','group'],'ceq_mean'),('exposure_summary',exp/'group_summary.csv',['role','group','family'],'delta_ceq')]:
                    x=tables[name].set_index(keys)[col]; y=pd.read_csv(path).set_index(keys)[col]; require(set(x.index)==set(y.index) and (x-y).abs().max()<1e-10,'1x parity')
            for k,v in tables.items(): summaries.setdefault(k,[]).append(v)
        counts.append(dict(multiplier=mult,episodes=len(rl),candidate_episodes=len(bm),actual_evaluations=0 if reused else len(rl)+len(cache),reused=reused,costs=envcfg['costs']))
    for k,v in summaries.items(): pd.concat(v,ignore_index=True).to_csv(tmp/(k+'.csv'),index=False)
    verify_oos_plan(root,folder)
    for k,h in hashes.items(): check_hash(root,k,h)
    write(tmp/'run.json',dict(status='PASS',integration=a.integration,split=split,test_evaluated=not a.integration,plan_hash=plan['plan_hash'],oos_run=a.oos_run,exposure_run=a.exposure_run,statistics_run=a.statistics_run,scenarios=counts,source_hashes=hashes,output_hashes={f.name:digest(f) for f in tmp.iterdir()})); tmp.rename(out); print('PASS',out)
if __name__=='__main__': main()
