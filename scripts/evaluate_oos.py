"""Integration uses validation only; full run evaluates frozen test policies."""
import argparse
from pathlib import Path
from src.experiments.oos_protocol import verify_oos_plan, check_hash, write, safe
from src.experiments.configuration import require,digest
from src.oos.evaluation import build_env,validate_grid,group_rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('--plan-id',default='oos81'); p.add_argument('--run-id',required=True); p.add_argument('--integration',action='store_true'); a=p.parse_args()
    if not all(x.isascii() and x.isalnum() for x in (a.plan_id,a.run_id)): p.error('invalid ID')
    import pandas as pd
    import numpy as np
    import torch
    from stable_baselines3 import PPO,A2C,DQN
    from src.experiments.checkpoint_tracking import parameter_hash
    from src.data.episode_loader import EpisodeLoader
    from src.data.observation_scaler import FeatureScaler
    from src.evaluation.engine import evaluate_episode,episode_seed,summarize
    from src.evaluation.action_engine import evaluate_action_episode
    from src.policies.benchmarks import BenchmarkPolicy,BenchmarkConfig
    root=Path.cwd().resolve(); folder=root/'artifacts/oos_plans'/a.plan_id; plan=verify_oos_plan(root,folder)
    require(plan['plan_hash']=='3d693ce0a8c7b6bdd5fd35f544031cdec522a0f883d9a72b6c8b1ab51a96a12b','unexpected frozen plan')
    e=plan['environment']; require(e['initial_shares']==100,'initial shares'); torch.set_num_threads(1)
    loader=EpisodeLoader(root/e['manifest'],root/e['feature_dir']); scaler=FeatureScaler.load(root/e['scaler']); split='validation' if a.integration else 'test'
    recs=list(loader.records(split)); models=plan['models']; bs=plan['benchmarks']; require(len(models)==140 and len(bs)==9,'inventory')
    if a.integration:
        recs=recs[:3]; chosen={}
        for m in models: chosen.setdefault((m['algorithm'],m['settings']['state'],m['settings']['action'],m['settings']['reward'],m['settings']['drawdown_lambda']),m)
        models=list(chosen.values()); require(len(models)==17,'integration variants')
    else:
        cal={r['episode_id']:r for r in plan['test_episodes']}; require(len(recs)==len(cal)==360,'test count')
        for r in recs:
            c=cal[r.episode_id]; require(r.symbol==c['symbol'] and str(r.start_date.date())==c['start_date'] and str(r.last_execution_date.date())==c['last_execution_date'] and r.decision_steps==int(c['decision_steps']),'calendar mismatch')
    ids={r.episode_id for r in recs}; names=[m['policy'] for m in models]+[b['id'] for b in bs]; require(len(set(names))==len(names),'duplicate policy')
    out=root/'artifacts/oos_evaluation'/a.run_id; tmp=out.with_name(out.name+'.partial'); require(not out.exists(),'output exists'); tmp.mkdir(parents=True,exist_ok=False)
    code={k:digest(root/k) for k in ('scripts/evaluate_oos.py','src/oos/evaluation.py')}; rows=[]
    def run_policy(name,settings,make_policy):
        env=build_env(loader,scaler,e,settings,split); traces=[]; variant=settings['action']
        try:
            for r in recs:
                frame=loader.load(r.episode_id,expected_split=split); es=episode_seed(r.episode_id,plan['evaluation_seed']); policy=make_policy(env,frame,es)
                if variant=='A1': m,t=evaluate_episode(env,r,frame,name,policy,es)
                else: m,t=evaluate_action_episode(env,r,frame,name,policy,es,variant=variant)
                m.update(start_date=str(r.start_date.date()),last_execution_date=str(r.last_execution_date.date())); rows.append(m)
                for step in t: step.setdefault('requested_action',step['action'])
                traces.extend(t)
        finally: env.close()
        pd.DataFrame(traces).to_csv(tmp/'steps.csv',mode='a',header=not (tmp/'steps.csv').exists(),index=False,columns=['policy','episode_id','symbol','split','step','decision_date','execution_date','shares_sold','reward','risk_penalty','requested_action','value','shares','cash','action','execution_allowed','cost']); print(name,len(rows),flush=True)
    for m in models:
        check_hash(root,m['path'],m['model_sha256']); model={'PPO':PPO,'A2C':A2C,'DQN':DQN}[m['algorithm']].load(safe(root,m['path']),device='cpu'); require(model.num_timesteps==m['checkpoint'] and parameter_hash(model.policy)==m['parameter_sha256'],'model load')
        def factory(env,frame,es):
            require(model.observation_space==env.observation_space and model.action_space==env.action_space,'space mismatch')
            return lambda obs,c,t,h:int(model.predict(obs,deterministic=True)[0].item())
        run_policy(m['policy'],m['settings'],factory); require(parameter_hash(model.policy)==m['parameter_sha256'],'model mutated')
    for b in bs:
        def factory(env,frame,es):
            pol=BenchmarkPolicy(b['strategy'],BenchmarkConfig(**{k:v for k,v in b.items() if k not in ('id','strategy')})); pol.reset(float(frame.iloc[0]['Close']),seed=es)
            return lambda obs,c,t,h:pol.act(close=c,step=t,horizon=h)
        run_policy(b['id'],dict(state='S1',action='A1',reward='R1',drawdown_lambda=0.),factory)
    validate_grid(rows,names,ids,split); df=pd.DataFrame(rows); require(np.isfinite(df[['terminal_return','mdd','mean_stock_weight']]).all().all(),'nonfinite metrics')
    summaries,pairs=summarize(rows); s=pd.DataFrame(summaries); b1=df[df.policy=='B1'].set_index('episode_id').terminal_return; df['excess_b1']=df.terminal_return-df.episode_id.map(b1); s=s.merge(df.groupby('policy').excess_b1.mean().rename('mean_excess_b1'),on='policy'); df.to_csv(tmp/'episodes.csv',index=False); s.to_csv(tmp/'summary.csv',index=False); pd.DataFrame(pairs).to_csv(tmp/'paired_b0.csv',index=False)
    if not a.integration:
        r,g=group_rows(s.to_dict('records'),plan['roles']); r.to_csv(tmp/'role_summary.csv',index=False); g.to_csv(tmp/'group_summary.csv',index=False)
    verify_oos_plan(root,folder)
    for k,h in code.items(): check_hash(root,k,h)
    write(tmp/'run.json',dict(status='PASS',integration=a.integration,split=split,test_evaluated=not a.integration,plan_hash=plan['plan_hash'],models=len(models),benchmarks=len(bs),episodes=len(rows),policies=len(names),source_hashes=code,output_hashes={f.name:digest(f) for f in tmp.iterdir()})); tmp.rename(out); print('PASS',out)
if __name__=='__main__': main()
