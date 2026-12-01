"""Validation-only threshold sensitivity; no model training."""
import argparse
from pathlib import Path
from dataclasses import asdict
from src.evaluation.benchmark_sensitivity import candidates,select

def main():
    p=argparse.ArgumentParser(); p.add_argument('--plan-id',default='ablation71'); p.add_argument('--exposure-run',default='exposure75'); p.add_argument('--run-id',required=True); p.add_argument('--integration',action='store_true'); a=p.parse_args()
    if not all(v.isascii() and v.isalnum() for v in vars(a).values() if isinstance(v,str)): p.error('invalid ID')
    import pandas as pd
    import numpy as np
    from src.experiments.state_ablation import read,verify_plan,write_json
    from src.experiments.configuration import require,digest
    from src.data.episode_loader import EpisodeLoader
    from src.data.observation_scaler import FeatureScaler
    from src.envs.training_env import TrainingEnv
    from src.envs.finite_horizon import FiniteHorizon
    from src.envs.accounting import CostConfig
    from src.envs.rewards import RewardConfig
    from src.policies.benchmarks import BenchmarkPolicy
    from src.evaluation.engine import evaluate_episode,episode_seed
    from src.evaluation.metrics import distribution_metrics
    root=Path(__file__).resolve().parents[1]; pp=root/'artifacts/ablation_plans'/a.plan_id/'plan.json'; plan=read(pp); verify_plan(root,plan)
    ep=root/'artifacts/exposure_evaluation'/a.exposure_run; run=read(ep/'run.json'); require(run['status']=='PASS' and run['integration'] is False and run['test_evaluated'] is False and run['split']=='validation' and run['plan_hash']==plan['plan_hash'],'exposure linkage')
    hashes={pp:digest(pp),ep/'run.json':digest(ep/'run.json')}
    for k,v in run['output_hashes'].items(): require(digest(ep/k)==v,'exposure output hash'); hashes[ep/k]=v
    for k,v in run['source_hashes'].items(): require(digest(root/k)==v,'exposure source hash'); hashes[root/k]=v
    audit=read(root/next(k for k in plan['source_hashes'] if k.startswith('artifacts/baseline_integrity/'))); base=root/'artifacts/evaluation'/audit['validation_run']/'episodes.csv'; require(base in hashes,'baseline source')
    cfg=plan['baseline_config']; e=cfg['environment']; seed=cfg['experiment']['evaluation_seed']; loader=EpisodeLoader(root/e['manifest'],root/e['feature_dir']); scaler=FeatureScaler.load(root/e['scaler']); recs=loader.records('validation'); require(len(recs)==376,'validation count'); recs=recs[:3] if a.integration else recs; ids={r.episode_id for r in recs}
    b=pd.read_csv(base); b=b[b.episode_id.isin(ids)]; refs={'SL05':'B2','TP10':'B3','TPSL_T10_S05':'B4','TR05':'B5'}; cols=['terminal_return','mdd','mean_stock_weight']; out=root/'artifacts/benchmark_sensitivity'/a.run_id; tmp=out.with_name(out.name+'.partial'); require(not out.exists(),'output exists'); tmp.mkdir(parents=True,exist_ok=False)
    env=FiniteHorizon(TrainingEnv(loader,scaler,split='validation',initial_shares=e['initial_shares'],costs=CostConfig(**e['costs']),reward_config=RewardConfig(mode='R1',drawdown_lambda=e['drawdown_lambda'])))
    rows=[]; summaries=[]; checks=[]
    try:
        for name,family,strategy,conf in candidates():
            group=[]
            for r in recs:
                frame=loader.load(r.episode_id,expected_split='validation'); pol=BenchmarkPolicy(strategy,conf); es=episode_seed(r.episode_id,seed); pol.reset(float(frame.iloc[0]['Close']),seed=es)
                m,_=evaluate_episode(env,r,frame,name,lambda obs,c,t,h:pol.act(close=c,step=t,horizon=h),es); group.append(dict(m,candidate=name,family=family))
            d=pd.DataFrame(group); require(set(d.episode_id)==ids and len(d)==len(ids) and np.isfinite(d[cols]).all().all(),'candidate grid'); rows.extend(group)
            summaries.append(dict(candidate=name,family=family,strategy=strategy,**asdict(conf),**distribution_metrics(d.terminal_return),mean_mdd=d.mdd.mean(),mean_exposure=d.mean_stock_weight.mean()))
            if name in refs:
                x=d.set_index('episode_id')[cols]; y=b[b.policy==refs[name]].set_index('episode_id'); require(y.index.is_unique and set(y.index)==ids,'baseline grid'); err=float((x-y.loc[x.index,cols]).abs().max().max()); require(err<1e-10,'baseline reproduction '+name); checks.append(dict(candidate=name,baseline=refs[name],max_error=err))
            print(name,len(rows),flush=True)
    finally: env.close()
    require(len(rows)==18*len(ids) and len(checks)==4,'counts'); chosen=select(summaries) if not a.integration else []
    pd.DataFrame(rows).to_csv(tmp/'episodes.csv',index=False); pd.DataFrame(summaries).to_csv(tmp/'summary.csv',index=False); pd.DataFrame(checks).to_csv(tmp/'baseline_checks.csv',index=False)
    if chosen:
        pd.DataFrame(chosen).to_csv(tmp/'selected.csv',index=False); write_json(tmp/'selection.json',dict(status='SELECTED_NOT_FROZEN',split='validation',plan_hash=plan['plan_hash'],rule='max CEQ per family; ties lexicographic ID',selected=chosen))
    require(all(digest(k)==v for k,v in hashes.items()),'source changed'); verify_plan(root,plan)
    write_json(tmp/'run.json',dict(status='PASS',integration=a.integration,split='validation',test_evaluated=False,plan_hash=plan['plan_hash'],candidates=18,episodes=len(rows),selected=len(chosen),baseline_checks=len(checks),source_hashes={k.relative_to(root).as_posix():v for k,v in hashes.items()},output_hashes={f.name:digest(f) for f in tmp.iterdir()})); tmp.rename(out); print('PASS',out)
if __name__=='__main__': main()
