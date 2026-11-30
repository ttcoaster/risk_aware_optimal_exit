"""Validation-only calibration. No model training, no test evaluation."""
import argparse
from pathlib import Path
from src.evaluation.exposure_matching import FAMILIES,schedule,action_at,match

def main():
    p=argparse.ArgumentParser()
    for k,v in [('plan-id','ablation71'),('reward-run','rewardval72'),('action-run','actionval73'),('state-run','stateval74')]: p.add_argument('--'+k,default=v)
    p.add_argument('--run-id',required=True); p.add_argument('--integration',action='store_true'); p.add_argument('--resume',action='store_true'); a=p.parse_args()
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
    from src.evaluation.engine import evaluate_episode,episode_seed
    from src.evaluation.metrics import distribution_metrics
    root=Path(__file__).resolve().parents[1]; pp=root/'artifacts/ablation_plans'/a.plan_id/'plan.json'; plan=read(pp); verify_plan(root,plan)
    cfg=plan['baseline_config']; e=cfg['environment']; seed=cfg['experiment']['evaluation_seed']; hashes={pp:digest(pp)}
    audit=read(root/next(k for k in plan['source_hashes'] if k.startswith('artifacts/baseline_integrity/'))); freeze=read(root/next(k for k in plan['source_hashes'] if k.endswith('/freeze.json')))
    base=root/'artifacts/evaluation'/audit['validation_run']; sources=[base]
    for family,run in [('reward',a.reward_run),('action',a.action_run),('state',a.state_run)]: sources.append(root/f'artifacts/{family}_evaluation'/run)
    expected={f"{alg}_{r}_seed{s}_{k}" for alg in ('PPO','A2C','DQN') for r in ('R1','R2') for s in (42,7,17,29,53) for k in (20480,51200,102400)}
    expected.update(f"{j['job_id']}_{k}" for j in plan['jobs'] for k in j['checkpoints'])
    loader=EpisodeLoader(root/e['manifest'],root/e['feature_dir']); scaler=FeatureScaler.load(root/e['scaler']); recs=loader.records('validation'); ids={r.episode_id for r in recs}; require(len(ids)==376,'validation count')
    tables=[]
    for i,folder in enumerate(sources):
        run=read(folder/'run.json'); require(run['status']=='PASS' and run['split']=='validation','source status')
        if i: require(run['test_evaluated'] is False and run['plan_hash']==plan['plan_hash'],'ablation linkage')
        else: require(run['plan_hash']==plan['baseline_plan_hash'],'baseline linkage')
        f=folder/'episodes.csv'; require(digest(f)==(run['output_hashes'] if i else freeze['validation_hashes'])['episodes.csv'],'episode hash'); hashes[f]=digest(f); hashes[folder/'run.json']=digest(folder/'run.json')
        d=pd.read_csv(f,dtype={'symbol':str},low_memory=False); require(set(d.split)=={'validation'} and not d.duplicated(['policy','episode_id']).any(),'source grid'); d=d[d.policy.isin(expected)].copy()
        # Reused baseline rows must agree on all economic metrics used here.
        tables.append(d[['policy','episode_id','terminal_return','mdd','mean_stock_weight']])
    d=pd.concat(tables,ignore_index=True); cols=['terminal_return','mdd','mean_stock_weight']; require(d.groupby(['policy','episode_id'])[cols].agg(lambda x:x.max()-x.min()).max().max()<1e-12,'duplicate baseline mismatch'); d=d.drop_duplicates(['policy','episode_id']); require(set(d.policy)==expected and len(expected)==255 and all(set(g.episode_id)==ids and len(g)==376 for _,g in d.groupby('policy')) and np.isfinite(d[cols]).all().all(),'RL grid')
    stats=[]
    for name,g in d.groupby('policy'):
        group,tail=name.rsplit('_seed',1); s,k=map(int,tail.split('_')); stats.append(dict(policy=name,group=group,seed=s,checkpoint=k,exposure=g.mean_stock_weight.mean(),**distribution_metrics(g.terminal_return),mean_mdd=g.mdd.mean()))
    st=pd.DataFrame(stats); means=st.groupby(['group','checkpoint']).ceq.mean().reset_index(); chosen=means.sort_values(['group','ceq','checkpoint'],ascending=[True,False,True]).groupby('group').head(1); require(len(chosen)==17,'group count')
    roles=pd.concat([st[st.checkpoint==102400].assign(role='fixed'),st.merge(chosen[['group','checkpoint']],on=['group','checkpoint']).assign(role='selected')]); require(len(roles)==170,'role count')
    out=root/'artifacts/exposure_evaluation'/a.run_id; tmp=out.with_name(out.name+'.partial'); require(not out.exists(),'output exists'); 
    if a.resume:
        require(not a.integration and tmp.is_dir(),'resume requires full partial directory')
        require(set(f.name for f in tmp.iterdir())=={'candidate_episodes.csv','candidate_summary.csv'},'unexpected partial files')
    else: tmp.mkdir(parents=True,exist_ok=False)
    if a.integration: recs=recs[:3]; days=[1,30,61]
    else: days=list(range(1,62))
    if a.resume:
        b=pd.read_csv(tmp/'candidate_episodes.csv',dtype={'symbol':str},float_precision='round_trip')
        c=pd.read_csv(tmp/'candidate_summary.csv',float_precision='round_trip')
        require(len(b)==68808 and len(c)==183 and not b.duplicated(['family','day','episode_id']).any(),'resume candidate grid')
        require(set(b.family)==set(FAMILIES) and set(b.day)==set(days) and set(b.split)=={'validation'},'resume candidate labels')
        require(all(len(g)==376 and set(g.episode_id)==ids for _,g in b.groupby(['family','day'])),'resume episode grid')
        require(np.isfinite(b[cols]).all().all(),'resume finite metrics')
        require(not c.duplicated(['family','day']).any() and set(zip(c.family,c.day))==set(zip(b.family,b.day)),'resume summary grid')
        for (family,day),g in b.groupby(['family','day']):
            v=c[(c.family==family)&(c.day==day)].iloc[0]
            expected_metrics=dict(exposure=g.mean_stock_weight.mean(),mean_mdd=g.mdd.mean(),**distribution_metrics(g.terminal_return))
            require(all(np.isclose(float(v[k]),float(val),rtol=0,atol=1e-12) for k,val in expected_metrics.items()),'resume summary mismatch')
        print('Reusing validated partial candidate CSVs',len(b),flush=True)
    else:
        env=FiniteHorizon(TrainingEnv(loader,scaler,split='validation',initial_shares=e['initial_shares'],costs=CostConfig(**e['costs']),reward_config=RewardConfig(mode='R1',drawdown_lambda=e['drawdown_lambda'])))
        rows=[]
        try:
            for family in ('EM1','EM2'):
                for day in days:
                    for r in recs:
                        events=schedule(family,day); m,_=evaluate_episode(env,r,loader.load(r.episode_id,expected_split='validation'),f'{family}_{day:02d}',lambda obs,c,t,h:action_at(events,t+1),episode_seed(r.episode_id,seed)); rows.append(dict(m,family=family,day=day))
                    print(family,day,len(rows),flush=True)
        finally: env.close()
        b=pd.DataFrame(rows); lookup={(int(r['day']),r['episode_id']):r for r in b[b.family=='EM1'].to_dict('records')}; random_rows=[]
        if not a.integration:
            for day in days:
                for r in recs:
                    events=schedule('EM3',day,r.episode_id,seed); actual=events[0][0] if events else 61; random_rows.append(dict(lookup[actual,r.episode_id],family='EM3',day=day,policy=f'EM3_{day:02d}'))
            b=pd.concat([b,pd.DataFrame(random_rows)],ignore_index=True)
        require(not b.duplicated(['family','day','episode_id']).any() and len(b)==(18 if a.integration else 68808),'candidate grid')
        b.to_csv(tmp/'candidate_episodes.csv',index=False)
        cs=[]
        for (family,day),g in b.groupby(['family','day']): cs.append(dict(family=family,day=int(day),exposure=g.mean_stock_weight.mean(),mean_mdd=g.mdd.mean(),**distribution_metrics(g.terminal_return)))
        c=pd.DataFrame(cs); c.to_csv(tmp/'candidate_summary.csv',index=False)
    if not a.integration:
        matches=[]; pairs=[]; rl={n:g.set_index('episode_id') for n,g in d.groupby('policy')}; bm={(f,int(k)):g.set_index('episode_id') for (f,k),g in b.groupby(['family','day'])}
        for r in roles.to_dict('records'):
            for family in FAMILIES:
                q=c[c.family==family].set_index('day'); day=match(r['exposure'],q.exposure.to_dict()); v=q.loc[day]; gap=r['exposure']-v.exposure
                m=dict(role=r['role'],group=r['group'],seed=r['seed'],checkpoint=r['checkpoint'],policy=r['policy'],family=family,day=day,random_seed=seed,rl_exposure=r['exposure'],benchmark_exposure=v.exposure,exposure_gap=gap,abs_exposure_gap=abs(gap),within_1pp=abs(gap)<=.01,rl_ceq=r['ceq'],benchmark_ceq=v.ceq,delta_ceq=r['ceq']-v.ceq,delta_return=r['mean_return']-v.mean_return,delta_mdd=r['mean_mdd']-v.mean_mdd); matches.append(m)
                x=rl[r['policy']]; y=bm[family,day]; require(x.index.is_unique and y.index.is_unique and set(x.index)==set(y.index)==ids,'pair grid')
                x_num=x[cols].astype('float64'); y_num=y.loc[x.index,cols].astype('float64'); require(np.isfinite(x_num).all().all() and np.isfinite(y_num).all().all(),'nonfinite paired metrics'); z=x_num-y_num
                for eid,row in z.iterrows(): pairs.append(dict(role=r['role'],policy=r['policy'],family=family,day=day,episode_id=eid,delta_return=row.terminal_return,delta_mdd=row.mdd,delta_exposure=row.mean_stock_weight))
        m=pd.DataFrame(matches); require(len(m)==510,'matching count'); m.to_csv(tmp/'matches.csv',index=False); pd.DataFrame(pairs).to_csv(tmp/'paired_exposure.csv',index=False); m.groupby(['role','group','family'])[['rl_exposure','benchmark_exposure','exposure_gap','abs_exposure_gap','within_1pp','rl_ceq','benchmark_ceq','delta_ceq','delta_return','delta_mdd']].mean().reset_index().to_csv(tmp/'group_summary.csv',index=False)
        write_json(tmp/'calibration.json',dict(status='CALIBRATED_NOT_FROZEN',split='validation',plan_hash=plan['plan_hash'],rule='minimum absolute exposure gap; ties earliest day',schedule_version=1,random_seed=seed,matches=m[['role','policy','family','day']].to_dict('records')))
    require(all(digest(k)==v for k,v in hashes.items()),'source changed'); verify_plan(root,plan)
    write_json(tmp/'run.json',dict(status='PASS',integration=a.integration,resumed=a.resume,split='validation',test_evaluated=False,plan_hash=plan['plan_hash'],candidate_episodes=len(b),candidates=len(c),matches=0 if a.integration else 510,source_hashes={k.relative_to(root).as_posix():v for k,v in hashes.items()},output_hashes={f.name:digest(f) for f in tmp.iterdir()})); tmp.rename(out); print('PASS',out)
if __name__=='__main__': main()
