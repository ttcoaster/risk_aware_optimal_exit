import argparse
from pathlib import Path
from src.experiments.action_ablation import read,verify_plan,registry,write_json
from src.experiments.configuration import require,digest

def main():
    p=argparse.ArgumentParser(); p.add_argument('--training-run',required=True); p.add_argument('--run-id',required=True); a=p.parse_args()
    if not all(x.isascii() and x.isalnum() for x in vars(a).values()): p.error('ASCII alphanumeric IDs required')
    import pandas as pd
    import torch
    from stable_baselines3 import PPO,DQN
    from src.envs.action_ablation import make_action_env
    from src.evaluation.action_engine import evaluate_action_episode
    from src.experiments.checkpoint_tracking import parameter_hash
    from src.data.episode_loader import EpisodeLoader
    from src.data.observation_scaler import FeatureScaler
    from src.envs.training_env import TrainingEnv
    from src.envs.finite_horizon import FiniteHorizon
    from src.envs.accounting import CostConfig
    from src.envs.rewards import RewardConfig
    from src.evaluation.engine import evaluate_episode,episode_seed,summarize
    root=Path(__file__).resolve().parents[1]; folder=root/'artifacts/action_training'/a.training_run; plan=read(folder/'plan.json'); verify_plan(root,plan)
    summary=read(folder/'summary.json'); require(summary['status']=='PASS' and summary['integration'] is False and summary['jobs']==25 and summary['checkpoints']==75 and summary['total_steps']==2560000,'full action run required'); reg=registry(plan,folder)
    audit=read(root/next(k for k in plan['source_hashes'] if k.startswith('artifacts/baseline_integrity/'))); val=root/'artifacts/evaluation'/audit['validation_run']; freeze=read(root/next(k for k in plan['source_hashes'] if k.endswith('/freeze.json')))
    require(digest(val/'episodes.csv')==freeze['validation_hashes']['episodes.csv'],'baseline episodes hash')
    base=pd.read_csv(val/'episodes.csv',dtype={'symbol':str}); names=['B0','B1']+[f'{alg}_{r}_seed{s}_{k}' for alg in ('PPO','DQN') for r in ('R1','R2') for s in (42,7,17,29,53) for k in (20480,51200,102400)]; base=base[base.policy.isin(names)].copy()
    cfg=plan['baseline_config']; e=cfg['environment']; torch.set_num_threads(cfg['experiment']['torch_threads']); loader=EpisodeLoader(root/e['manifest'],root/e['feature_dir']); scaler=FeatureScaler.load(root/e['scaler']); recs=loader.records('validation'); ids={r.episode_id for r in recs}; require(len(ids)==376,'validation count')
    require(set(base.policy)==set(names) and all(set(g.episode_id)==ids and len(g)==376 for _,g in base.groupby('policy')) and set(base.split)=={'validation'},'baseline grid')
    out=root/'artifacts/action_evaluation'/a.run_id; tmp=out.with_name(out.name+'.partial'); require(not out.exists(),'output exists'); tmp.mkdir(parents=True,exist_ok=False)
    rows=[]; hashes={}
    for j,x,path in reg:
        model={"PPO":PPO,"DQN":DQN}[j["algorithm"]].load(path,device='cpu'); require(model.num_timesteps==x['step'] and parameter_hash(model.policy)==x['parameter_sha256'],'checkpoint load'); hashes[path.relative_to(root).as_posix()]=x['model_sha256']; name=f"{j['job_id']}_{x['step']}"
        env=FiniteHorizon(make_action_env(TrainingEnv(loader,scaler,split='validation',initial_shares=e['initial_shares'],costs=CostConfig(**e['costs']),reward_config=RewardConfig(mode=j['settings']['reward'],drawdown_lambda=j['settings']['drawdown_lambda'])),j['variant']))
        traces=[]
        try:
            require(model.observation_space==env.observation_space and model.action_space==env.action_space,'space mismatch')
            for r in recs:
                m,t=evaluate_action_episode(env,r,loader.load(r.episode_id,expected_split='validation'),name,lambda obs,c,t,h:int(model.predict(obs,deterministic=True)[0].item()),episode_seed(r.episode_id,cfg['experiment']['evaluation_seed']),variant=j['variant']); rows.append(m); traces.extend(t)
        finally: env.close()
        pd.DataFrame(traces).to_csv(tmp/'steps.csv',mode='a',header=not (tmp/'steps.csv').exists(),index=False); print(name,len(rows),'/28200',flush=True)
    new=pd.DataFrame(rows); require(len(new)==28200 and new.policy.nunique()==75 and not new.duplicated(['policy','episode_id']).any() and all(set(g.episode_id)==ids for _,g in new.groupby('policy')),'new grid'); df=pd.concat([base,new],ignore_index=True); require(len(df)==137*376 and set(df.split)=={'validation'},'combined grid')
    summaries,pairs=summarize(df.to_dict('records')); s=pd.DataFrame(summaries); b1=df[df.policy=='B1'].set_index('episode_id').terminal_return; df['excess_b1']=df.terminal_return-df.episode_id.map(b1); df['immediate_exit']=df.exit_100_step.eq(1); df['full_exit']=df.exit_100_step.notna(); df['one_share']=df.remaining_fraction.eq(.01); df['partial_sale']=(df.fills>0)&((df.fills>1)|(df.remaining_fraction>0))
    behavior=df.groupby('policy').agg(immediate_exit_rate=('immediate_exit','mean'),full_exit_rate=('full_exit','mean'),one_share_rate=('one_share','mean'),mean_noop_rate=('noop_rate','mean'),mean_excess_b1=('excess_b1','mean'),mean_steps=('steps','mean'),partial_sale_rate=('partial_sale','mean')).reset_index(); s=s.merge(behavior,on='policy'); rl=s[~s.policy.isin(['B0','B1'])].copy(); rl['variant']=rl.policy.map(lambda n:n.split('_')[0] if n.startswith(('A0_','A2_')) else 'A1'); rl['algorithm']=rl.policy.map(lambda n:n.split('_')[1] if n.startswith(('A0_','A2_')) else n.split('_')[0]); rl['reward']=rl.policy.map(lambda n:n.split('_')[2] if n.startswith(('A0_','A2_')) else n.split('_')[1]); rl['seed']=rl.policy.str.extract(r'_seed(\d+)_').astype(int); rl['checkpoint']=rl.policy.str.extract(r'_(\d+)$').astype(int); g=rl.groupby(['variant','algorithm','reward','checkpoint']); require(len(g)==27 and g.seed.nunique().eq(5).all(),'seed grid'); metrics=['ceq','mean_return','mean_mdd','cvar_loss','mean_exposure','immediate_exit_rate','full_exit_rate','one_share_rate','mean_noop_rate','mean_excess_b1','partial_sale_rate']; agg=g[metrics].agg(['mean','std']); agg.columns=['_'.join(c) for c in agg.columns]; agg=agg.reset_index(); selected=agg.sort_values(['variant','algorithm','reward','ceq_mean','checkpoint'],ascending=[True,True,True,False,True]).groupby(['variant','algorithm','reward']).head(1)
    df.to_csv(tmp/'episodes.csv',index=False); s.to_csv(tmp/'summary.csv',index=False); rl.to_csv(tmp/'learning_curves.csv',index=False); agg.to_csv(tmp/'seed_summary.csv',index=False); selected.to_csv(tmp/'selected_groups.csv',index=False); pd.DataFrame(pairs).to_csv(tmp/'paired_b0.csv',index=False)
    paired=[]
    for j,x,path in reg:
        name=f"{j['job_id']}_{x['step']}"; baseline=f"{j['baseline_job_id']}_{x['step']}"
        left=df[df.policy==name].set_index('episode_id'); right=df[df.policy==baseline].set_index('episode_id')
        require(set(left.index)==set(right.index)==ids,'paired grid')
        for eid in sorted(ids):
            paired.append(dict(policy=name,baseline=baseline,episode_id=eid,seed=j['seed'],checkpoint=x['step'],variant=j['variant'],algorithm=j['algorithm'],reward=j['baseline_reward'],delta_return=left.at[eid,'terminal_return']-right.at[eid,'terminal_return'],delta_mdd=left.at[eid,'mdd']-right.at[eid,'mdd'],delta_exposure=left.at[eid,'mean_stock_weight']-right.at[eid,'mean_stock_weight']))
    pd.DataFrame(paired).to_csv(tmp/'paired_action.csv',index=False)
    verify_plan(root,plan); require(all(digest(root/k)==v for k,v in hashes.items()),'model changed'); write_json(tmp/'run.json',dict(status='PASS',plan_hash=plan['plan_hash'],training_run=a.training_run,split='validation',test_evaluated=False,new_episodes=len(new),episodes=len(df),policies=137,output_hashes={p.name:digest(p) for p in tmp.glob('*.csv')})); tmp.rename(out); print('PASS',len(df),out)
if __name__=='__main__': main()
