import argparse,json,hashlib
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.reporting.learning import monitor,progress,validation,aggregate,check,METRICS
from src.reporting.inventory import digest,safe,verify

def run(root,report_id,run_id):
    src=root/'artifacts/final_report'/report_id; m=json.loads((src/'report_manifest.json').read_text(encoding='utf-8-sig')); check(m['status']=='PASS','inventory status'); verify(src,m['output_hashes'])
    audit=root/'artifacts/oos_audit'/m['audit_run']/'run.json'; check(digest(audit)==m['audit_sha256'],'audit hash')
    jobs=pd.read_csv(src/'training_jobs.csv'); cp=pd.read_csv(src/'checkpoint_inventory.csv'); check(len(jobs)==85 and jobs.job.nunique()==85 and len(cp)==255 and cp.policy.nunique()==255,'inventory grid'); check((jobs.groupby('group').seed.nunique()==5).all(),'seed grid')
    hashes={};
    def load(name,**kw):
        p=safe(root,name); hashes[name]=digest(p); return pd.read_csv(p,**kw)
    ms=[]; ps=[]; vs=[]
    for j in jobs.itertuples():
        meta=dict(job=j.job,group=j.group,algorithm=j.algorithm,seed=j.seed)
        ms.append(monitor(load(j.folder+'/train.monitor.csv',skiprows=1)).assign(**meta)); ps.append(progress(load(j.folder+'/progress.csv'),j.algorithm).assign(**meta))
    seen=set(); calendar=None
    for name in m['validation_sources']:
        d=load(name,low_memory=False); folder=Path(name).parent.name
        for c in cp.itertuples():
            # Each job belongs to exactly one training/evaluation family.
            j=jobs.loc[jobs.job==c.job].iloc[0]; family=Path(j.folder).parts[1]; expected={'tracked_training':'fullval65','training':'fullval65','full_training':'fullval65','reward_training':'rewardval72','action_training':'actionval73','state_training':'stateval74'}.get(family)
            if expected!=folder: continue
            g=d[d.policy==c.policy]; v=validation(g); ids=set(g.episode_id); check(calendar is None or ids==calendar,'calendar mismatch'); calendar=ids; check(c.policy not in seen,'duplicate checkpoint'); seen.add(c.policy); vs.append(dict(policy=c.policy,group=c.group,seed=c.seed,checkpoint=c.checkpoint,**v))
    check(len(seen)==255,'missing checkpoint'); a=pd.concat(ms); b=pd.concat(ps); c=pd.DataFrame(vs)
    am=aggregate(a,['group','transition'],['episode_reward','episode_length','one_step_rate']); bm=aggregate(b,['group','metric','transition'],['value']); cm=aggregate(c,['group','checkpoint'],list(vs[0].keys())[4:]);
    out=root/'artifacts/learning_dynamics'/run_id; tmp=out.with_name(out.name+'.partial'); check(not out.exists() and not tmp.exists(),'output exists'); tmp.mkdir(parents=True)
    early=c[c.checkpoint==20480].set_index(['group','seed']); late=c[c.checkpoint==102400].set_index(['group','seed']); changes=(late.select_dtypes('number').drop(columns='checkpoint')-early.select_dtypes('number').drop(columns='checkpoint')).reset_index(); tables={'checkpoint_changes':changes,'monitor_seed':a,'progress_seed':b,'checkpoint_seed':c,'monitor_group':am,'progress_group':bm,'checkpoint_group':cm}
    for name,d in tables.items(): d.to_csv(tmp/(name+'.csv'),index=False)
    def plot(d,x,y,groups,title,name):
        fig,ax=plt.subplots(figsize=(9,5))
        for group in groups:
            g=d[d.group==group].sort_values(x); xx=g[x].to_numpy(float); yy=g[y+'_mean'].to_numpy(float); sd=g[y+'_std'].to_numpy(float); ax.plot(xx,yy,label=group); ax.fill_between(xx,yy-sd,yy+sd,alpha=.12)
        ax.set(xlabel='Environment transitions',ylabel=y,title=title); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(tmp/(name+'.png'),dpi=180); plt.close(fig)
    for reward in ['R1','R2']:
        groups=[a+'_'+reward for a in ['PPO','A2C','DQN']]
        for y in ['episode_reward','episode_length']: plot(am,'transition',y,groups,reward+' training (mean ± seed SD)',reward+'_'+y)
        for y in ['ceq','immediate_exit_rate','mean_exposure']: plot(cm,'checkpoint',y,groups,reward+' validation (mean ± seed SD)',reward+'_validation_'+y)
    for alg,metrics in METRICS.items():
        for metric in metrics:
            plot(bm[bm.metric==metric],'transition','value',[alg+'_R1',alg+'_R2'],alg+' '+metric+' (mean ± seed SD)',alg+'_'+metric.replace('/','_'))
    for groups,name in [(['PPO_R1','R2L010_PPO_R2','R2L025_PPO_R2','PPO_R2'],'reward_lambda'),(['DQN_R1','A0_DQN_R1','A2_DQN_R1'],'action_dqn'),(['PPO_R1','S0_PPO_R1'],'state_ppo')]:
        for y in ['ceq','immediate_exit_rate','pooled_noop_rate']:
            plot(cm,'checkpoint',y,groups,name+' validation',name+'_'+y)
    verify(root,hashes); result=dict(status='PASS',report_id=report_id,jobs=85,checkpoints=255,rows={k:len(v) for k,v in tables.items()},training_performed=False,new_test_evaluation=False,source_hashes=hashes,output_hashes={p.name:digest(p) for p in tmp.iterdir()}); (tmp/'run.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); tmp.rename(out); print('PASS',out)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--report-id',default='report91'); p.add_argument('--run-id',required=True); a=p.parse_args(); run(Path.cwd(),a.report_id,a.run_id)
