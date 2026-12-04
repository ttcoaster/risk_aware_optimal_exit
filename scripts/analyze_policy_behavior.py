import argparse,json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.reporting.inventory import read,digest,verify,require,PLAN
from src.reporting.behavior import classify,summarize,aggregate

def run(root,report_id,learning_id,run_id):
    report=root/'artifacts/final_report'/report_id; m=read(report/'report_manifest.json'); verify(report,m['output_hashes'])
    learn=root/'artifacts/learning_dynamics'/learning_id; l=read(learn/'run.json'); require(l['status']=='PASS' and l['report_id']==report_id,'learning link'); verify(learn,l['output_hashes'])
    ap=root/'artifacts/oos_audit'/m['audit_run']/'run.json'; require(digest(ap)==m['audit_sha256'],'audit hash'); audit=read(ap); require(audit['status']=='PASS' and audit['plan_hash']==PLAN,'audit status')
    base=root/'artifacts/oos_evaluation'/audit['run_ids']['oos_run']; names=['episodes.csv','steps.csv','role_summary.csv']; hashes={str((base/n).relative_to(root)):audit['source_hashes'][(base/n).relative_to(root).as_posix()] for n in names}; verify(root,hashes)
    e,t,r=[pd.read_csv(base/n,dtype={'symbol':str}) for n in names]; require(len(e)==53640 and len(t)==1368528 and len(r)==170,'source counts'); require(set(e.split)==set(t.split)=={'test'},'split')
    t=classify(t); a=summarize(t,e); p,roles,g=aggregate(a,r)
    # All fixed groups, fixed seed 42; choose median B0 return within each sign, not RL performance.
    b=e[e.policy=='B0'].sort_values(['terminal_return','episode_id']); cases=[]
    for sign,subset in [('down',b[b.terminal_return<0]),('up',b[b.terminal_return>0])]:
        cases.append(dict(case=sign,episode_id=subset.iloc[len(subset)//2].episode_id,b0_return=subset.iloc[len(subset)//2].terminal_return))
    cases=pd.DataFrame(cases); chosen=r[(r.role=='fixed')&(r.seed==42)&r.group.isin(['PPO_R1','PPO_R2','A2C_R1','A2C_R2','DQN_R1','A2_DQN_R1'])]; require(len(chosen)==6,'case policies')
    trace=t[t.episode_id.isin(cases.episode_id)&t.policy.isin(list(chosen.policy)+['B0','B1'])].merge(cases,on='episode_id'); trace['label']=trace.policy.map(dict(zip(chosen.policy,chosen.group))).fillna(trace.policy)
    out=root/'artifacts/policy_behavior'/run_id; tmp=out.with_name(out.name+'.partial'); require(not out.exists() and not tmp.exists(),'output exists'); tmp.mkdir(parents=True)
    tables={'episode_behavior':a,'policy_behavior':p,'role_behavior':roles,'group_behavior':g,'case_selection':cases,'case_traces':trace}
    for k,d in tables.items(): d.to_csv(tmp/(k+'.csv'),index=False)
    fixed=g[g.role=='fixed'].set_index('group'); fig,ax=plt.subplots(figsize=(11,6)); fixed[['fill_rate_mean','blocked_rate_mean','allowed_no_fill_rate_mean']].plot.bar(stacked=True,ax=ax); ax.set_ylabel('Mean seed fraction of sell requests'); fig.tight_layout(); fig.savefig(tmp/'execution_outcomes.png',dpi=180); plt.close(fig)
    for metric in ['immediate_exit_rate_mean','mean_steps_mean']:
        fig,ax=plt.subplots(figsize=(11,5)); fixed[metric].plot.bar(ax=ax); ax.set_ylabel(metric); fig.tight_layout(); fig.savefig(tmp/(metric+'.png'),dpi=180); plt.close(fig)
    for case,d in trace.groupby('case'):
        fig,ax=plt.subplots(figsize=(10,5));
        for label,x in d.groupby('label'):
            x=x.sort_values('step'); ax.step([0]+x.step.tolist(),[100]+x.shares.tolist(),where='post',label=label)
        ax.set(xlabel='Decision step',ylabel='Remaining shares',title=f'{case}: median B0 return within sign (seed 42)'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(tmp/(case+'_shares.png'),dpi=180); plt.close(fig)
    verify(root,hashes); result=dict(status='PASS',report_id=report_id,learning_id=learning_id,rows={k:len(v) for k,v in tables.items()},training_performed=False,new_test_evaluation=False,descriptive_only=True,source_hashes=hashes,output_hashes={p.name:digest(p) for p in tmp.iterdir()}); (tmp/'run.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); tmp.rename(out); print('PASS',out)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--report-id',default='report91'); p.add_argument('--learning-id',default='learning92'); p.add_argument('--run-id',required=True); a=p.parse_args(); require(all(x.isascii() and x.isalnum() for x in vars(a).values()),'invalid ID'); run(Path.cwd(),a.report_id,a.learning_id,a.run_id)
