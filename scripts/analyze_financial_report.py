import argparse,json,os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.reporting.financial_report import *

def main():
    a=argparse.ArgumentParser(); a.add_argument('--report-id',default='report91'); a.add_argument('--learning-id',default='learning92'); a.add_argument('--ablation-id',default='ablation94'); a.add_argument('--run-id',required=True); args=a.parse_args()
    root=Path('artifacts'); report=root/'final_report'/args.report_id/'report_manifest.json'; r=json.loads(report.read_text()); require(r['status']=='PASS','report status')
    audit=root/'oos_audit'/r['audit_run']/'run.json'; require(digest(audit)==r['audit_sha256'],'audit hash')
    aj=json.loads(audit.read_text()); require(aj['status']=='PASS','audit status')
    sources={str(report):digest(report),str(audit):digest(audit)}
    def load(folder,names,frozen=False):
        j,d=read_run(folder,names,frozen)
        for n in ['run.json']+names: sources[str(folder/n)]=digest(folder/n)
        return j,d
    _,o=load(root/'oos_evaluation'/'oos82',['group_summary.csv','summary.csv'],True)
    _,s=load(root/'oos_statistics'/'statistics84',['primary.csv','bootstrap.csv'],True)
    _,c=load(root/'oos_costs'/'costs85',['group_summary.csv','exposure_summary.csv'],True)
    _,u=load(root/'oos_subgroups'/'subgroups86',['group_summary.csv','subgroup_counts.csv'],True)
    lj,l=load(root/'learning_dynamics'/args.learning_id,['checkpoint_group.csv']); require(lj['report_id']==args.report_id,'learning link')
    bj,b=load(root/'ablation_report'/args.ablation_id,['contrasts.csv']); require(bj['report_id']==args.report_id and bj['learning_id']==args.learning_id,'ablation link')
    tables,facts=build(o['group_summary.csv'],o['summary.csv'],l['checkpoint_group.csv'],s['primary.csv'],c['group_summary.csv'],c['exposure_summary.csv'],u['group_summary.csv'],u['subgroup_counts.csv'],b['contrasts.csv'])
    boot=s['bootstrap.csv']; grid(boot,['left','right','block_length'],204); require(set(boot.block_length)=={3,6,9},'bootstrap grid'); parity(s['primary.csv'],boot[boot.block_length==6],['left','right'],['delta_ceq','p_holm'])
    tables['bootstrap_sensitivity']=boot.groupby('block_length').agg(contrasts=('p_raw','size'),raw_rejections=('p_raw',lambda x:(x<.05).sum()),holm_rejections=('p_holm',lambda x:(x<.05).sum()),min_holm=('p_holm','min')).reset_index()
    out=root/'financial_report'/args.run_id; tmp=out.with_name(out.name+'.partial'); require(not out.exists() and not tmp.exists(),'output already exists'); tmp.mkdir(parents=True)
    for n,d in tables.items(): d.to_csv(tmp/(n+'.csv'),index=False)
    f=tables['rl_performance'].query("role=='fixed'"); bench=tables['benchmark_performance']; em=tables['exposure_comparison'].query("role=='fixed' and family=='EM1' and cost_multiplier==1")
    def save(name,ax,ylabel):
        ax.set_ylabel(ylabel); ax.axhline(0,color='gray',linewidth=.6); ax.figure.tight_layout(); ax.figure.savefig(tmp/(name+'.png'),dpi=160); plt.close(ax.figure)
    d=pd.concat([f.set_index('group').ceq_mean,bench.set_index('policy').ceq]).sort_values()*100
    save('fixed_ceq',d.plot.bar(figsize=(13,5)), 'CEQ (%)')
    save('return_risk',f.set_index('group')[['mean_return_mean','mean_mdd_mean']].mul(100).plot.bar(figsize=(12,5)), 'Return / drawdown (%)')
    save('em1_delta',em.set_index('group').delta_ceq.sort_values().mul(10000).plot.bar(figsize=(12,5)), 'CEQ difference (bp)')
    save('cost_sensitivity',tables['cost_sensitivity'].query("role=='fixed'").pivot(index='group',columns='cost_multiplier',values='ceq_mean').mul(100).plot.bar(figsize=(13,5)), 'CEQ (%)')
    save('market_outcome',tables['subgroup_performance'].query("role=='fixed' and axis=='market_outcome' and subgroup!='flat'").pivot(index='group',columns='subgroup',values='ceq_mean').mul(100).plot.bar(figsize=(13,5)), 'CEQ (%)')
    (tmp/'limitations.md').write_text('''# Limitations\n- Fixed stocks and five seeds; 45 start dates, overlapping 60-step episodes.\n- Ex-post market outcome groups are descriptive, not real-time regime signals.\n- EM schedules frozen on validation; exposure gaps remain, not causal alpha.\n- Cost scenarios are synthetic, not historical fee reconstruction.\n- Adjusted prices and synthetic share holdings do not reconstruct cash dividends.\n- Basic bootstrap CI implemented; STEP 8-1 README described percentile CI. No retrospective change.\n- No primary Holm rejection; absence of evidence is not equivalence.\n- Reward-induced immediate liquidation and action rounding require future redesign on fresh data.\n- SB3 algorithms are library implementations; custom environment and evaluation are project contributions.\n''',encoding='utf-8')
    for path,h in sources.items(): require(digest(path)==h,'source changed')
    j={'status':'PASS','report_id':args.report_id,'learning_id':args.learning_id,'ablation_id':args.ablation_id,'training_performed':False,'new_test_evaluation':False,'descriptive_only':True,'facts':facts,'rows':{n:len(d) for n,d in tables.items()},'source_hashes':sources,'output_hashes':{p.name:digest(p) for p in tmp.iterdir()}}
    (tmp/'run.json').write_text(json.dumps(j,indent=2),encoding='utf-8'); tmp.rename(out); print(json.dumps(facts,indent=2)); print('PASS',out.resolve())
if __name__=='__main__': main()
