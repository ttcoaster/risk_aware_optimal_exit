"""Descriptive frozen-policy subgroup analysis; no fitting or hypothesis search."""
import numpy as np
import pandas as pd
from src.experiments.configuration import require
from src.oos.evaluation import validate_grid
from src.oos.exposure import inventory, stats

def partitions(plan, rl):
    cal = pd.DataFrame(
    plan['test_episodes']
    ).set_index('episode_id')

    b = rl[
        rl.policy == 'B0'
    ].set_index('episode_id')

    require(cal.index.is_unique, 'duplicate calendar')
    require(b.index.is_unique, 'duplicate B0 episode')
    require(set(b.index)==set(cal.index),'B0 calendar')
    cal['market_outcome']=np.select([b.terminal_return.reindex(cal.index)>0,b.terminal_return.reindex(cal.index)<0],['up','down'],default='flat')
    cal['start_year']=cal.start_date.str[:4]
    cal['nonoverlap_offset']=cal.offset.astype(str)
    result=[('all','all',set(cal.index))]
    for axis in ('symbol','start_year','market_outcome','nonoverlap_offset'):
        for key,g in cal.groupby(axis): result.append((axis,str(key),set(g.index)))
    return cal,result

def behavior(g):
    n=len(g); sold=g.first_sale_step.notna(); exited=g.exit_100_step.notna(); requested=g.sell_requests>0
    require(n>0 and (g.steps.between(1,60)).all(),'steps')
    require((g.fills<=g.sell_requests).all() and (g.cancelled_orders<=g.sell_requests-g.fills).all(),'orders')
    require((exited==(g.remaining_fraction==0)).all(),'exit flag')
    def conditional(col,mask): return float(g.loc[mask,col].mean()) if mask.any() else np.nan
    return dict(n=n,first_sale_rate=float(sold.mean()),full_exit_rate=float(exited.mean()),immediate_exit_rate=float(g.exit_100_step.eq(1).mean()),first_sale_step=conditional('first_sale_step',sold),exit_step=conditional('exit_100_step',exited),mean_steps=float(g.steps.mean()),mean_remaining_fraction=float(g.remaining_fraction.mean()),mean_reward=float(g.reward_sum.mean()),mean_risk_penalty=float(g.risk_penalty.mean()),mean_noop_rate=conditional('noop_rate',requested),request_episode_rate=float(requested.mean()),pooled_noop_rate=float((g.sell_requests-g.fills).sum()/g.sell_requests.sum()) if requested.any() else np.nan,mean_cancelled_orders=float(g.cancelled_orders.mean()),mean_fills=float(g.fills.mean()),mean_cost_fraction=float(g.cost_fraction.mean()))

def analyze(plan,rl,bm):
    ids={r['episode_id'] for r in plan['test_episodes']}; names=[m['policy'] for m in plan['models']]+[b['id'] for b in plan['benchmarks']]; inv=inventory(plan)
    validate_grid(rl.to_dict('records'),names,ids,'test'); validate_grid(bm.to_dict('records'),[f'{f}_{d:02d}' for f,d in inv],ids,'test')
    cal,parts=partitions(plan,rl)
    for df in (rl,bm):
        for col in ('symbol','start_date','last_execution_date'):
            require(df[col].eq(df.episode_id.map(cal[col])).all(),'calendar '+col)
        require(np.isfinite(df[['terminal_return','mdd','mean_stock_weight']]).all().all(),'nonfinite')
    roles=pd.DataFrame(plan['roles']); rows=[]; matches=[]; counts=[]
    for axis,key,subset in parts:
        label=dict(axis=axis,subgroup=key); counts.append(dict(**label,n_episodes=len(subset),n_dates=cal.loc[list(subset),'start_date'].nunique()))
        x=rl[rl.episode_id.isin(subset)]; y=bm[bm.episode_id.isin(subset)]
        xs={p:{**stats(g),**behavior(g)} for p,g in x.groupby('policy')}; ys={(f,int(d)):stats(g) for (f,d),g in y.groupby(['family','day'])}
        for p,v in xs.items(): rows.append(dict(**label,policy=p,**v,delta_ceq_b0=v['ceq']-xs['B0']['ceq'],delta_ceq_b1=v['ceq']-xs['B1']['ceq']))
        for m in plan['exposure']['matches']:
            a=xs[m['policy']]; b=ys[m['family'],m['day']]; gap=a['mean_exposure']-b['mean_exposure']; matches.append(dict(**label,role=m['role'],policy=m['policy'],family=m['family'],day=m['day'],delta_ceq=a['ceq']-b['ceq'],delta_return=a['mean_return']-b['mean_return'],delta_mdd=a['mean_mdd']-b['mean_mdd'],exposure_gap=gap,abs_exposure_gap=abs(gap),within_1pp=abs(gap)<=plan['protocol']['exposure_tolerance']))
    p=pd.DataFrame(rows); r=roles.merge(p,on='policy',validate='many_to_many'); keys=['axis','subgroup','role','group','checkpoint']; require(r.groupby(keys).seed.nunique().eq(5).all(),'seed grid')
    cols = [
            c for c in p.select_dtypes(include='number')
            if c not in ('n', 'alpha', 'risk_aversion')
        ]

    grouped = r[keys + cols].groupby(keys)
    g_mean = grouped.mean().add_suffix('_mean')
    g_std = grouped.std().add_suffix('_std')
    g_count = grouped.count().add_suffix('_count')

    g = pd.concat(
        [g_mean, g_std, g_count],
        axis=1
    )

    g = g[
        [
            f'{col}_{stat}'
            for col in cols
            for stat in ('mean', 'std', 'count')
        ]
    ].reset_index()
    m=pd.DataFrame(matches).merge(roles,on=['role','policy'],validate='many_to_one'); eg=m.groupby(keys+['family'])[['delta_ceq','delta_return','delta_mdd','exposure_gap','abs_exposure_gap','within_1pp']].mean().reset_index()
    return dict(subgroup_counts=pd.DataFrame(counts),policy_summary=p,role_summary=r,group_summary=g,exposure_matches=m,exposure_summary=eg)
