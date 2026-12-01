"""Metadata and byte integrity only: no policy inference or return calculation."""
import csv, json, re
from pathlib import Path
from collections import defaultdict
from datetime import date
from dataclasses import asdict
from .configuration import require, digest, canonical_hash, read_yaml, snapshot_inputs, runtime, SYMBOLS
from src.policies.benchmarks import BenchmarkConfig

SEEDS={42,7,17,29,53}
CONFIG='configs/experiments/oos_evaluation.yaml'
EXPECTED_FREEZE='d5f2d9e63bbc7c203efd4208c76f8492d1a254d1c3e8bcd8b693f183b17798c5'

def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def safe(root,k):
    p=(root/k).resolve(); require(p.is_relative_to(root.resolve()),'unsafe path '+k); return p

def check_hash(root,k,h):
    require(digest(safe(root,k))==h,'hash mismatch '+k)

def verify_freeze(f):
    require(f['status']=='FROZEN' and f['split']=='validation' and f['test_evaluated'] is False,'freeze status')
    require(canonical_hash({k:v for k,v in f.items() if k!='freeze_hash'})==f['freeze_hash']==EXPECTED_FREEZE,'freeze hash')
    models={m['policy']:m for m in f['models']}; require(len(models)==len(f['models'])==140,'model count')
    roles=f['roles']; grid=defaultdict(list)
    for r in roles:
        m=models[r['policy']]; require(r['policy']==f"{r['group']}_seed{r['seed']}_{r['checkpoint']}" and r['seed']==m['seed'] and r['checkpoint']==m['checkpoint'],'role mapping'); grid[r['role'],r['group']].append(r)
    groups={r['group'] for r in roles}; require(len(groups)==17 and len(roles)==170 and set(grid)=={(r,g) for r in ('fixed','selected') for g in groups},'role grid')
    for (role,g),rs in grid.items():
        steps={r['checkpoint'] for r in rs}; require(len(rs)==5 and {r['seed'] for r in rs}==SEEDS and len(steps)==1 and steps<=({102400} if role=='fixed' else {20480,51200,102400}),'checkpoint grid')
    require(set(models)=={r['policy'] for r in roles},'unused model')
    e=f['exposure']; matches=e['matches']; require(e['schedule_version']==1 and e['random_seed']==42,'schedule version')
    require(len(matches)==510 and {(m['role'],m['policy'],m['family']) for m in matches}=={(r['role'],r['policy'],a) for r in roles for a in ('EM1','EM2','EM3')},'exposure grid')
    require(all(type(m['day']) is int and 1<=m['day']<=61 and type(m['within_1pp']) is bool for m in matches),'schedule values')
    require(f['baseline_benchmarks']==[f'B{i}' for i in range(8)] and len(f['benchmarks'])==4 and {b['family'] for b in f['benchmarks']}=={'SL','TP','TPSL','TR'},'benchmark grid')
    return models,groups

def calendar(path):
    with path.open(encoding='utf-8-sig',newline='') as fp: rows=list(csv.DictReader(fp))
    test=[r for r in rows if r['split']=='test']; dates=defaultdict(list)
    for r in test:
        a,b,c=map(date.fromisoformat,(r['start_date'],r['last_decision_date'],r['last_execution_date'])); require(date(2023,1,1)<=a<=b<c<=date(2026,12,31) and int(r['decision_steps'])==60,'test boundary'); dates[r['start_date']].append(r)
    require(len(test)==360 and len({r['episode_id'] for r in test})==360 and len(dates)==45 and all(len(rs)==8 and {r['symbol'] for r in rs}==SYMBOLS for rs in dates.values()),'synchronized test grid')
    for r in rows:
        if r['split']!='test': require(r['last_execution_date']<'2023-01-01','split overlap')
    result=[]
    for i,d in enumerate(sorted(dates)):
        for r in sorted(dates[d],key=lambda r:r['symbol']): result.append(dict(**r,start_index=i,offset=i%3))
    for s in SYMBOLS:
        rs=[r for r in result if r['symbol']==s]; require(all(a['last_execution_date']<=b['start_date'] for a,b in zip(rs,rs[3:])),'offset overlap')
    return result

def benchmarks(f):
    defaults=asdict(BenchmarkConfig()); rows=[dict(id=b,strategy=b,**defaults) for b in f['baseline_benchmarks']]; aliases={}
    for b in f['benchmarks']:
        c={k:b[k] for k in defaults}; BenchmarkConfig(**c); match=next((r['id'] for r in rows if r['strategy']==b['strategy'] and all(r[k]==v for k,v in c.items())),None)
        if match is None: match=b['candidate']; rows.append(dict(id=match,strategy=b['strategy'],**c))
        aliases[b['candidate']]=match
    require(len(rows)==9,'benchmark unique count'); return rows,aliases

def contrasts(groups):
    pairs=[(a+'_R2',a+'_R1') for a in ('PPO','A2C','DQN')]+[(v,'PPO_R1') for v in ('R2L010_PPO_R2','R2L025_PPO_R2')]+[(v,'PPO_R2') for v in ('R2L010_PPO_R2','R2L025_PPO_R2')]+[('R2L025_PPO_R2','R2L010_PPO_R2')]
    pairs += [(f'A0_{a}_{r}',f'{a}_{r}') for a in ('PPO','DQN') for r in ('R1','R2')]+[('A2_DQN_R1','DQN_R1')]+[(f'{a}_{r}',f'S0_{a}_{r}') for a in ('PPO','DQN') for r in ('R1','R2')]
    require(all(a in groups and b in groups for a,b in pairs),'contrast groups')
    return [dict(role='fixed',left=a,right=b) for a,b in pairs]+[dict(role='fixed',left=g,right=b) for g in sorted(groups) for b in ('B0','B1','EM1')]

def prepare(root,freeze_run,out):
    root=Path(root).resolve(); base=root/'artifacts/ablation_freeze'/freeze_run; f=read(base/'freeze.json'); models,groups=verify_freeze(f); run=read(base/'run.json')
    require(run['status']=='PASS' and run['test_evaluated'] is False and run['freeze_sha256']==digest(base/'freeze.json') and run['checkpoints_verified']==255,'freeze run')
    hashes=dict(f['source_hashes']); hashes.update({(base/k).relative_to(root).as_posix():v for k,v in f['output_hashes'].items()}); hashes.update({(base/k).relative_to(root).as_posix():digest(base/k) for k in ('freeze.json','run.json')})
    for k,h in hashes.items(): check_hash(root,k,h)
    pp=[k for k in f['source_hashes'] if k.startswith('artifacts/ablation_plans/') and k.endswith('/plan.json')]; require(len(pp)==1,'ablation plan link'); p=read(root/pp[0]); require(p['plan_hash']==f['plan_hash'] and canonical_hash({k:v for k,v in p.items() if k not in ('status','plan_hash','runtime')})==p['plan_hash'] and p['baseline_config']['environment']==f['environment'] and p['protocol']==f['protocol'],'ablation linkage')
    inputs=snapshot_inputs(root,f['environment']); require(inputs==p['inputs'],'data changed'); hashes.update(inputs['sha256'])
    for m in models.values():
        check_hash(root,m['path'],m['model_sha256']); cp=read(safe(root,m['path']).parent/'checkpoint.json'); require(cp['parameter_sha256']==m['parameter_sha256'] and cp['model_sha256']==m['model_sha256'] and cp['step']==m['checkpoint'],'checkpoint metadata')
    cal=calendar(root/f['environment']['manifest']); bs,aliases=benchmarks(f); cfg=read_yaml(root/CONFIG)
    require(cfg['schema_version']==1 and cfg['primary_role']=='fixed' and cfg['secondary_role']=='selected' and cfg['primary_metric']=='ceq' and cfg['risk_aversion']==3 and cfg['cvar_alpha']==.05 and cfg['bootstrap']['primary_block_length']==6 and cfg['bootstrap']['block_lengths']==[3,6,9] and cfg['bootstrap']['repetitions']==5000 and cfg['cost_multipliers']==[.5,1.,2.],'protocol settings')
    hashes[CONFIG]=digest(root/CONFIG)
    for folder in ('src/envs','src/data','src/evaluation','src/policies','src/experiments'):
        for file in sorted((root/folder).rglob('*.py')): hashes[file.relative_to(root).as_posix()]=digest(file)
    tmp=out.with_name(out.name+'.partial'); require(not out.exists(),'output exists'); tmp.mkdir(parents=True,exist_ok=False)
    def table(name,rows):
        with (tmp/name).open('w',encoding='utf-8',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    table('model_inventory.csv',[dict(**{k:v for k,v in m.items() if k!='settings'},**m['settings']) for m in f['models']]); table('benchmark_inventory.csv',bs); table('test_calendar.csv',cal); cs=contrasts(groups); table('primary_contrasts.csv',cs)
    payload=dict(schema_version=1,status='OOS_PLAN_READY',split='test',test_evaluated=False,freeze_run=freeze_run,freeze_hash=f['freeze_hash'],ablation_plan_hash=f['plan_hash'],environment=f['environment'],evaluation_seed=p['baseline_config']['experiment']['evaluation_seed'],deterministic=True,models=f['models'],roles=f['roles'],benchmarks=bs,benchmark_aliases=aliases,exposure=f['exposure'],protocol=cfg,primary_contrasts=cs,test_episodes=cal,source_hashes=hashes,output_hashes={x.name:digest(x) for x in tmp.iterdir()})
    for k,h in hashes.items(): check_hash(root,k,h)
    write(tmp/'plan.json',dict(payload,plan_hash=canonical_hash(payload))); result=dict(status='PASS',test_evaluated=False,models_verified=140,roles=170,test_episodes=360,start_dates=45,benchmarks=9,exposure_matches=510,primary_contrasts=len(cs),plan_hash=canonical_hash(payload)); write(tmp/'integrity.json',dict(result,runtime=runtime(root))); tmp.rename(out); return result

def verify_oos_plan(root,folder):
    p=read(folder/'plan.json'); require(p['status']=='OOS_PLAN_READY' and p['test_evaluated'] is False and p['split']=='test' and canonical_hash({k:v for k,v in p.items() if k!='plan_hash'})==p['plan_hash'],'OOS plan hash')
    for k,h in p['source_hashes'].items(): check_hash(root,k,h)
    for k,h in p['output_hashes'].items(): check_hash(folder,k,h)
    return p
