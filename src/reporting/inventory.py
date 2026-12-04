"""Read-only inventory of the final experiment assets; standard library only."""
import csv
import hashlib
import json
import re
from pathlib import Path

PLAN = '3d693ce0a8c7b6bdd5fd35f544031cdec522a0f883d9a72b6c8b1ab51a96a12b'

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def safe(root, name):
    p = (root / name).resolve()
    require(p.is_relative_to(root.resolve()), 'path outside project')
    return p

def schema(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        if path.name.endswith('.monitor.csv'):
            require(f.readline().startswith('#'), 'monitor metadata missing')
        r = csv.reader(f)
        return next(r, [])

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def verify(root, hashes):
    for name, expected in hashes.items():
        p = safe(root, name)
        require(p.is_file() and digest(p)==expected, f'hash mismatch: {name}')

def inspect(root, audit_id):
    ap = root/'artifacts/oos_audit'/audit_id/'run.json'
    a = read(ap)
    require(a['status']=='PASS' and a['plan_hash']==PLAN and a['test_evaluated'] is True and a['models_byte_verified']==140, 'unexpected final audit')
    verify(root, a['source_hashes']); verify(root, a['audit_source_hashes'])
    plan = read(root/'artifacts/oos_plans'/a['run_ids']['plan_id']/'plan.json')
    require(plan['plan_hash']==PLAN, 'plan mismatch')
    fp = root/'artifacts/ablation_freeze'/plan['freeze_run']/'freeze.json'
    # Locate exact freeze file via pinned plan sources, not a guessed directory.
    candidates = [k for k in plan['source_hashes'] if k.endswith('/freeze.json') and plan['freeze_run'] in Path(k).parts]
    require(len(candidates)==1, 'freeze source ambiguous')
    fp = safe(root,candidates[0]); verify(root,{candidates[0]:plan['source_hashes'][candidates[0]]})
    freeze = read(fp)
    require(freeze['split']=='validation' and freeze['test_evaluated'] is False, 'freeze split')
    verify(fp.parent, freeze['output_hashes'])
    policies = rows(fp.parent/'policy_summary.csv')
    require(len(policies)==255 and len({x['policy'] for x in policies})==255,'checkpoint inventory count')
    jobs = {}; checkpoints=[]; files=[]; warnings=[]; validation=[]
    def record(p, kind, job='', required=()):
        exists=p.is_file(); cols=[]; error=''
        if exists and p.suffix=='.csv':
            try: cols=schema(p)
            except (ValueError, UnicodeError, csv.Error) as e: error=str(e)
        missing=sorted(set(required)-set(cols)) if exists else list(required)
        status='available' if exists and not missing and not error else 'unavailable'
        files.append(dict(path=p.relative_to(root).as_posix(),kind=kind,job=job,status=status,bytes=p.stat().st_size if exists else 0,columns='|'.join(cols),missing_columns='|'.join(missing),error=error))
        return status=='available',cols
    for m in freeze['models']:
        p=safe(root,m['path']); job=p.parents[2]; jid=job.name
        if jid in jobs: require(jobs[jid]['folder']==job,'ambiguous job')
        jobs[jid]=dict(folder=job,algorithm=m['algorithm'],seed=m['seed'],settings=m['settings'])
    require(len(jobs)==85,'job count')
    job_rows=[]
    for jid,j in sorted(jobs.items()):
        folder=j['folder']; monitor,_=record(folder/'train.monitor.csv','monitor',jid,('r','l','t'))
        progress,cols=record(folder/'progress.csv','progress',jid,('time/total_timesteps',))
        for name in ('start.json','summary.json','checkpoints.json'): record(folder/name,'training_metadata',jid)
        events=list(folder.rglob('events.out.tfevents.*'))
        for p in events: record(p,'tensorboard',jid)
        job_rows.append(dict(job=jid,group=jid.rsplit('_seed',1)[0],algorithm=j['algorithm'],seed=j['seed'],**j['settings'],folder=folder.relative_to(root).as_posix(),monitor_available=monitor,progress_available=progress,progress_columns='|'.join(cols),tensorboard_files=len(events)))
    for x in policies:
        jid,step=x['policy'].rsplit('_',1); require(jid in jobs and int(step)==int(x['checkpoint']),'checkpoint identity')
        p=jobs[jid]['folder']/'checkpoints'/f'step_{int(step):08d}'
        meta,_=record(p/'checkpoint.json','checkpoint_metadata',jid); model,_=record(p/'model.zip','model',jid)
        checkpoints.append(dict(policy=x['policy'],job=jid,group=x['group'],seed=x['seed'],checkpoint=step,metadata_available=meta,model_available=model,path=(p/'model.zip').relative_to(root).as_posix()))
    for name,h in freeze['source_hashes'].items():
        if re.match(r'artifacts/(evaluation|reward_evaluation|action_evaluation|state_evaluation)/[^/]+/episodes.csv$',name):
            p=safe(root,name); verify(root,{name:h}); record(p,'validation_episodes',required=('policy','episode_id','split','reward_sum','terminal_return','steps','exit_100_step'))
            for fn in ('learning_curves.csv','seed_summary.csv','summary.csv'):
                record(p.parent/fn,'validation_summary',required=('policy','checkpoint') if fn=='learning_curves.csv' else ())
            validation.append(name)
    require(len(validation)==4,'validation sources count')
    for name in a['source_hashes']:
        if name.endswith('.csv'): record(safe(root,name),'audited_oos')
    for name in ('policy_summary.csv','group_checkpoints.csv','roles.csv'): record(fp.parent/name,'frozen_validation_summary')
    for x in files:
        if x['status']!='available': warnings.append(x['path']+' unavailable')
    figures=[]
    def fig(id, title, paths, status, note):
        figures.append(dict(figure=id,title=title,inputs='|'.join(paths),status=status,note=note))
    for kind,title in [('monitor','Training episode reward and length'),('progress','SB3 logged diagnostics')]:
        f=[x for x in files if x['kind']==kind and x['status']=='available']; fig('9-2-'+kind,title,[x['path'] for x in f], 'schema_ready' if len(f)==85 else 'partial' if f else 'unavailable','Check finite values, coverage and timestep alignment in 9-2; no invented curves.')
    fig('9-2-checkpoints','Validation checkpoint curves',validation,'schema_ready' if all(x['status']=='available' for x in files if x['kind']=='validation_episodes') else 'partial','Deduplicate reused baseline policies; validation only.')
    for id,title,folder in [('9-3','Policy behavior','oos_evaluation'),('9-4','Ablation and subgroups','oos_subgroups'),('9-5','Financial performance','oos_statistics')]:
        fig(id,title,[x['path'] for x in files if x['kind']=='audited_oos' and '/'+folder+'/' in x['path']],'audit_verified','Detailed metric checks in next stage.')
    return dict(files=files,jobs=job_rows,checkpoints=checkpoints,figures=figures,warnings=warnings,audit_sha256=digest(ap),validation_sources=validation)

METRICS = [
 ('r','Monitor episode reward','reward units','sum of training rewards; rounded by Monitor'),('l','Monitor episode length','transitions','completed episodes only'),('t','Monitor elapsed time','seconds','wall time, not training steps'),('time/total_timesteps','SB3 training clock','transitions','logged timestep, not episode count'),('reward_sum','Evaluation episode reward','reward units','compare within identical reward definition'),('terminal_return','Terminal return','fraction','terminal value / initial value - 1'),('ceq','Certainty equivalent','fraction','mean return - 1.5 population variance'),('mdd','Maximum drawdown','fraction','positive loss magnitude'),('mean_stock_weight','Mean exposure','fraction','start-of-step weights over horizon with cash padding'),('exit_100_step','Full exit step','step','missing if no full exit'),('mean_noop_rate','Mean no-op rate','fraction','episode-level aggregation; distinguish pooled rate'),('risk_penalty','Risk penalty','reward units','lambda times positive drawdown increase; cumulative in episode table'),('cost_fraction','Trading cost fraction','fraction','total cost relative to initial value')]
