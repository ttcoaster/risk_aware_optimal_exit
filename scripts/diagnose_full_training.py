import argparse,json,hashlib
from pathlib import Path
import pandas as pd
from src.experiments.policy_diagnostics import diagnose,check

def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--freeze-run',required=True); p.add_argument('--run-id',required=True); a=p.parse_args(); check(all(x.isascii() and x.isalnum() for x in vars(a).values()),'run id')
    root=Path(__file__).resolve().parents[1]; fp=root/'artifacts/model_selection'/a.freeze_run/'freeze.json'; f=json.loads(fp.read_text()); check(f['status']=='PASS' and f['test_evaluated'] is False,'freeze status'); val=root/'artifacts/evaluation'/f['validation_run']; sources={fp:digest(fp)}
    for k,v in f['validation_hashes'].items(): sources[val/k]=v
    for k,v in f['data']['sha256'].items(): sources[root/k]=v
    for m in f['models']: sources[root/m['path']]=m['model_sha256']
    def verify(): check(all(digest(k)==v for k,v in sources.items()),'source hash mismatch')
    verify(); manifest=pd.read_csv(root/'data/processed/episodes/episode_manifest.csv'); ids=set(manifest.loc[manifest.split=='validation','episode_id']); e=pd.read_csv(val/'episodes.csv',dtype={'symbol':str}); s=pd.read_csv(val/'steps.csv',dtype={'symbol':str}); tables=diagnose(e,s,ids)
    roles=pd.DataFrame([dict(policy=f"{m['job_id']}_{m['step']}",role=r) for m in f['models'] for r in m['roles']]); tables['frozen_policy']=roles.merge(tables['policy'],on='policy',validate='many_to_one'); check(len(tables['frozen_policy'])==60,'role grid'); verify()
    out=root/'artifacts/policy_diagnostics'/a.run_id; out.mkdir(parents=True,exist_ok=False)
    for k,t in tables.items(): t.to_csv(out/(k+'.csv'),index=False)
    result=dict(status='PASS',policies=e.policy.nunique(),episodes=len(e),steps=len(s),tables=len(tables),test_evaluated=False,freeze_sha256=sources[fp],output_hashes={k+'.csv':digest(out/(k+'.csv')) for k in tables}); (out/'audit.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result))
if __name__=='__main__': main()
