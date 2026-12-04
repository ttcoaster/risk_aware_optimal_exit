import argparse
import csv
import json
from pathlib import Path
from src.reporting.inventory import inspect, METRICS, require, digest

def main():
    p=argparse.ArgumentParser(); p.add_argument('--audit-run',default='audit87'); p.add_argument('--run-id',required=True); a=p.parse_args()
    require(all(v.isascii() and v.isalnum() for v in vars(a).values()),'invalid ID')
    root=Path.cwd().resolve(); out=root/'artifacts/final_report'/a.run_id; tmp=out.with_name(out.name+'.partial')
    require(not out.exists() and not tmp.exists(),'output exists')
    result=inspect(root,a.audit_run)
    tmp.mkdir(parents=True,exist_ok=False)
    def save(name, data):
        with (tmp/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    for key,name in [('files','artifact_inventory.csv'),('jobs','training_jobs.csv'),('checkpoints','checkpoint_inventory.csv'),('figures','figure_registry.csv')]: save(name,result[key])
    save('metric_dictionary.csv',[dict(zip(('field','meaning','unit','note'),x)) for x in METRICS])
    j=result['jobs']; c=result['checkpoints']; manifest=dict(status='PASS',audit_run=a.audit_run,audit_sha256=result['audit_sha256'],jobs=len(j),checkpoints=len(c),monitor_available=sum(x['monitor_available'] for x in j),progress_available=sum(x['progress_available'] for x in j),tensorboard_files=sum(x['tensorboard_files'] for x in j),model_files=sum(x['model_available'] for x in c),checkpoint_metadata=sum(x['metadata_available'] for x in c),validation_sources=result['validation_sources'],warnings=result['warnings'],training_performed=False,new_test_evaluation=False,scope='File inventory and CSV headers; not full log content validation',output_hashes={p.name:digest(p) for p in tmp.iterdir()})
    (tmp/'report_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8'); tmp.rename(out); print(json.dumps(manifest,indent=2)); print('PASS',out)
if __name__=='__main__': main()
