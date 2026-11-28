import argparse,json
from pathlib import Path
from src.experiments.baseline_integrity import audit

def main():
    p=argparse.ArgumentParser()
    for k in ('freeze-run','diagnostic-run','run-id'): p.add_argument('--'+k,required=True)
    a=p.parse_args()
    if not all(x.isascii() and x.isalnum() for x in vars(a).values()): p.error('ASCII alphanumeric IDs required')
    root=Path(__file__).resolve().parents[1]; out=root/'artifacts/baseline_integrity'/a.run_id
    if out.exists(): raise FileExistsError(out)
    result=audit(root,a.freeze_run,a.diagnostic_run)
    out.mkdir(parents=True,exist_ok=False); (out/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
