import argparse,re
from pathlib import Path
from src.experiments.oos_protocol import prepare

def main():
    p=argparse.ArgumentParser(); p.add_argument('--freeze-run',default='ablationfreeze77'); p.add_argument('--run-id',required=True); a=p.parse_args()
    if not all(re.fullmatch('[A-Za-z0-9_-]+',x) for x in (a.freeze_run,a.run_id)): p.error('invalid run ID')
    root=Path.cwd(); print(prepare(root,a.freeze_run,root/'artifacts/oos_plans'/a.run_id))
if __name__=='__main__': main()
