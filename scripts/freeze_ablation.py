import argparse
from pathlib import Path
from src.experiments.ablation_freeze import freeze
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--plan-id',default='ablation71'); p.add_argument('--sensitivity-run',default='sensitivity76'); p.add_argument('--run-id',required=True); a=p.parse_args()
    if not all(v.isascii() and v.isalnum() for v in vars(a).values()): p.error('invalid ID')
    root=Path(__file__).resolve().parents[1]; print(freeze(root,a.plan_id,a.sensitivity_run,root/'artifacts/ablation_freeze'/a.run_id))
