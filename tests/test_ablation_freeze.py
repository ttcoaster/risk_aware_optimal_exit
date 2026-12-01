import unittest
import pandas as pd
from src.experiments.ablation_freeze import aggregate
class TestFreeze(unittest.TestCase):
    def fixture(self):
        rows=[dict(policy=f'PPO_R1_seed{s}_{k}',episode_id=e,terminal_return=.01 if k==20480 else 0.,mdd=.02,mean_stock_weight=.1) for s in (42,7,17,29,53) for k in (20480,51200,102400) for e in ('a','b')]
        d=pd.DataFrame(rows); return d,set(d.policy),{'a','b'}
    def test_selection(self):
        d,n,i=self.fixture(); s,a,r=aggregate([d,d],n,i); self.assertEqual(len(s),15); self.assertEqual(len(r),10); self.assertEqual(set(r[r.role=='selected'].checkpoint),{20480})
    def test_mismatch(self):
        d,n,i=self.fixture(); x=d.copy(); x.loc[0,'mdd']=.5
        with self.assertRaises(ValueError): aggregate([d,x],n,i)
    def test_missing(self):
        d,n,i=self.fixture()
        with self.assertRaises(ValueError): aggregate([d.iloc[1:]],n,i)
    def test_tie(self):
        d,n,i=self.fixture(); d['terminal_return']=0.; _,_,r=aggregate([d],n,i); self.assertEqual(set(r[r.role=='selected'].checkpoint),{20480})
