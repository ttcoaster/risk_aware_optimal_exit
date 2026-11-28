import unittest
import pandas as pd
from src.experiments.model_selection import select
class TestSelection(unittest.TestCase):
    def grid(self):
        return pd.DataFrame([dict(algorithm=a,reward=r,training_seed=s,checkpoint=t,ceq=1 if t==51200 else 0) for a in ('PPO','A2C','DQN') for r in ('R1','R2') for s in (42,7,17,29,53) for t in (20480,51200,102400)])
    def test_best(self): self.assertTrue(select(self.grid()).checkpoint.eq(51200).all())
    def test_tie(self):
        d=self.grid(); d.ceq=0; self.assertTrue(select(d).checkpoint.eq(20480).all())
    def test_missing(self):
        with self.assertRaises(ValueError): select(self.grid().iloc[:-1])
    def test_duplicate(self):
        d=self.grid(); d.iloc[-1]=d.iloc[0]
        with self.assertRaises(ValueError): select(d)
