import unittest
import pandas as pd
import numpy as np
from src.oos.subgroups import behavior,partitions
class TestSubgroups(unittest.TestCase):
    def sample(self):
        return pd.DataFrame(dict(first_sale_step=[1.,np.nan,3.],exit_100_step=[1.,np.nan,np.nan],steps=[1,60,60],remaining_fraction=[0,1,.5],sell_requests=[1,0,3],fills=[1,0,1],cancelled_orders=[0,0,1],noop_rate=[0,np.nan,2/3],reward_sum=[0,0,0],risk_penalty=[0,0,0],cost_fraction=[0,0,0]))
    def test_conditional(self):
        x=behavior(self.sample()); self.assertEqual(x['first_sale_step'],2); self.assertEqual(x['exit_step'],1); self.assertAlmostEqual(x['immediate_exit_rate'],1/3)
    def test_no_requests(self):
        self.assertTrue(np.isnan(behavior(self.sample().iloc[[1]])['pooled_noop_rate']))
    def test_noop(self):
        x=behavior(self.sample()); self.assertAlmostEqual(x['pooled_noop_rate'],.5); self.assertAlmostEqual(x['mean_noop_rate'],1/3)
    def test_bad_exit(self):
        x=self.sample(); x.loc[0,'remaining_fraction']=.5
        with self.assertRaises(ValueError): behavior(x)
    def test_partition(self):
        plan={'test_episodes':[dict(episode_id=str(i),symbol='000001',start_date='2023-01-01',offset=i) for i in range(3)]}; rl=pd.DataFrame(dict(policy=['B0']*3,episode_id=['0','1','2'],terminal_return=[1,-1,0])); _,parts=partitions(plan,rl); self.assertEqual({k for a,k,s in parts if a=='market_outcome'},{'up','down','flat'})
