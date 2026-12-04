import unittest
import pandas as pd
from src.reporting.learning import monitor,progress,aggregate,validation
class TestLearning(unittest.TestCase):
    def test_monitor(self):
        d=monitor(pd.DataFrame({'r':[1]*2560,'l':[40]*2560,'t':range(2560)})); self.assertEqual(d.episodes.sum(),2560)
    def test_bad_length(self):
        with self.assertRaises(ValueError): monitor(pd.DataFrame({'r':[0],'l':[61],'t':[1]}))
    def test_progress(self):
        d=progress(pd.DataFrame({'time/total_timesteps':[1,102400],'rollout/exploration_rate':[1,.05],'train/loss':[None,0.1]}),'DQN'); self.assertEqual(d.observations.sum(),3)
    def test_grid(self):
        with self.assertRaises(ValueError): validation(pd.DataFrame())
    def test_aggregate(self):
        d=aggregate(pd.DataFrame({'g':['a','a'],'v':[1,3]}),['g'],['v']); self.assertEqual(d.v_mean.iloc[0],2)
