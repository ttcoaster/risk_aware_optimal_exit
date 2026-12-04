import unittest
from src.experiments.reward_ablation import reward_jobs
from src.experiments.ablation_design import build_jobs,EXPECTED
from src.experiments.configuration import load_plan
from pathlib import Path
from copy import deepcopy
class TestRewardAblation(unittest.TestCase):
    def setUp(self):
        self.plan={'jobs':build_jobs(load_plan(Path(__file__).resolve().parents[1],'full_training'),EXPECTED)}
    def test_grid(self): self.assertEqual(len(reward_jobs(self.plan)),10)
    def test_missing(self):
        self.plan['jobs'].pop(0)
        with self.assertRaises(ValueError): reward_jobs(self.plan)
    def test_lambda(self):
        self.plan['jobs'][0]['settings']['drawdown_lambda']=.5
        with self.assertRaises(ValueError): reward_jobs(self.plan)
    def test_state(self):
        self.plan['jobs'][0]['settings']['state']='S0'
        with self.assertRaises(ValueError): reward_jobs(self.plan)
