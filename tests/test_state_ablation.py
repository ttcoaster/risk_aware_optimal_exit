import unittest
import numpy as np
from src.envs.state_ablation import mask_market
from src.experiments.state_ablation import state_jobs
from src.experiments.ablation_design import build_jobs, EXPECTED, SEEDS

class TestStateAblation(unittest.TestCase):
    def test_mask(self):
        x=np.array([1,-2,3,4,5,.2,.3,.4,.5],dtype=np.float32); original=x.copy()
        y=mask_market(x)
        np.testing.assert_array_equal(y[:5],np.zeros(5)); np.testing.assert_array_equal(y[5:],x[5:]); np.testing.assert_array_equal(x,original); self.assertEqual(y.dtype,x.dtype)
    def test_invalid(self):
        for x in (np.zeros(8),np.zeros((1,9)),np.full(9,np.nan)):
            with self.assertRaises(ValueError): mask_market(x)
    def test_grid(self):
        jobs=[dict(algorithm=a,reward=r,seed=s,job_id=f'{a}_{r}_seed{s}',total_timesteps=102400,checkpoints=[20480,51200,102400]) for a in ('PPO','A2C','DQN') for r in ('R1','R2') for s in SEEDS]
        plan=dict(profile='full_training',jobs=jobs,config=dict(experiment=dict(seeds=list(SEEDS),total_timesteps=102400,checkpoints=[20480,51200,102400]),algorithms={a:{} for a in ('PPO','A2C','DQN')}))
        grid=build_jobs(plan,EXPECTED); self.assertEqual(len(state_jobs({'jobs':grid})),20)
        with self.assertRaises(ValueError): state_jobs({'jobs':grid[:-1]})
