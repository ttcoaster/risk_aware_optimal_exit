import unittest
from copy import deepcopy
from src.experiments.ablation_design import build_jobs, EXPECTED, SEEDS

class TestAblationDesign(unittest.TestCase):
    def setUp(self):
        self.plan=dict(profile='full_training',config=dict(experiment=dict(seeds=list(SEEDS),total_timesteps=102400,checkpoints=[20480,51200,102400]),algorithms={a:dict(learning_rate=.0003) for a in ('PPO','A2C','DQN')}),jobs=[dict(job_id=f'{a}_{r}_seed{s}',algorithm=a,reward=r,seed=s,total_timesteps=102400,checkpoints=[20480,51200,102400]) for a in ('PPO','A2C','DQN') for r in ('R1','R2') for s in SEEDS])
    def test_grid(self):
        jobs=build_jobs(self.plan,EXPECTED)
        self.assertEqual([sum(j['family']==f for j in jobs) for f in ('reward','action','state')],[10,25,20])
        self.assertEqual(sum(j['total_timesteps'] for j in jobs),5632000)
    def test_one_factor(self):
        for j in build_jobs(self.plan,EXPECTED):
            b=dict(state='S1',action='A1',reward=j['baseline_reward'],drawdown_lambda=.5 if j['baseline_reward']=='R2' else 0.)
            self.assertEqual(sum(v!=j['settings'][k] for k,v in b.items()),1)
    def test_no_mutation(self):
        before=deepcopy(self.plan); jobs=build_jobs(self.plan,EXPECTED); jobs[0]['checkpoints'].append(999); jobs[0]['algorithm_kwargs']['learning_rate']=1
        self.assertEqual(self.plan,before)
    def test_bad_design(self):
        d=deepcopy(EXPECTED); d['reward']['lambdas']=[.5]
        with self.assertRaises(ValueError): build_jobs(self.plan,d)
    def test_missing_baseline(self):
        self.plan['jobs'].pop()
        with self.assertRaises(ValueError): build_jobs(self.plan,EXPECTED)
