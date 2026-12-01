import unittest
from src.evaluation.benchmark_sensitivity import candidates,select
from src.policies.benchmarks import BenchmarkPolicy
class TestSensitivity(unittest.TestCase):
    def test_grid(self):
        c=candidates(); self.assertEqual(len(c),18); self.assertEqual(len({x[0] for x in c}),18); self.assertEqual(sum(x[1]=='TPSL' for x in c),9)
    def test_defaults(self):
        c={x[0]:x[3] for x in candidates()}; self.assertEqual(c['SL05'].stop_loss,.05); self.assertEqual(c['TP10'].take_profit,.1); self.assertEqual(c['TR05'].trailing_stop,.05)
    def test_selection(self):
        r=[dict(family='SL',candidate='B',ceq=.1),dict(family='SL',candidate='A',ceq=.1),dict(family='TP',candidate='C',ceq=-.1)]; self.assertEqual([x['candidate'] for x in select(r)],['A','C'])
    def test_causal(self):
        p=BenchmarkPolicy('B2',dict((x[0],x[3]) for x in candidates())['SL03']); p.reset(100); self.assertEqual(p.act(close=100,step=0,horizon=60),0); self.assertEqual(p.act(close=97,step=1,horizon=60),4)
