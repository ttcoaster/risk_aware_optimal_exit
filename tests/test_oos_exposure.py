import unittest
import pandas as pd
from src.oos.exposure import inventory,actual_day,compare
class TestExposure(unittest.TestCase):
    def setUp(self):
        self.p=dict(roles=[dict(role='fixed',policy='p',group='g',seed=42,checkpoint=102400)],evaluation_seed=42,protocol=dict(exposure_tolerance=.01),exposure=dict(schedule_version=1,random_seed=42,matches=[dict(role='fixed',policy='p',family=f,day=2,within_1pp=True) for f in ('EM1','EM2','EM3')]))
    def test_inventory(self): self.assertEqual(len(inventory(self.p)),3)
    def test_duplicate(self):
        self.p['exposure']['matches'].append(self.p['exposure']['matches'][0]); self.assertRaises(ValueError,inventory,self.p)
    def test_schedule(self):
        self.assertEqual(actual_day('EM3',61,'x',42),61); self.assertEqual(actual_day('EM3',20,'x',42),actual_day('EM3',20,'x',42)); self.assertTrue(15<=actual_day('EM3',20,'x',42)<=25)
    def test_compare(self):
        r=pd.DataFrame([dict(policy='p',episode_id='x',terminal_return=.1,mdd=.02,mean_stock_weight=.5)])
        b=pd.DataFrame([dict(family=f,day=2,episode_id='x',terminal_return=.02,mdd=.01,mean_stock_weight=.2) for f in ('EM1','EM2','EM3')]); m,p,g,s=compare(self.p,r,b,{'x'}); self.assertEqual(len(p),3); self.assertTrue(m.validation_within_1pp.all()); self.assertFalse(m.within_1pp.any()); self.assertAlmostEqual(m.delta_ceq.iloc[0],.08)
    def test_missing(self):
        self.p['exposure']['matches'].pop(); self.assertRaises(ValueError,inventory,self.p)
