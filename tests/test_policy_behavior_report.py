import unittest
import pandas as pd
from src.reporting.behavior import classify,summarize
class TestBehaviorReport(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame(dict(policy=['p']*4,episode_id=['e']*4,step=[1,2,3,4],shares=[100,100,99,99],shares_sold=[0,0,1,0],requested_action=[0,1,1,1],action=[0,1,2,1],execution_allowed=[True,False,True,True]))
    def test_outcomes(self):
        t=classify(self.fixture()); self.assertEqual(t.outcome.tolist(),['hold','blocked','fill','allowed_no_fill']); self.assertEqual(t.remapped.sum(),1)
    def test_duplicate(self):
        t=self.fixture(); t.loc[1,'step']=1
        with self.assertRaises(AssertionError): classify(t)
    def test_accounting(self):
        t=self.fixture(); t.loc[2,'shares_sold']=2
        with self.assertRaises(AssertionError): classify(t)
    def test_parity(self):
        e=pd.DataFrame([dict(policy='p',episode_id='e',steps=4,fills=1,sell_requests=3,cancelled_orders=1,remaining_fraction=.99)]); self.assertEqual(len(summarize(classify(self.fixture()),e)),1)
    def test_bad_requests(self):
        e=pd.DataFrame([dict(policy='p',episode_id='e',steps=4,fills=1,sell_requests=2,cancelled_orders=1,remaining_fraction=.99)])
        with self.assertRaises(AssertionError): summarize(classify(self.fixture()),e)
